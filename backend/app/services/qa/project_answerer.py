from __future__ import annotations

import time
from typing import Any

from app.db.repository import Repository
from app.services.indexing.vector_search import retrieve_across_documents
from app.services.models.gateway import MissingApiKey, ModelGateway, ModelGatewayError
from app.services.models.prompts import PROJECT_ANSWER_PROMPT, PROJECT_IMAGE_GROUNDED_ANSWER_PROMPT
from app.services.qa.answerer import (
    _fallback_answer,
    _format_history,
    _image_direct_retry_prompt,
    _looks_like_insufficient_answer,
    _select_image,
    audit_answer_citations,
    build_answer_trace,
    build_retrieval_summary,
)
from app.services.schemas import EvidenceRecord


def answer_project_question(
    repository: Repository,
    *,
    project_id: str,
    question: str,
    gateway: ModelGateway,
    top_k: int,
    mode: str = "multimodal",
    session_id: str | None = None,
    document_ids: list[str] | None = None,
    use_model: bool = True,
    persist: bool = True,
) -> dict[str, Any]:
    """项目级跨文档问答：在项目内全部 ready 文档间统一检索后生成带来源的回答。

    与单文档 `answer_question` 共享引用自检、检索画像和 answer trace；
    差异点：检索跨文档（查询向量只计算一次）、提示词要求标注来源文档、
    历史写入 project_qa_messages（外键挂 projects，与单文档历史分表）。
    """
    started = time.perf_counter()
    session = repository.get_or_create_project_session(project_id=project_id, session_id=session_id) if persist else None
    history = (
        repository.list_project_messages(project_id, limit=50, session_id=session["id"])
        if session
        else []
    )
    documents = _ready_documents(repository, project_id, document_ids)
    doc_names = {str(doc["id"]): str(doc.get("filename") or doc["id"]) for doc in documents}

    hits: list[EvidenceRecord] = []
    if doc_names:
        hits = retrieve_across_documents(
            repository,
            list(doc_names),
            question,
            gateway,
            top_k=top_k,
            mode=mode,
        )
    retrieval_ms = int((time.perf_counter() - started) * 1000)

    page_lookup: dict[str, dict[str, Any]] = {}
    hit_doc_ids = sorted({item.document_id for item in hits})
    for pages in repository.list_pages_for_documents(hit_doc_ids).values():
        for page in pages:
            page_lookup[str(page.get("id") or "")] = page

    generation_started = time.perf_counter()
    answer = _generate_project_answer(
        question,
        hits,
        doc_names,
        page_lookup,
        gateway,
        mode=mode,
        history=_format_history(history, limit=50),
        use_model=use_model,
    )
    generation_ms = int((time.perf_counter() - generation_started) * 1000)

    citation_audit = audit_answer_citations(answer, hits)
    retrieval_summary = build_retrieval_summary(question, hits)
    document_summary = _document_hit_summary(hits, doc_names)
    retrieval_summary["documents"] = document_summary
    latency_ms = int((time.perf_counter() - started) * 1000)
    message = None
    if persist and doc_names:
        if session and not history and str(session.get("title_source") or "auto") != "manual":
            session = _auto_title_session(repository, project_id, session["id"], question, gateway)
        message = repository.add_project_message(
            session_id=session["id"] if session else None,
            project_id=project_id,
            question=question,
            answer=answer,
            evidence_ids=[item.id for item in hits],
            document_ids=list(doc_names),
            retrieval_mode=mode,
            provider=gateway.config.provider,
            model=gateway.config.chat_model if gateway.config.has_api_key else "local-template",
            latency_ms=latency_ms,
        )
    return {
        "answer": answer,
        "evidence": [item.to_dict() for item in hits],
        "session": None,
        "chat_session": session,
        "message": message,
        "latency_ms": latency_ms,
        "timings": {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms},
        "mode": mode,
        "scope": "project",
        "project_id": project_id,
        "documents": document_summary,
        "citation_audit": citation_audit,
        "retrieval_summary": retrieval_summary,
        "answer_trace": build_answer_trace(
            question=question,
            answer=answer,
            evidence=hits,
            retrieval_summary=retrieval_summary,
            citation_audit=citation_audit,
            mode=mode,
            latency_ms=latency_ms,
        ),
    }


def _ready_documents(
    repository: Repository,
    project_id: str,
    document_ids: list[str] | None,
) -> list[dict[str, Any]]:
    documents = [
        doc
        for doc in repository.list_documents(project_id=project_id)
        if str(doc.get("status") or "") == "ready"
    ]
    if document_ids:
        wanted = {str(item) for item in document_ids}
        documents = [doc for doc in documents if str(doc.get("id")) in wanted]
    return documents


def _document_hit_summary(
    hits: list[EvidenceRecord],
    doc_names: dict[str, str],
) -> list[dict[str, Any]]:
    counts: dict[str, int] = {doc_id: 0 for doc_id in doc_names}
    for item in hits:
        counts[item.document_id] = counts.get(item.document_id, 0) + 1
    return [
        {"id": doc_id, "filename": doc_names.get(doc_id, doc_id), "hit_count": count}
        for doc_id, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    ]


def _generate_project_answer(
    question: str,
    evidence: list[EvidenceRecord],
    doc_names: dict[str, str],
    page_lookup: dict[str, dict[str, Any]],
    gateway: ModelGateway,
    *,
    mode: str = "multimodal",
    history: str = "无",
    use_model: bool,
) -> str:
    if not doc_names:
        return "当前项目还没有已就绪的文档，请先上传并完成解析。"
    if not evidence:
        return "当前项目的文档还没有可检索证据，无法回答。请先完成解析和索引。"

    image_path = _select_image(question, evidence, page_lookup, mode=mode)
    prompt_template = PROJECT_IMAGE_GROUNDED_ANSWER_PROMPT if image_path and mode == "multimodal" else PROJECT_ANSWER_PROMPT
    prompt = prompt_template.format(
        documents_text=_format_documents(doc_names),
        question=question,
        history_text=history or "无",
        evidence_text=_format_project_evidence(evidence, doc_names),
    )
    if use_model and gateway.config.has_api_key:
        try:
            if image_path:
                answer = gateway.vision_chat(prompt, image_path)
                if mode == "multimodal" and _looks_like_insufficient_answer(answer):
                    retry_prompt = _image_direct_retry_prompt(
                        question=question,
                        history=history,
                        evidence=evidence,
                    )
                    try:
                        retry_answer = gateway.vision_chat(retry_prompt, image_path, force_refresh=True)
                        if retry_answer.strip() and not _looks_like_insufficient_answer(retry_answer):
                            return retry_answer
                    except (MissingApiKey, ModelGatewayError):
                        pass
                return answer
            return gateway.chat(prompt)
        except (MissingApiKey, ModelGatewayError) as exc:
            return _fallback_answer(question, evidence, f"模型回答失败：{exc}")
    if not use_model:
        return _fallback_answer(question, evidence, "对比模式默认不调用生成模型，以下为本地检索模板回答。")
    return _fallback_answer(question, evidence, "当前未配置 API Key，使用本地检索模板回答。")


def _auto_title_session(
    repository: Repository,
    project_id: str,
    session_id: str,
    question: str,
    gateway: ModelGateway,
) -> dict[str, Any]:
    title = _fallback_session_title(question)
    if gateway.config.has_api_key:
        prompt = (
            "请根据用户在文档资料库中的首个问题，为本次对话生成一个简短中文标题。"
            "只输出标题本身，不要引号、编号或解释。标题不超过 18 个汉字。\n\n"
            f"用户问题：{question}"
        )
        try:
            title = _clean_session_title(gateway.chat(prompt)) or title
        except (MissingApiKey, ModelGatewayError):
            pass
    return repository.update_project_session(
        project_id=project_id,
        session_id=session_id,
        title=title,
        title_source="auto",
    ) or {"id": session_id, "project_id": project_id, "title": title, "title_source": "auto"}


def _fallback_session_title(question: str) -> str:
    compact = " ".join(str(question or "").split())
    compact = compact.strip(" ？?。.!！")
    return (compact[:18] or "新对话")


def _clean_session_title(value: str) -> str:
    title = " ".join(str(value or "").split())
    title = title.strip("「」\"'“”[]【】 ")
    for prefix in ("标题：", "对话标题：", "会话标题："):
        if title.startswith(prefix):
            title = title[len(prefix):].strip()
    return title[:24].strip(" ？?。.!！")


def _format_documents(doc_names: dict[str, str]) -> str:
    return "\n".join(f"- 《{name}》（文档 ID: {doc_id}）" for doc_id, name in doc_names.items())


def _format_project_evidence(evidence: list[EvidenceRecord], doc_names: dict[str, str]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(evidence, start=1):
        content = " ".join(item.content.split())
        if len(content) > 1200:
            content = content[:1200] + "..."
        blocks.append(
            "\n".join(
                [
                    f"证据 {index}",
                    f"ID: {item.id}",
                    f"来源文档: 《{doc_names.get(item.document_id, item.document_id)}》",
                    f"引用: {item.citation()}",
                    f"类型: {item.type}",
                    f"相关性分数: {item.score:.3f}",
                    f"内容: {content}",
                ]
            )
        )
    return "\n\n".join(blocks)
