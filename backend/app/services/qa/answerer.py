from __future__ import annotations

import re
import time
from pathlib import Path

from app.db.repository import Repository
from app.services.indexing.vector_search import question_type, retrieve
from app.services.models.gateway import MissingApiKey, ModelGateway, ModelGatewayError
from app.services.models.prompts import ANSWER_PROMPT, IMAGE_GROUNDED_ANSWER_PROMPT
from app.services.schemas import EvidenceRecord


def answer_question(
    repository: Repository,
    *,
    document_id: str,
    question: str,
    gateway: ModelGateway,
    top_k: int,
    mode: str = "multimodal",
    session_id: str | None = None,
    persist: bool = True,
    use_model: bool = True,
) -> dict[str, object]:
    started = time.perf_counter()
    session = repository.get_or_create_session(document_id, session_id) if persist else None
    history = (
        repository.list_messages(document_id, limit=6, session_id=session["id"])
        if session
        else []
    )
    hits = retrieve(repository, document_id, question, gateway, top_k=top_k, mode=mode)
    page_lookup = {page["id"]: page for page in repository.list_pages(document_id)}
    if not hits and mode == "multimodal":
        hits = _page_image_fallback_evidence(document_id, page_lookup, top_k)
    answer = _generate_answer(
        question,
        hits,
        page_lookup,
        gateway,
        mode=mode,
        history=_format_history(history),
        use_model=use_model,
    )
    citation_audit = audit_answer_citations(answer, hits)
    retrieval_summary = _retrieval_summary(question, hits)
    latency_ms = int((time.perf_counter() - started) * 1000)
    message = None
    if persist:
        message = repository.add_message(
            session_id=session["id"],
            document_id=document_id,
            question=question,
            answer=answer,
            evidence_ids=[item.id for item in hits],
            retrieval_mode=mode,
            provider=gateway.config.provider,
            model=gateway.config.chat_model if gateway.config.has_api_key else "local-template",
            latency_ms=latency_ms,
        )
    return {
        "answer": answer,
        "evidence": [item.to_dict() for item in hits],
        "session": session,
        "message": message,
        "latency_ms": latency_ms,
        "mode": mode,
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


def build_answer_trace(
    *,
    question: str,
    answer: str,
    evidence: list[EvidenceRecord],
    retrieval_summary: dict[str, object],
    citation_audit: dict[str, object],
    mode: str,
    latency_ms: int,
) -> dict[str, object]:
    trace_evidence = _trace_evidence(evidence, citation_audit)
    direct_answer = _direct_answer(answer)
    qtype = str(retrieval_summary.get("question_type") or question_type(question))
    fact_checks = _fact_checks(question, direct_answer, evidence, citation_audit)
    return {
        "question": question,
        "mode": mode,
        "latency_ms": latency_ms,
        "direct_answer": direct_answer,
        "question_type": qtype,
        "hit_count": len(evidence),
        "pages": retrieval_summary.get("pages") or [],
        "type_counts": retrieval_summary.get("types") or {},
        "avg_score_parts": retrieval_summary.get("avg_score_parts") or {},
        "citation_status": citation_audit.get("status") or "missing",
        "citation_label": citation_audit.get("label") or "引用未审计",
        "citation_detail": citation_audit.get("detail") or "",
        "cited_evidence_ids": citation_audit.get("cited_evidence_ids") or [],
        "supported_evidence_ids": citation_audit.get("supported_evidence_ids") or [],
        "supported_pages": citation_audit.get("supported_pages") or [],
        "trace_evidence": [_trace_evidence_payload(item) for item in trace_evidence],
        "fact_checks": fact_checks,
        "evidence_sufficiency": _evidence_sufficiency(
            question_type=qtype,
            evidence=evidence,
            retrieval_summary=retrieval_summary,
            citation_audit=citation_audit,
            fact_checks=fact_checks,
        ),
    }


def build_retrieval_summary(question: str, evidence: list[EvidenceRecord]) -> dict[str, object]:
    return _retrieval_summary(question, evidence)


def _page_image_fallback_evidence(
    document_id: str,
    page_lookup: dict[str, dict[str, object]],
    top_k: int,
) -> list[EvidenceRecord]:
    fallback: list[EvidenceRecord] = []
    for page in sorted(page_lookup.values(), key=lambda item: int(item.get("page_no") or 0)):
        image_path = str(page.get("image_path") or "")
        if not image_path or not Path(image_path).exists():
            continue
        page_id = str(page.get("id") or f"{document_id}_p{page.get('page_no') or len(fallback) + 1}")
        page_no = int(page.get("page_no") or len(fallback) + 1)
        fallback.append(
            EvidenceRecord(
                id=f"{page_id}_image_fallback",
                document_id=document_id,
                page_id=page_id,
                page_no=page_no,
                type="page_image",
                title="页面原图",
                content="embedding 索引未返回候选证据时的页面原图兜底证据。",
                source="page_image_fallback",
                score=0.0,
                metadata={"image_path": image_path, "retrieval": {"fallback": "page_image"}},
            )
        )
        if len(fallback) >= max(1, top_k):
            break
    return fallback


def _direct_answer(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return "暂无回答。"
    direct_match = re.search(r"本地推断答案：\s*([\s\S]*?)(?:\n\s*\n|$)", text)
    if direct_match and direct_match.group(1).strip():
        return direct_match.group(1).strip()
    lines = [
        line.strip()
        for line in re.split(r"\n+", text)
        if line.strip()
        and not line.strip().startswith("问题：")
        and "未配置 API Key" not in line
        and "模型回答失败" not in line
    ]
    return (lines[0] if lines else text)[:420]


def _trace_evidence(evidence: list[EvidenceRecord], citation_audit: dict[str, object]) -> list[EvidenceRecord]:
    supported_ids = {str(item) for item in citation_audit.get("supported_evidence_ids") or []}
    supported_pages = {
        int(item)
        for item in citation_audit.get("supported_pages") or citation_audit.get("cited_pages") or []
        if str(item).isdigit()
    }
    items = [item for item in evidence if item.id in supported_ids]
    if not items and supported_pages:
        items = [item for item in evidence if item.page_no in supported_pages]
    if not items:
        items = evidence[:3]
    return items[:3]


def _trace_evidence_payload(item: EvidenceRecord) -> dict[str, object]:
    retrieval = item.metadata.get("retrieval") if isinstance(item.metadata, dict) else {}
    matched_terms = retrieval.get("matched_terms") if isinstance(retrieval, dict) else []
    return {
        "id": item.id,
        "page_no": item.page_no,
        "type": item.type,
        "title": item.title or item.type,
        "content_preview": " ".join(item.content.split())[:180],
        "score": round(float(item.score or 0), 4),
        "matched_terms": matched_terms if isinstance(matched_terms, list) else [],
    }


def _fact_checks(
    question: str,
    direct_answer: str,
    evidence: list[EvidenceRecord],
    citation_audit: dict[str, object],
) -> list[dict[str, object]]:
    claims = _answer_claims(direct_answer)
    if not claims or not evidence:
        return []
    supported_ids = {str(item) for item in citation_audit.get("supported_evidence_ids") or []}
    supported_pages = {
        int(item)
        for item in citation_audit.get("supported_pages") or citation_audit.get("cited_pages") or []
        if str(item).isdigit()
    }
    checks: list[dict[str, object]] = []
    for claim in claims[:4]:
        evidence_item, matched_terms = _best_fact_evidence(question, claim, evidence)
        if not evidence_item:
            continue
        has_supported_reference = evidence_item.id in supported_ids or evidence_item.page_no in supported_pages
        has_fact_overlap = len(matched_terms) >= 2 or bool(_number_terms(claim) & _number_terms(evidence_item.content))
        if citation_audit.get("status") == "passed" and has_supported_reference and has_fact_overlap:
            status = "verified"
            label = "已核验"
            rationale = "事实、页码和 evidence ID 均能回到本次 top-k 证据。"
        elif has_fact_overlap:
            status = "supported"
            label = "有支撑"
            rationale = "事实关键词可在召回证据中找到，但引用链仍建议复核。"
        else:
            status = "review"
            label = "需复核"
            rationale = "当前只能定位到候选证据，事实匹配信号较弱。"
        checks.append(
            {
                "claim": claim,
                "status": status,
                "label": label,
                "evidence_id": evidence_item.id,
                "page_no": evidence_item.page_no,
                "evidence_type": evidence_item.type,
                "evidence_title": evidence_item.title or evidence_item.type,
                "matched_terms": matched_terms[:6],
                "rationale": rationale,
            }
        )
    return checks


def _evidence_sufficiency(
    *,
    question_type: str,
    evidence: list[EvidenceRecord],
    retrieval_summary: dict[str, object],
    citation_audit: dict[str, object],
    fact_checks: list[dict[str, object]],
) -> dict[str, object]:
    hit_count = len(evidence)
    types = retrieval_summary.get("types") if isinstance(retrieval_summary.get("types"), dict) else {}
    pages = retrieval_summary.get("pages") if isinstance(retrieval_summary.get("pages"), list) else []
    coverage = retrieval_summary.get("coverage") if isinstance(retrieval_summary.get("coverage"), dict) else {}
    score_parts = retrieval_summary.get("avg_score_parts") if isinstance(retrieval_summary.get("avg_score_parts"), dict) else {}
    citation_status = str(citation_audit.get("status") or "missing")
    supported_ids = [str(item) for item in citation_audit.get("supported_evidence_ids") or []]
    required_types = _required_evidence_types(question_type)
    aligned_types = sorted({item.type for item in evidence if item.type in required_types})
    structured_count = sum(1 for item in evidence if item.type in {"table", "chart", "figure", "formula"})
    visual_count = sum(1 for item in evidence if item.type in {"table", "chart", "figure", "formula", "page_summary", "page_image"})
    bbox_count = sum(1 for item in evidence if item.bbox)
    verified_fact_count = sum(1 for item in fact_checks if item.get("status") in {"verified", "supported"})
    page_count = int(coverage.get("page_count") or len(pages))
    type_count = int(coverage.get("type_count") or len(types))

    score = 0.0
    score += {"passed": 26.0, "warning": 13.0}.get(citation_status, 0.0)
    score += 16.0 if hit_count >= 4 else 11.0 if hit_count >= 2 else 6.0 if hit_count else 0.0
    score += 10.0 if page_count >= 2 else 6.0 if page_count == 1 else 0.0
    score += 10.0 if type_count >= 3 else 7.0 if type_count == 2 else 4.0 if type_count == 1 else 0.0
    score += 18.0 if required_types and aligned_types else 10.0 if not required_types and hit_count else 0.0
    score += 8.0 if structured_count else 0.0
    score += 6.0 if bbox_count else 0.0
    score += 10.0 if verified_fact_count else 4.0 if fact_checks else 0.0
    score += 6.0 if float(score_parts.get("keyword_boost") or 0.0) > 0 else 0.0
    score += 6.0 if float(score_parts.get("type_boost") or 0.0) > 0 else 0.0
    score = round(max(0.0, min(100.0, score)), 1)

    if not evidence:
        status = "missing"
        label = "无证据"
        grade = "D"
    elif score >= 78 and citation_status == "passed" and (not required_types or aligned_types):
        status = "sufficient"
        label = "可直接引用"
        grade = "A"
    elif score >= 58:
        status = "review"
        label = "建议复核"
        grade = "B"
    else:
        status = "insufficient"
        label = "证据不足"
        grade = "C"

    reasons: list[str] = []
    risks: list[str] = []
    actions: list[str] = []

    if citation_status == "passed":
        reasons.append("回答引用的页码和 evidence ID 均命中本次 top-k 证据。")
    elif citation_status == "warning":
        risks.append("部分引用不在本次 top-k 证据中，需回到原文复核。")
        actions.append("重新提问时要求模型只引用本次返回的 evidence ID。")
    else:
        risks.append("回答缺少显式引用，不能直接作为最终结论。")
        actions.append("补充页码或 evidence ID 后再纳入报告。")
    if supported_ids:
        reasons.append(f"{len(supported_ids)} 条支撑 evidence 可点击定位。")
    if required_types:
        if aligned_types:
            reasons.append(f"问题类型需要 {', '.join(sorted(required_types))}，本次命中 {', '.join(aligned_types)}。")
        else:
            risks.append(f"问题类型需要 {', '.join(sorted(required_types))}，本次未命中对应结构化证据。")
            actions.append("切到多模态模式或重建视觉缓存后再次提问。")
    if bbox_count:
        reasons.append(f"{bbox_count} 条证据带 bbox，可做元素级定位展示。")
    elif question_type in {"chart_question", "table_question", "formula_question"}:
        risks.append("结构化问题缺少 bbox，高亮说服力会下降。")
        actions.append("优先使用带图表/表格/公式的材料，开启视觉证据或规则框选。")
    if verified_fact_count:
        reasons.append(f"{verified_fact_count} 条关键事实已映射回召回证据。")
    elif fact_checks:
        risks.append("事实核验只找到弱匹配，建议人工确认原文。")
    if hit_count < 3:
        risks.append("召回证据数量偏少，答案抗噪声能力不足。")
        actions.append("提高 top-k 或改写问题加入页码、表格/图号等限定。")
    if page_count and type_count:
        reasons.append(f"证据覆盖 {page_count} 页、{type_count} 类 evidence。")

    if not actions:
        actions.append("保留当前引用链，可用三模式对比做最终复核。")

    return {
        "status": status,
        "label": label,
        "grade": grade,
        "score": score,
        "headline": _sufficiency_headline(status, score, question_type),
        "question_type": question_type,
        "required_types": sorted(required_types),
        "aligned_types": aligned_types,
        "metrics": {
            "hit_count": hit_count,
            "page_count": page_count,
            "type_count": type_count,
            "structured_count": structured_count,
            "visual_count": visual_count,
            "bbox_count": bbox_count,
            "supported_count": len(supported_ids),
            "verified_fact_count": verified_fact_count,
        },
        "reasons": reasons[:5],
        "risks": risks[:4] or ["暂无高优先级证据风险。"],
        "actions": actions[:3],
    }


def _required_evidence_types(qtype: str) -> set[str]:
    if qtype == "cross_page_question":
        return {"chart", "figure", "table", "formula", "page_summary", "page_image"}
    if qtype == "chart_question":
        return {"chart", "figure", "page_summary", "page_image"}
    if qtype == "table_question":
        return {"table", "page_summary"}
    if qtype == "formula_question":
        return {"formula", "page_summary"}
    return set()


def _sufficiency_headline(status: str, score: float, qtype: str) -> str:
    if status == "sufficient":
        return f"{score:.1f} 分 · {qtype} 的证据链已达到可展示标准。"
    if status == "review":
        return f"{score:.1f} 分 · 证据基本可用，但答辩前建议复核。"
    if status == "missing":
        return "0.0 分 · 当前没有可用 evidence 支撑回答。"
    return f"{score:.1f} 分 · 证据链不足，需补充检索或视觉证据。"


def _answer_claims(direct_answer: str) -> list[str]:
    cleaned = re.sub(r"引用[:：]?\s*[［\[]?第\s*\d+\s*页[^\n。；;]*", "", str(direct_answer or ""))
    cleaned = re.sub(r"\[[^\]]*(?:证据|evidence)[^\]]*\]", "", cleaned, flags=re.I)
    parts = re.split(r"[。；;\n]+", cleaned)
    claims: list[str] = []
    for part in parts:
        claim = " ".join(part.split()).strip(" ，,。；;：:")
        if len(claim) < 6 or claim.startswith(("问题", "最相关证据")):
            continue
        if claim not in claims:
            claims.append(claim[:180])
    if not claims and cleaned.strip():
        claims.append(" ".join(cleaned.split())[:180])
    return claims


def _best_fact_evidence(
    question: str,
    claim: str,
    evidence: list[EvidenceRecord],
) -> tuple[EvidenceRecord | None, list[str]]:
    query_terms = _fact_terms(f"{question} {claim}")
    best_item: EvidenceRecord | None = None
    best_terms: list[str] = []
    best_score = -1.0
    for item in evidence:
        item_text = item.content.lower()
        matched = [term for term in query_terms if term.lower() in item_text]
        number_overlap = _number_terms(claim) & _number_terms(item.content)
        score = len(matched) + len(number_overlap) * 1.5 + float(item.score or 0) * 0.1
        if score > best_score:
            best_score = score
            best_item = item
            best_terms = [*matched, *sorted(number_overlap)]
    return best_item, _dedupe_terms(best_terms)


def _fact_terms(text: str) -> list[str]:
    normalized = str(text or "")
    ascii_terms = re.findall(r"[A-Za-z][A-Za-z0-9+_.-]{1,}", normalized)
    number_terms = re.findall(r"\d+(?:\.\d+)?%?", normalized)
    chinese_chunks = re.findall(r"[\u4e00-\u9fa5][\u4e00-\u9fa5A-Za-z0-9%+_.-]{1,}", normalized)
    stopwords = {
        "这个",
        "当前",
        "系统",
        "回答",
        "问题",
        "引用",
        "证据",
        "页面",
        "第",
        "中",
        "和",
        "或",
        "为",
        "是",
        "在",
        "上",
        "有哪些",
        "多少",
        "什么",
    }
    terms: list[str] = []
    for term in [*ascii_terms, *number_terms, *chinese_chunks]:
        value = term.strip(" ，,。；;：:")
        if len(value) < 2 or value in stopwords:
            continue
        terms.append(value)
    return _dedupe_terms(terms)[:18]


def _number_terms(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?%?", str(text or "")))


def _dedupe_terms(terms: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        key = term.lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(term)
    return deduped


def _generate_answer(
    question: str,
    evidence: list[EvidenceRecord],
    page_lookup: dict[str, dict[str, object]],
    gateway: ModelGateway,
    *,
    mode: str = "multimodal",
    history: str = "无",
    use_model: bool,
) -> str:
    if not evidence:
        return "当前文档还没有可用证据，无法回答。请先完成解析和索引。"

    if not use_model or not gateway.config.has_api_key:
        return _local_template_answer(question, evidence, use_model)

    image_path = _select_image(question, evidence, page_lookup, mode=mode)
    prompt_template = IMAGE_GROUNDED_ANSWER_PROMPT if image_path and mode == "multimodal" else ANSWER_PROMPT
    prompt = prompt_template.format(
        question=question,
        history_text=history or "无",
        evidence_text=_format_evidence(evidence),
    )
    try:
        if not image_path:
            return gateway.chat(prompt)
        if mode == "multimodal" and _should_use_direct_visual_answer(question, evidence):
            direct_answer = gateway.vision_chat(_direct_visual_qa_prompt(question), image_path)
            if direct_answer.strip() and not _looks_like_insufficient_answer(direct_answer):
                return _format_direct_visual_answer(
                    direct_answer,
                    evidence,
                    page_lookup,
                    image_path,
                )
        return _vision_answer_with_retry(
            gateway,
            prompt,
            image_path,
            question=question,
            history=history,
            evidence=evidence,
            mode=mode,
        )
    except (MissingApiKey, ModelGatewayError) as exc:
        return _fallback_answer(question, evidence, f"模型回答失败：{exc}")


def _vision_answer_with_retry(
    gateway: ModelGateway,
    prompt: str,
    image_path: str,
    *,
    question: str,
    history: str,
    evidence: list[EvidenceRecord],
    mode: str,
) -> str:
    """视觉问答；multimodal 模式下若首答疑似“证据不足”，改用直读原图的提示词重试一次。"""
    answer = gateway.vision_chat(prompt, image_path)
    if mode != "multimodal" or not _looks_like_insufficient_answer(answer):
        return answer
    retry_prompt = _image_direct_retry_prompt(question=question, history=history, evidence=evidence)
    try:
        retry_answer = gateway.vision_chat(retry_prompt, image_path, force_refresh=True)
    except (MissingApiKey, ModelGatewayError):
        return answer
    if retry_answer.strip() and not _looks_like_insufficient_answer(retry_answer):
        return retry_answer
    return answer


def _local_template_answer(question: str, evidence: list[EvidenceRecord], use_model: bool) -> str:
    if not use_model:
        return _fallback_answer(question, evidence, "对比模式默认不调用生成模型，以下为本地检索模板回答。")
    return _fallback_answer(question, evidence, "当前未配置 API Key，使用本地检索模板回答。")


def _format_evidence(evidence: list[EvidenceRecord]) -> str:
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
                    f"引用: {item.citation()}",
                    f"类型: {item.type}",
                    f"相关性分数: {item.score:.3f}",
                    f"内容: {content}",
                ]
            )
        )
    return "\n\n".join(blocks)


def _image_direct_retry_prompt(
    *,
    question: str,
    history: str,
    evidence: list[EvidenceRecord],
) -> str:
    return "\n\n".join(
        [
            "你正在回答 ChartQA/DocVQA 风格的文档图像问题。上一轮回答可能过度依赖摘要并误判证据不足。",
            "请忽略摘要遗漏造成的不确定性，直接读取随请求提供的页面原图来回答；只有图片本身确实不可读时才说无法判断。",
            "第一行只给最终短答案，格式为“直接答案：...”。英文问题保留英文 Yes/No、数字、时间、单位和原文短语。",
            "随后用一句中文说明依据，并必须引用候选证据中的页码和 evidence ID，格式为“[第 N 页，证据 evidence_id]”。",
            f"用户问题：\n{question}",
            f"当前会话历史：\n{history or '无'}",
            f"候选证据：\n{_format_evidence(evidence)}",
        ]
    )


def _direct_visual_qa_prompt(question: str) -> str:
    return (
        "Read the document or chart image and answer the question. "
        "Return only the final answer, with no explanation.\n\n"
        f"Question: {question}"
    )


def _should_use_direct_visual_answer(question: str, evidence: list[EvidenceRecord]) -> bool:
    text = str(question or "").strip()
    if not re.search(r"[A-Za-z]", text):
        return False
    if not any(item.type in {"page_image", "chart", "figure", "table", "page_summary"} for item in evidence):
        return False
    return len(text) <= 260


def _format_direct_visual_answer(
    answer: str,
    evidence: list[EvidenceRecord],
    page_lookup: dict[str, dict[str, object]],
    image_path: str,
) -> str:
    direct = _clean_direct_visual_answer(answer)
    citation = _preferred_image_citation(evidence, page_lookup, image_path)
    return f"直接答案：{direct}\n\n依据：我直接读取 embedding 检索命中的页面原图作答。{citation}"


def _clean_direct_visual_answer(answer: str) -> str:
    text = str(answer or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:\w+)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
    first_line = re.sub(r"^(?:direct\s+answer|final\s+answer|answer|直接答案)\s*[:：]\s*", "", first_line, flags=re.I)
    return first_line.strip() or text[:120].strip() or "无法判断"


def _preferred_image_citation(
    evidence: list[EvidenceRecord],
    page_lookup: dict[str, dict[str, object]],
    image_path: str,
) -> str:
    selected_page_ids = {
        page_id
        for page_id, page in page_lookup.items()
        if str(page.get("image_path") or "") == str(image_path)
    }
    same_page = [item for item in evidence if item.page_id in selected_page_ids]
    for item_type in ("page_image", "chart", "table", "figure", "page_summary"):
        for item in same_page:
            if item.type == item_type:
                return f"[第 {item.page_no} 页，证据 {item.id}]"
    if same_page:
        item = same_page[0]
        return f"[第 {item.page_no} 页，证据 {item.id}]"
    if evidence:
        item = evidence[0]
        return f"[第 {item.page_no} 页，证据 {item.id}]"
    return ""


def _looks_like_insufficient_answer(answer: str) -> bool:
    text = str(answer or "").strip().lower()
    if not text:
        return True
    markers = (
        "证据不足",
        "无法回答",
        "无法判断",
        "无法确定",
        "不能确定",
        "看不清",
        "未能找到",
        "没有足够",
        "无法从",
        "insufficient evidence",
        "not enough evidence",
        "cannot answer",
        "can't answer",
        "cannot determine",
        "can't determine",
        "unable to determine",
        "not visible",
    )
    return any(marker in text for marker in markers)


def _format_history(messages: list[dict[str, object]], limit: int = 4) -> str:
    if not messages:
        return "无"
    ordered = list(reversed(messages[:limit]))
    blocks: list[str] = []
    for index, item in enumerate(ordered, start=1):
        question = " ".join(str(item.get("question") or "").split())
        answer = " ".join(str(item.get("answer") or "").split())
        if len(answer) > 420:
            answer = answer[:420] + "..."
        blocks.append(f"第 {index} 轮\n用户：{question}\n助手：{answer}")
    return "\n\n".join(blocks) if blocks else "无"


def _select_image(
    question: str,
    evidence: list[EvidenceRecord],
    page_lookup: dict[str, dict[str, object]],
    *,
    mode: str = "multimodal",
) -> str | None:
    qtype = question_type(question)
    visual_types = {"chart", "figure", "formula", "table", "page_image", "page_summary"}
    if mode != "multimodal" and qtype not in {"chart_question", "table_question", "formula_question"}:
        return None
    ranked = sorted(
        evidence,
        key=lambda item: (
            0 if item.type == "page_image" else 1 if item.type in visual_types else 2,
            -float(item.score or 0.0),
        ),
    )
    for item in ranked:
        if mode != "multimodal" and item.type not in visual_types:
            continue
        page = page_lookup.get(item.page_id)
        image_path = str(page.get("image_path", "")) if page else ""
        if image_path and Path(image_path).exists():
            return image_path
    return None


def _fallback_answer(question: str, evidence: list[EvidenceRecord], note: str) -> str:
    direct = _try_direct_local_answer(question, evidence)
    lines = [note, "", f"问题：{question}"]
    if direct:
        lines.extend(["", "本地推断答案：", direct])
    lines.extend(["", "最相关证据："])
    for index, item in enumerate(evidence[:4], start=1):
        content = " ".join(item.content.split())
        if len(content) > 260:
            content = content[:260] + "..."
        lines.append(
            f"{index}. {content} [第 {item.page_no} 页，证据 {item.id}]"
        )
    return "\n".join(lines)


def _retrieval_summary(question: str, evidence: list[EvidenceRecord]) -> dict[str, object]:
    pages = sorted({item.page_no for item in evidence})
    types: dict[str, int] = {}
    score_parts = {
        "vector_score": 0.0,
        "keyword_boost": 0.0,
        "semantic_boost": 0.0,
        "page_boost": 0.0,
        "type_boost": 0.0,
        "coverage_boost": 0.0,
        "redundancy_penalty": 0.0,
    }
    for item in evidence:
        types[item.type] = types.get(item.type, 0) + 1
        retrieval = item.metadata.get("retrieval") if isinstance(item.metadata, dict) else None
        if isinstance(retrieval, dict):
            for key in score_parts:
                score_parts[key] += float(retrieval.get(key) or 0.0)
    count = max(len(evidence), 1)
    page_count = len(pages)
    type_count = len(types)
    return {
        "question_type": question_type(question),
        "hit_count": len(evidence),
        "pages": pages,
        "types": types,
        "coverage": {
            "page_count": page_count,
            "type_count": type_count,
            "diversity_ratio": round((page_count + type_count) / (count * 2), 4) if evidence else 0.0,
        },
        "avg_score_parts": {key: round(value / count, 4) for key, value in score_parts.items()},
    }


def audit_answer_citations(answer: str, evidence: list[EvidenceRecord]) -> dict[str, object]:
    top_ids = [item.id for item in evidence]
    top_id_set = set(top_ids)
    top_pages = sorted({item.page_no for item in evidence})
    top_page_set = set(top_pages)

    cited_ids = _extract_cited_evidence_ids(answer)
    cited_pages = _extract_cited_pages(answer)
    supported_ids = [item_id for item_id in cited_ids if item_id in top_id_set]
    unsupported_ids = [item_id for item_id in cited_ids if item_id not in top_id_set]
    supported_pages = [page for page in cited_pages if page in top_page_set]
    unsupported_pages = [page for page in cited_pages if page not in top_page_set]

    if not evidence:
        status = "missing"
        label = "无可审计证据"
        detail = "本次检索没有返回 evidence，无法形成引用闭环。"
    elif not cited_ids and not cited_pages:
        status = "missing"
        label = "未检测到引用"
        detail = "回答中没有检测到 evidence ID 或页码引用。"
    elif unsupported_ids or unsupported_pages:
        status = "warning"
        label = "引用需复核"
        detail = "回答中存在未被本次 top-k evidence 支撑的引用。"
    else:
        status = "passed"
        label = "引用已自检"
        detail = "回答中的 evidence ID 和页码引用均可由本次 top-k evidence 支撑。"

    return {
        "status": status,
        "label": label,
        "detail": detail,
        "cited_evidence_ids": cited_ids,
        "supported_evidence_ids": supported_ids,
        "unsupported_evidence_ids": unsupported_ids,
        "cited_pages": cited_pages,
        "supported_pages": supported_pages,
        "unsupported_pages": unsupported_pages,
        "top_evidence_ids": top_ids,
        "top_pages": top_pages,
    }


def _extract_cited_evidence_ids(answer: str) -> list[str]:
    ids: list[str] = []
    for match in re.finditer(r"(?:证据|evidence(?:\s*id)?[:：]?)\s*([A-Za-z0-9][A-Za-z0-9_.:-]{2,})", answer, flags=re.I):
        item_id = match.group(1).strip().rstrip("]）),，。.;；:")
        if item_id and _looks_like_evidence_id(item_id) and item_id not in ids:
            ids.append(item_id)
    return ids


def _looks_like_evidence_id(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"id", "evidence", "for", "from", "with", "and", "the"}:
        return False
    return "_" in value or ":" in value or re.search(r"\d", value) is not None


def _extract_cited_pages(answer: str) -> list[int]:
    pages: list[int] = []
    patterns = [
        r"第\s*(\d+)\s*页",
        r"\bpage\s*(\d+)\b",
        r"\bp\.\s*(\d+)\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, answer, flags=re.I):
            page_no = int(match.group(1))
            if page_no not in pages:
                pages.append(page_no)
    return pages


def _try_direct_local_answer(question: str, evidence: list[EvidenceRecord]) -> str:
    return _extractive_local_answer(question, evidence)


def _extractive_local_answer(question: str, evidence: list[EvidenceRecord]) -> str:
    query_terms = _answer_query_terms(question)
    best_item: EvidenceRecord | None = None
    best_sentence = ""
    best_score = 0
    for item in evidence:
        sentences = _candidate_sentences(item.content)
        windows = sentences + _sentence_windows(sentences)
        for sentence in windows:
            sentence_terms = _answer_query_terms(sentence)
            score = len(query_terms & sentence_terms)
            if query_terms and score == 0:
                continue
            if item.type in {"table", "chart", "formula", "figure", "page_summary"}:
                score += 1
            if score > best_score:
                best_item = item
                best_sentence = sentence
                best_score = score
    if not best_item or not best_sentence:
        return ""
    return f"{best_sentence[:360]} 引用：[第 {best_item.page_no} 页，证据 {best_item.id}]"


def _answer_query_terms(text: str) -> set[str]:
    words = {item.lower() for item in re.findall(r"[A-Za-z0-9_.%+-]+", text) if len(item) >= 2}
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    words.update(chinese_terms)
    for term in chinese_terms:
        for size in (2, 3, 4):
            if len(term) <= size:
                continue
            words.update(term[index : index + size] for index in range(len(term) - size + 1))
    stopwords = {"什么", "哪些", "多少", "如何", "指出", "说明", "根据", "回答", "证据", "位置"}
    return {word for word in words if word not in stopwords}


def _candidate_sentences(text: str) -> list[str]:
    compact = " ".join(str(text or "").split())
    if not compact:
        return []
    pieces = re.split(r"(?<=[。！？；;])\s+|(?<!\d[.!?])(?<=[.!?])\s+|\n+", compact)
    candidates = [piece.strip(" ;；") for piece in pieces if piece.strip(" ;；")]
    return candidates or [compact]


def _sentence_windows(sentences: list[str], size: int = 3) -> list[str]:
    windows: list[str] = []
    for index in range(len(sentences)):
        window = "；".join(sentences[index : index + size]).strip()
        if window and window not in sentences:
            windows.append(window)
    return windows
