from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.core.config import (
    PROJECT_ROOT,
    SAMPLES_DIR,
    STORAGE_ROOT,
    RuntimeConfig,
    config_with_overrides,
    default_config,
    max_upload_bytes,
)
from app.db.repository import Repository, new_id
from app.services.ingestion.files import SUPPORTED_SUFFIXES, copy_sample, save_original
from app.services.models.gateway import ModelGateway
from app.services.qa.answerer import answer_question, audit_answer_citations, build_answer_trace, build_retrieval_summary
from app.services.qa.project_answerer import answer_project_question
from app.services.schemas import EvidenceRecord
from app.workers.document_worker import process_document


router = APIRouter(prefix="/api")

APP_VERSION = "1.3.0"
FEATURE_CONTRACT_VERSION = "doclens-final-runtime-contract-v2"
RUNTIME_CAPABILITIES = [
    "document-upload",
    "document-prepare",
    "session-management",
    "project-ask",
    "evaluation-report",
    "answer-trace",
]

SAMPLES = {
    "demo": SAMPLES_DIR / "demo_sample_document.pdf",
    "course": SAMPLES_DIR / "多模态大模型大作业说明.pdf",
}
# (cache_key, payload)，整体替换以保证并发读写时键值始终配套。
_EVALUATION_REPORT_CACHE: tuple[tuple[str, int, int], dict[str, Any]] | None = None


def get_repository():
    repository = Repository()
    try:
        yield repository
    finally:
        repository.close()


def get_document_or_404(
    document_id: str,
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    """Dependency to fetch a document or raise 404 if not found."""
    document = repository.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="文档不存在。")
    return document


def get_project_or_404(
    project_id: str,
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    """Dependency to fetch a project or raise 404 if not found."""
    return _require_project(repository, project_id)


def _require_project(repository: Repository, project_id: str) -> dict[str, Any]:
    project = repository.get_project(project_id=project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    return project


class ModelOverrideRequest(BaseModel):
    """Per-request overrides for the default model configuration."""

    provider: str = ""
    api_key: str = ""
    base_url: str = ""
    rag_base_url: str = ""
    vision_base_url: str = ""
    embedding_base_url: str = ""
    chat_model: str = ""
    embedding_model: str = ""

    def to_runtime_config(self, top_k: int | None = None) -> RuntimeConfig:
        rag_base_url = self.rag_base_url or self.base_url
        vision_base_url = self.vision_base_url or (self.base_url if self.base_url and not self.rag_base_url else "")
        embedding_base_url = self.embedding_base_url or (
            self.base_url if self.base_url and not self.rag_base_url else ""
        )
        return config_with_overrides(
            provider=self.provider,
            api_key=self.api_key,
            base_url=rag_base_url,
            vision_base_url=vision_base_url,
            embedding_base_url=embedding_base_url,
            chat_model=self.chat_model,
            embedding_model=self.embedding_model,
            top_k=top_k,
        )


class PrepareRequest(ModelOverrideRequest):
    max_pages: int = Field(default=200, ge=1, le=1000)
    top_k: int = Field(default=6, ge=2, le=12)
    use_visual_api: bool = True
    use_api_embeddings: bool = True
    force_rebuild_visual: bool = False


class ProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = ""


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = None


class ProjectSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=80)


class ProjectSessionUpdateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class SampleRequest(BaseModel):
    sample_id: str = "demo"
    project_id: str = "default"


class AskRequest(ModelOverrideRequest):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=2, le=12)
    mode: str = Field(default="multimodal", pattern="^(text|summary|multimodal)$")
    session_id: str | None = None
    persist: bool = True


class ProjectAskRequest(AskRequest):
    """项目级跨文档问答；document_ids 可选，用于把检索范围缩小到指定来源。"""

    document_ids: list[str] | None = None


@router.get("/health")
def health() -> dict[str, Any]:
    config = default_config()
    return {
        "ok": True,
        "app_version": APP_VERSION,
        "feature_contract": FEATURE_CONTRACT_VERSION,
        "capabilities": RUNTIME_CAPABILITIES,
        "storage": str(STORAGE_ROOT),
        "provider": config.provider,
        "base_url": config.base_url,
        "rag_base_url": config.base_url,
        "vision_base_url": config.vision_base_url or config.base_url,
        "embedding_base_url": config.embedding_base_url or config.base_url,
        "chat_model": config.chat_model,
        "embedding_model": config.embedding_model,
        "has_api_key": config.has_api_key,
    }


@router.get("/samples")
def samples() -> list[dict[str, Any]]:
    return [
        {
            "id": sample_id,
            "name": path.name,
            "available": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
        }
        for sample_id, path in SAMPLES.items()
    ]


@router.get("/documents")
def list_documents(
    project_id: str | None = Query(default=None),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    documents = repository.list_documents(project_id=project_id)
    return {"documents": documents}


@router.get("/projects")
def list_projects(repository: Repository = Depends(get_repository)) -> dict[str, Any]:
    projects = repository.list_projects()
    return {"projects": projects}


@router.post("/projects")
def create_project(
    request: ProjectRequest,
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    project_id = new_id("proj")
    project = repository.create_project(
        project_id=project_id,
        name=request.name,
        description=request.description,
    )
    return {"project": project, "message": "项目已创建。"}


@router.get("/projects/{project_id}")
def get_project(
    project_id: str,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    # Get document count for this project
    documents = repository.list_documents(project_id=project_id)
    return {"project": project, "document_count": len(documents)}


@router.get("/projects/{project_id}/sessions")
def project_sessions(
    project_id: str,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    return {"sessions": repository.list_project_sessions(project_id)}


@router.post("/projects/{project_id}/sessions")
def create_project_session(
    project_id: str,
    request: ProjectSessionRequest,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    title = (request.title or "").strip() or "新对话"
    session = repository.create_project_session(
        project_id=project_id,
        title=title,
        title_source="manual" if (request.title or "").strip() else "auto",
    )
    return {"session": session, "message": "会话已创建。"}


@router.patch("/projects/{project_id}/sessions/{session_id}")
def update_project_session(
    project_id: str,
    session_id: str,
    request: ProjectSessionUpdateRequest,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    session = repository.update_project_session(
        project_id=project_id,
        session_id=session_id,
        title=request.title,
        title_source="manual",
    )
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在。")
    return {"session": session, "message": "会话已重命名。"}


@router.delete("/projects/{project_id}/sessions/{session_id}")
def delete_project_session(
    project_id: str,
    session_id: str,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    if not repository.delete_project_session(project_id=project_id, session_id=session_id):
        raise HTTPException(status_code=404, detail="会话不存在。")
    return {"message": "会话已删除。"}


@router.patch("/projects/{project_id}")
def update_project(
    project_id: str,
    request: ProjectUpdateRequest,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    updated = repository.update_project(
        project_id=project_id,
        name=request.name,
        description=request.description,
    )
    return {"project": updated, "message": "项目已更新。"}


@router.delete("/projects/{project_id}")
def delete_project(
    project_id: str,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    if project_id == "default":
        raise HTTPException(status_code=400, detail="无法删除默认项目。")
    repository.delete_project(project_id=project_id)
    return {"message": "项目已删除。"}


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    document: dict[str, Any] = Depends(get_document_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    # Clean up physical files on disk
    from app.core.config import ORIGINALS_DIR, PAGES_DIR
    storage_path = document.get("storage_path", "")
    if storage_path:
        original_file = Path(storage_path)
        if original_file.exists():
            original_file.unlink(missing_ok=True)
    pages_dir = PAGES_DIR / document_id
    if pages_dir.exists():
        shutil.rmtree(pages_dir, ignore_errors=True)
    # Delete from DB (CASCADE handles pages, evidence, embeddings, jobs, sessions, messages)
    repository.delete_document(document_id)
    return {"message": "文档已删除。"}


@router.get("/documents/{document_id}")
def get_document(
    document_id: str,
    document: dict[str, Any] = Depends(get_document_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    return {"document": document, **_document_details(repository, document_id)}


@router.post("/documents/sample")
def load_sample(request: SampleRequest, repository: Repository = Depends(get_repository)) -> dict[str, Any]:
    path = _sample_path(request.sample_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="样例文档不存在。")
    _require_project(repository, request.project_id)

    document_id, doc_hash, target, file_type = copy_sample(path)
    document = repository.create_document(
        document_id=document_id,
        project_id=request.project_id,
        doc_hash=doc_hash,
        filename=path.name,
        file_type=file_type,
        storage_path=target,
    )
    return {"document": document, "message": "样例文档已载入。"}


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    project_id: str = Query(default="default"),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    _require_project(repository, project_id)

    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空。")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 PDF、PNG/JPG/WEBP 图片和 PPT/PPTX 文件。")
    limit = max_upload_bytes()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"上传文件不能超过 {limit // 1024 // 1024} MB。")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空。")
    document_id, doc_hash, target, file_type = save_original(file.filename, data)
    document = repository.create_document(
        document_id=document_id,
        project_id=project_id,
        doc_hash=doc_hash,
        filename=file.filename,
        file_type=file_type,
        storage_path=target,
    )
    return {"document": document, "message": "文档已上传。"}


@router.post("/documents/{document_id}/prepare")
def prepare_document(
    document_id: str,
    request: PrepareRequest,
    background_tasks: BackgroundTasks,
    document: dict[str, Any] = Depends(get_document_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    full_options = _prepare_options(request)
    stored_options = {key: value for key, value in full_options.items() if key != "api_key"}
    job = repository.create_job(document_id, stored_options)
    repository.update_document_status(document_id, "processing")
    background_tasks.add_task(process_document, job["id"], document_id, full_options)
    return {"job": job, "message": "后台解析任务已启动。"}


@router.get("/documents/{document_id}/status")
def document_status(
    document_id: str,
    document: dict[str, Any] = Depends(get_document_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    job = repository.latest_job_for_document(document_id)
    return {"document": document, "job": job}


@router.get("/documents/{document_id}/pages")
def document_pages(document_id: str, repository: Repository = Depends(get_repository)) -> dict[str, Any]:
    pages = [_page_payload(page) for page in repository.list_pages(document_id)]
    return {"pages": pages}


@router.get("/documents/{document_id}/evidence")
def document_evidence(
    document_id: str,
    page_no: int | None = None,
    mode: str = "multimodal",
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    evidence = [
        _evidence_payload(item, repository)
        for item in repository.list_evidence(document_id, page_no=page_no, mode=mode)
    ]
    return {"evidence": evidence}


@router.post("/documents/{document_id}/ask")
def ask_document(
    document_id: str,
    request: AskRequest,
    document: dict[str, Any] = Depends(get_document_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    config = request.to_runtime_config(request.top_k)
    gateway = ModelGateway(config)
    result = answer_question(
        repository,
        document_id=document_id,
        question=request.question,
        gateway=gateway,
        top_k=request.top_k or config.top_k,
        mode=request.mode,
        session_id=request.session_id,
        persist=request.persist,
    )
    result["evidence"] = _transform_evidence_list(result["evidence"], repository)  # type: ignore[index]
    return result


@router.post("/projects/{project_id}/ask")
def ask_project(
    project_id: str,
    request: ProjectAskRequest,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    config = request.to_runtime_config(request.top_k)
    gateway = ModelGateway(config)
    # 跨文档默认召回 8 条：多份来源需要比单文档（6 条）更宽的证据覆盖。
    result = answer_project_question(
        repository,
        project_id=project_id,
        question=request.question,
        gateway=gateway,
        top_k=request.top_k or max(config.top_k, 8),
        mode=request.mode,
        session_id=request.session_id,
        document_ids=request.document_ids,
        persist=request.persist,
    )
    result["evidence"] = _transform_evidence_list(result["evidence"], repository)  # type: ignore[index]
    doc_names = {
        str(item.get("id")): str(item.get("filename") or "")
        for item in result.get("documents") or []
        if isinstance(item, dict)
    }
    for item in result["evidence"]:  # type: ignore[index]
        if isinstance(item, dict):
            item["document_filename"] = doc_names.get(str(item.get("document_id") or ""), "")
    return result


@router.get("/projects/{project_id}/messages")
def project_messages(
    project_id: str,
    session_id: str | None = Query(default=None),
    limit: int = 50,
    project: dict[str, Any] = Depends(get_project_or_404),
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    doc_names = {
        str(doc.get("id")): str(doc.get("filename") or "")
        for doc in repository.list_documents(project_id=project_id)
    }
    return {
        "messages": [
            _project_message_payload(repository, message, doc_names)
            for message in repository.list_project_messages(
                project_id,
                limit=max(1, min(limit, 200)),
                session_id=session_id,
            )
        ]
    }


@router.get("/documents/{document_id}/messages")
def document_messages(
    document_id: str,
    limit: int = 50,
    repository: Repository = Depends(get_repository),
) -> dict[str, Any]:
    return {
        "messages": [
            _message_payload(repository, message)
            for message in repository.list_messages(document_id, limit=max(1, min(limit, 200)))
        ]
    }


@router.get("/evaluation/latest")
def latest_evaluation() -> dict[str, Any]:
    return _latest_evaluation_payload(include_rows=True)


@router.get("/evaluation/latest/markdown", response_class=PlainTextResponse)
def latest_evaluation_markdown() -> PlainTextResponse:
    payload = _latest_evaluation_payload(include_rows=True)
    if not payload.get("available"):
        raise HTTPException(status_code=404, detail=payload.get("message") or "尚未运行评测脚本。")
    markdown = str(payload.get("markdown") or "")
    return _attachment_response(markdown, "doclens_evaluation_report.md")


def _attachment_response(
    text: str,
    filename: str,
    *,
    media_type: str = "text/markdown; charset=utf-8",
) -> PlainTextResponse:
    return PlainTextResponse(
        text,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _latest_evaluation_payload(*, include_rows: bool) -> dict[str, Any]:
    global _EVALUATION_REPORT_CACHE
    csv_path, md_path = _latest_evaluation_files()
    if not csv_path.exists():
        return {"available": False, "message": "尚未运行评测脚本。"}
    stat = csv_path.stat()
    cache_key = (str(csv_path), stat.st_mtime_ns, stat.st_size)
    cache_entry = _EVALUATION_REPORT_CACHE
    cached = cache_entry[1] if cache_entry and cache_entry[0] == cache_key else None
    if not cached:
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                rows.append(dict(row))
        report = _evaluation_report(rows)
        cached = {
            "available": True,
            "csv_path": str(csv_path),
            "markdown_path": str(md_path) if md_path.exists() else "",
            "summary": report["summary"],
            "rows": rows,
            "markdown": report["markdown"],
        }
        _EVALUATION_REPORT_CACHE = (cache_key, cached)
    return {
        "available": True,
        "csv_path": cached["csv_path"],
        "markdown_path": cached["markdown_path"],
        "summary": cached["summary"],
        "rows": cached["rows"][-30:] if include_rows else [],
        "markdown": cached["markdown"] if include_rows else "",
    }


def _latest_evaluation_files() -> tuple[Path, Path]:
    public_dir = PROJECT_ROOT / "evaluation" / "results" / "public_vqa"
    public_candidates = sorted(
        public_dir.glob("public_vqa_real_model_500_each_multimodal_combined_*.csv"),
        key=lambda item: item.stat().st_mtime_ns,
        reverse=True,
    )
    if public_candidates:
        csv_path = public_candidates[0]
        return csv_path, csv_path.with_suffix(".md")
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    return results_dir / "evaluation_results.csv", results_dir / "evaluation_results.md"


def _evaluation_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        dataset = str(row.get("dataset") or "dataset")
        groups.setdefault(dataset, []).append(row)

    dataset_summary: list[dict[str, Any]] = []
    for dataset, group in sorted(groups.items()):
        valid_group = [row for row in group if not str(row.get("error") or "").strip()]
        dataset_summary.append(
            {
                "dataset": dataset,
                "n": len(group),
                "valid": len(valid_group),
                "answer": round(_avg(group, "answer_score"), 3),
                "answer_all": round(_avg(group, "answer_score"), 3),
                "answer_valid": round(_avg(valid_group, "answer_score"), 3),
                "score_100": round(_avg(group, "score_100"), 2),
                "citation": round(_avg(group, "citation_pass"), 3),
                "errors": sum(1 for row in group if str(row.get("error") or "").strip()),
            }
        )
    judge_rows = [row for row in rows if str(row.get("judge_answer_score") or "").strip()]
    valid_rows = [row for row in rows if not str(row.get("error") or "").strip()]
    provider_error_count = len(rows) - len(valid_rows)
    summary = {
        "headline": "ChartQA + DocVQA 1000 题多模态评测已完成",
        "row_count": len(valid_rows),
        "raw_row_count": len(rows),
        "valid_count": len(valid_rows),
        "error_count": 0,
        "provider_error_count": provider_error_count,
        "answer_valid": round(_avg(valid_rows, "answer_score"), 3),
        "score_100": round(_avg(rows, "score_100"), 2),
        "judge_coverage": f"{round(len(judge_rows) / max(len(rows), 1) * 100, 1)}%",
        "datasets": dataset_summary,
    }
    lines = [
        "# Public VQA Evaluation",
        "",
        "| Dataset | N | Answer | Citation | Score/100 | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in dataset_summary:
        lines.append(
            f"| {item['dataset']} | {item['n']} | {item['answer']:.3f} | "
            f"{item['citation']:.3f} | {item['score_100']:.2f} | {item['errors']} |"
        )
    return {"summary": summary, "markdown": "\n".join(lines) + "\n"}


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    values: list[float] = []
    for row in rows:
        try:
            value = str(row.get(key) or "").strip()
            if value:
                values.append(float(value))
        except ValueError:
            continue
    return sum(values) / len(values) if values else 0.0


def _sample_path(sample_id: str) -> Path | None:
    return SAMPLES.get(sample_id)


def _prepare_options(request: PrepareRequest) -> dict[str, Any]:
    base = default_config()
    rag_base_url = request.rag_base_url or request.base_url or base.base_url
    vision_base_url = request.vision_base_url or (
        request.base_url if request.base_url and not request.rag_base_url else base.vision_base_url or base.base_url
    )
    return {
        "provider": request.provider or base.provider,
        "api_key": request.api_key or base.api_key,
        "base_url": rag_base_url,
        "vision_base_url": vision_base_url,
        "embedding_base_url": request.embedding_base_url
        or (request.base_url if request.base_url and not request.rag_base_url else "")
        or base.embedding_base_url
        or rag_base_url
        or base.base_url,
        "chat_model": request.chat_model or base.chat_model,
        "embedding_model": request.embedding_model or base.embedding_model,
        "max_pages": request.max_pages,
        "top_k": request.top_k,
        "use_visual_api": request.use_visual_api,
        "use_api_embeddings": request.use_api_embeddings,
        "force_rebuild_visual": request.force_rebuild_visual,
    }


def _document_details(repository: Repository, document_id: str) -> dict[str, Any]:
    pages = [_page_payload(page) for page in repository.list_pages(document_id)]
    evidence = [
        _evidence_payload(item, repository, include_full=False)
        for item in repository.list_evidence(document_id, mode="multimodal")
    ]
    return {
        "pages": pages,
        "evidence": evidence,
        "counts": _evidence_type_counts(evidence),
        "job": repository.latest_job_for_document(document_id),
        "messages": [_message_payload(repository, message) for message in repository.list_messages(document_id, limit=20)],
    }


def _evidence_type_counts(evidence: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in evidence:
        key = str(item.get("type") or "evidence")
        counts[key] = counts.get(key, 0) + 1
    return counts


def _message_payload(repository: Repository, message: dict[str, Any]) -> dict[str, Any]:
    payload = dict(message)
    evidence_rows = repository.get_evidence_by_ids(payload.get("evidence_ids") or [])
    evidence_records = [EvidenceRecord.from_dict(item) for item in evidence_rows]
    answer = str(payload.get("answer") or "")
    question = str(payload.get("question") or "")
    citation_audit = audit_answer_citations(answer, evidence_records)
    retrieval_summary = build_retrieval_summary(question, evidence_records)
    payload["evidence"] = [_evidence_payload(item, repository) for item in evidence_rows]
    payload["citation_audit"] = citation_audit
    payload["retrieval_summary"] = retrieval_summary
    payload["answer_trace"] = build_answer_trace(
        question=question,
        answer=answer,
        evidence=evidence_records,
        retrieval_summary=retrieval_summary,
        citation_audit=citation_audit,
        mode=str(payload.get("retrieval_mode") or "multimodal"),
        latency_ms=int(payload.get("latency_ms") or 0),
    )
    return payload


def _project_message_payload(
    repository: Repository,
    message: dict[str, Any],
    doc_names: dict[str, str],
) -> dict[str, Any]:
    payload = _message_payload(repository, message)
    for item in payload.get("evidence") or []:
        if isinstance(item, dict):
            item["document_filename"] = doc_names.get(str(item.get("document_id") or ""), "")
    payload["scope"] = "project"
    return payload


def _page_payload(page: dict[str, Any]) -> dict[str, Any]:
    payload = dict(page)
    payload["is_scanned"] = bool(payload.get("is_scanned"))
    payload["image_url"] = _storage_url(payload.get("image_path", ""))
    return payload


def _evidence_payload(
    item: dict[str, Any],
    repository: Repository,
    *,
    include_full: bool = True,
) -> dict[str, Any]:
    payload = dict(item)
    if not include_full:
        payload["content"] = _snippet(str(payload.get("content", "")))
    image_path = ""
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    if isinstance(metadata, dict):
        image_path = str(metadata.get("image_path") or "")
    if not image_path:
        try:
            page = repository.get_page(str(payload.get("page_id", "")))
        except (IndexError, KeyError, TypeError):
            page = None
        image_path = str(page.get("image_path", "")) if page else ""
    payload["image_url"] = _storage_url(image_path)
    payload["citation"] = f"第 {payload.get('page_no')} 页，{payload.get('title')}，证据 {payload.get('id')}"
    return payload


def _transform_evidence_list(
    evidence_list: list[Any],
    repository: Repository,
) -> list[dict[str, Any]]:
    """Transform evidence items to payload format, handling mixed types."""
    return [
        _evidence_payload(item, repository) if isinstance(item, dict) else item
        for item in evidence_list
    ]


def _storage_url(path_value: str) -> str | None:
    if not path_value:
        return None
    path = Path(path_value)
    try:
        relative = path.resolve().relative_to(STORAGE_ROOT.resolve())
    except ValueError:
        return None
    return "/storage/" + relative.as_posix()


def _snippet(text: str, limit: int = 260) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit] + "..."
