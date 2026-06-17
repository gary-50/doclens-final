from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import RuntimeConfig, config_with_overrides
from app.db.repository import Repository
from app.services.evidence.builder import build_text_evidence, build_visual_evidence
from app.services.indexing.vector_search import build_embeddings
from app.services.ingestion.image_loader import load_image_page
from app.services.ingestion.pdf_parser import render_pdf
from app.services.ingestion.ppt_converter import convert_ppt_to_pdf
from app.services.models.gateway import ModelGateway


def config_from_options(options: dict[str, Any]) -> RuntimeConfig:
    return config_with_overrides(
        provider=str(options.get("provider") or ""),
        api_key=str(options.get("api_key") or ""),
        base_url=str(options.get("base_url") or ""),
        vision_base_url=str(options.get("vision_base_url") or ""),
        embedding_base_url=str(options.get("embedding_base_url") or ""),
        chat_model=str(options.get("chat_model") or ""),
        embedding_model=str(options.get("embedding_model") or ""),
        max_pages=options.get("max_pages"),
        top_k=options.get("top_k"),
        use_visual_api=options.get("use_visual_api"),
        use_api_embeddings=options.get("use_api_embeddings"),
    )


def process_document(job_id: str, document_id: str, options: dict[str, Any]) -> None:
    repository = Repository()

    def progress(stage: str, message: str, percent: int) -> None:
        repository.update_job(job_id, status="running", stage=stage, message=message, percent=percent)

    try:
        config = config_from_options(options)
        gateway = ModelGateway(config)
        document = repository.get_document(document_id)
        if not document:
            raise RuntimeError("文档不存在。")

        progress("rendering", "正在渲染页面并抽取原生文本", 8)
        repository.update_document_status(document_id, "processing")
        source_path = Path(document["storage_path"])
        pages = _load_pages(source_path, document["file_type"], document_id, config)
        repository.replace_pages(document_id, [page.to_dict() for page in pages])
        repository.update_document_status(document_id, "processing", page_count=len(pages))

        progress("extracting_text", "正在构建正文和扫描页证据", 28)
        evidence = build_text_evidence(pages)

        if config.use_visual_api:
            progress("vision_analyzing", "正在生成页面视觉证据", 42)
            visual_evidence = build_visual_evidence(
                pages,
                gateway,
                force_rebuild=bool(options.get("force_rebuild_visual", False)),
                progress_callback=lambda current, total: progress(
                    "vision_analyzing",
                    f"正在生成页面视觉证据：{current}/{total}",
                    42 + int(28 * current / max(total, 1)),
                ),
            )
            evidence.extend(visual_evidence)

        progress("embedding", "正在写入证据并建立向量索引", 76)
        repository.replace_evidence(document_id, [item.to_dict() for item in evidence])
        provider, model, count = build_embeddings(repository, document_id, evidence, gateway)

        repository.update_document_status(document_id, "ready", page_count=len(pages))
        repository.update_job(
            job_id,
            status="ready",
            stage="ready",
            message=f"解析完成：{len(pages)} 页，{len(evidence)} 条证据，{count} 条向量（{provider}/{model}）",
            percent=100,
        )
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        repository.update_document_status(document_id, "failed", error_message=message)
        repository.update_job(
            job_id,
            status="failed",
            stage="failed",
            message="文档处理失败",
            percent=100,
            error_message=message,
        )
    finally:
        repository.close()


def _load_pages(
    source_path: Path,
    file_type: str,
    document_id: str,
    config: RuntimeConfig,
):
    if file_type == "pdf":
        return render_pdf(source_path, document_id, config.max_pages, config.render_zoom)
    if file_type == "image":
        return load_image_page(source_path, document_id)
    if file_type == "pptx":
        pdf_path = convert_ppt_to_pdf(source_path, document_id)
        return render_pdf(pdf_path, document_id, config.max_pages, config.render_zoom)
    raise RuntimeError(f"不支持的文件类型：{file_type}")
