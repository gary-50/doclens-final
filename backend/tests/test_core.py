from __future__ import annotations

import subprocess

import fitz
import pytest
from PIL import Image

from app.services.ingestion import image_loader, pdf_parser, ppt_converter
from app.services.ingestion.image_loader import load_image_page
from app.services.ingestion.pdf_parser import render_pdf, split_text
from app.services.ingestion.ppt_converter import convert_ppt_to_pdf
from app.services.models.gateway import ModelGateway, local_hash_embedding
from app.core.config import RuntimeConfig
from app.api import routes
from app.api.routes import _message_payload
from app.db.repository import Repository
from app.db.session import connect, init_db
from app.services.evaluation import evaluation_summary, format_evaluation_markdown
from app.services.indexing import vector_search
from app.services.indexing.vector_search import _embedding_inputs, question_type, retrieve, retrieve_across_documents
from app.services.evidence.builder import build_text_evidence, build_visual_evidence
from app.services.qa.answerer import _try_direct_local_answer, answer_question, audit_answer_citations, build_answer_trace
from app.services.qa.project_answerer import answer_project_question
from app.services.schemas import EvidenceRecord, PageRecord
from evaluation.scripts.backend_contract import EVALUATION_REQUIRED_OPENAPI_ENDPOINTS, missing_backend_contract_endpoints
from evaluation.scripts.run_evaluation import load_questions


def test_split_text_keeps_short_text() -> None:
    assert split_text("第一段\n\n第二段", max_chars=100) == ["第一段\n\n第二段"]


def test_render_pdf_rejects_encrypted_pdf(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pdf_parser, "PAGES_DIR", tmp_path / "pages")
    encrypted_path = tmp_path / "encrypted.pdf"
    document = fitz.open()
    document.new_page().insert_text((72, 72), "secret")
    document.save(
        encrypted_path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-pass",
        user_pw="user-pass",
    )
    document.close()

    with pytest.raises(ValueError, match="PDF 已加密"):
        render_pdf(encrypted_path, "doc_encrypted", max_pages=1, zoom=1.0)


def test_load_image_page_rejects_decompression_bomb(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DOCLENS_MAX_RENDER_PIXELS", "1000000")
    monkeypatch.setattr(image_loader, "PAGES_DIR", tmp_path / "pages")
    image_path = tmp_path / "large.png"
    Image.new("RGB", (1500, 1500), "white").save(image_path)

    with pytest.raises(ValueError, match="图片无法解析或尺寸过大"):
        load_image_page(image_path, "doc_large_image")


def test_convert_ppt_to_pdf_reports_timeout(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ppt_converter, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ppt_converter.shutil, "which", lambda name: "soffice")

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="soffice", timeout=120)

    monkeypatch.setattr(ppt_converter.subprocess, "run", raise_timeout)

    with pytest.raises(RuntimeError, match="转 PDF 超时"):
        convert_ppt_to_pdf(tmp_path / "slides.pptx", "doc_ppt")


def test_local_hash_embeddings_are_stable() -> None:
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))
    first = gateway.embed_texts(["多模态 RAG"])[0]
    second = gateway.embed_texts(["多模态 RAG"])[0]
    assert first == second
    assert len(first) == 256


def test_embedding_inputs_crop_visual_regions_without_polluting_text_evidence(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(vector_search, "CACHE_DIR", tmp_path / "cache")
    page_image = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(page_image)

    class PageRepository:
        def get_page(self, page_id: str) -> dict[str, object]:
            assert page_id == "doc_p1"
            return {"id": page_id, "image_path": str(page_image)}

    evidence = [
        EvidenceRecord(
            id="doc_p1_text1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块",
            content="PDF 原生文本只需要文本向量。",
        ),
        EvidenceRecord(
            id="doc_p1_table1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="table",
            title="表格",
            content="表格区域应使用 bbox 裁剪图向量。",
            bbox=[0.25, 0.2, 0.75, 0.65],
        ),
        EvidenceRecord(
            id="doc_p1_summary",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="page_summary",
            title="页面摘要",
            content="页面摘要使用整页截图向量。",
        ),
    ]

    inputs = _embedding_inputs(PageRepository(), evidence)  # type: ignore[arg-type]

    assert inputs[0]["modality"] == "text"
    assert inputs[0]["image_path"] == ""
    assert inputs[1]["modality"] == "image-region"
    assert inputs[1]["image_path"].endswith(".jpg")
    assert inputs[1]["image_path"] != str(page_image)
    assert inputs[2]["modality"] == "image-page"
    assert inputs[2]["image_path"] == str(page_image)

    with Image.open(inputs[1]["image_path"]) as crop:
        assert crop.width < 400
        assert crop.height < 300


def test_model_override_accepts_separate_rag_and_vision_urls() -> None:
    request = routes.AskRequest(
        question="图表说明了什么？",
        provider="qwen",
        api_key="fake-key",
        rag_base_url="https://rag.example/v1",
        vision_base_url="https://vision.example/v1",
    )

    config = request.to_runtime_config()

    assert config.base_url == "https://rag.example/v1"
    assert "dashscope.aliyuncs.com" in config.embedding_base_url
    assert config.vision_base_url == "https://vision.example/v1"


def test_model_override_accepts_explicit_embedding_url() -> None:
    request = routes.AskRequest(
        question="图表说明了什么？",
        provider="qwen",
        api_key="fake-key",
        rag_base_url="https://rag.example/v1",
        vision_base_url="https://vision.example/v1",
        embedding_base_url="https://embedding.example/v1",
    )

    config = request.to_runtime_config()

    assert config.base_url == "https://rag.example/v1"
    assert config.embedding_base_url == "https://embedding.example/v1"
    assert config.vision_base_url == "https://vision.example/v1"


def test_prepare_options_keeps_legacy_base_url_for_all_model_calls() -> None:
    request = routes.PrepareRequest(base_url="https://legacy.example/v1", api_key="fake-key")

    options = routes._prepare_options(request)

    assert options["base_url"] == "https://legacy.example/v1"
    assert options["embedding_base_url"] == "https://legacy.example/v1"
    assert options["vision_base_url"] == "https://legacy.example/v1"


def test_question_type_prioritizes_formula_over_contains_table_character() -> None:
    assert question_type("公式 Score 表示什么？") == "formula_question"


def test_question_type_detects_table_by_metric_words() -> None:
    assert question_type("Table 1 中哪个系统在 ChartQA 上准确率最高？") == "table_question"


def test_question_type_detects_score_weight_questions_as_table() -> None:
    assert question_type("评分标准中系统实现占多少权重？") == "table_question"


def test_question_type_detects_cross_page_structured_questions() -> None:
    assert question_type("对比第 1 页和第 2 页的结构化证据，分别支持什么结论？") == "cross_page_question"


def test_evaluation_summary_ranks_modes_and_writes_report_conclusion() -> None:
    rows = [
        {
            "question_id": "q1",
            "mode": "text",
            "recall_at_k": "0.50",
            "type_hit": "0.33",
            "latency_ms": "8",
            "expected_pages": "[1, 2]",
            "retrieved_pages": "[1]",
            "expected_types": '["table", "page_summary"]',
            "retrieved_types": '["text"]',
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
        },
        {
            "question_id": "q1",
            "mode": "summary",
            "recall_at_k": "0.67",
            "type_hit": "0.66",
            "latency_ms": "10",
            "expected_pages": "[1, 2]",
            "retrieved_pages": "[1, 2]",
            "expected_types": '["table", "page_summary"]',
            "retrieved_types": '["page_summary"]',
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
        },
        {
            "question_id": "q1",
            "mode": "multimodal",
            "recall_at_k": "1.00",
            "type_hit": "1.00",
            "latency_ms": "12",
            "expected_pages": "[1, 2]",
            "retrieved_pages": "[1, 2]",
            "expected_types": '["table", "page_summary"]',
            "retrieved_types": '["table", "page_summary"]',
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
        },
    ]

    summary = evaluation_summary(rows)

    ranked_modes = summary["ranked_modes"]
    conclusion = summary["conclusion"]
    assert summary["row_count"] == 3
    assert [item["mode"] for item in ranked_modes] == ["multimodal", "summary", "text"]
    assert ranked_modes[0]["label"] == "多模态"
    assert ranked_modes[0]["decision_score"] > ranked_modes[-1]["decision_score"]
    assert conclusion["best_mode"] == "multimodal"
    assert conclusion["baseline_mode"] == "text"
    assert conclusion["delta"]["recall_at_k"] == 0.5
    assert "多模态综合最优" in conclusion["headline"]
    assert "统一多模态 evidence" in conclusion["report_sentence"]
    profile = summary["dataset_profile"]
    assert profile["question_count"] == 1
    assert profile["mode_count"] == 3
    assert profile["page_count"] == 2
    assert profile["structured_question_count"] == 1
    assert profile["structured_question_ratio"] == 1.0
    stress_profile = summary["stress_profile"]
    assert stress_profile["status"] == "insufficient"
    assert stress_profile["label"] == "需要压力样本"
    assert stress_profile["question_count"] == 1
    assert stress_profile["flat_metric_count"] >= 3
    assert any(item["label"] == "题量" and item["status"] == "warning" for item in stress_profile["gates"])
    assert any("扫描件" in item or "PPT" in item for item in stress_profile["recommended_cases"])
    diagnostics = summary["diagnostics"]
    assert diagnostics["weak_case_count"] == 2
    assert diagnostics["page_miss_count"] == 2
    assert diagnostics["type_miss_count"] == 2
    assert diagnostics["bbox_miss_count"] == 0
    assert diagnostics["weak_cases"][0]["mode"] == "text"
    assert "证据类型不足" in diagnostics["weak_cases"][0]["issue"]
    assert diagnostics["recommendations"]
    ablation = summary["ablation"]
    assert ablation["available"] is True
    assert ablation["baseline_mode"] == "text"
    assert ablation["best_mode"] == "multimodal"
    assert len(ablation["metric_deltas"]) == 5
    assert len(ablation["gates"]) == 6
    assert len(ablation["mode_cards"]) == 3
    assert ablation["metric_deltas"][0]["label"] == "Recall@K"
    assert ablation["metric_deltas"][0]["delta"] == 0.5
    assert any(item["label"] == "Recall@K" for item in ablation["contribution_stack"])
    assert ablation["next_actions"]
    credibility = summary["credibility_profile"]
    assert credibility["available"] is True
    assert credibility["ceiling_effect"]["active"] is False
    assert any(item["label"] == "边界证据" and item["status"] == "passed" for item in credibility["gates"])
    assert credibility["next_stress_questions"]


def test_evaluation_summary_does_not_award_multimodal_tie_bonus() -> None:
    rows = [
        {
            "question_id": "q1",
            "mode": "text",
            "recall_at_k": "1.00",
            "type_hit": "1.00",
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
            "latency_ms": "10",
        },
        {
            "question_id": "q1",
            "mode": "summary",
            "recall_at_k": "1.00",
            "type_hit": "1.00",
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
            "latency_ms": "12",
        },
        {
            "question_id": "q1",
            "mode": "multimodal",
            "recall_at_k": "1.00",
            "type_hit": "1.00",
            "bbox_hit": "1.00",
            "answer_hit": "1.00",
            "citation_pass": "1.00",
            "latency_ms": "18",
        },
    ]

    summary = evaluation_summary(rows)

    assert summary["ranked_modes"][0]["mode"] == "text"
    assert all(item["capability_bonus"] == 0.0 for item in summary["ranked_modes"])
    assert summary["conclusion"]["best_mode"] == "text"
    assert "不能把多模态优势写成已经被指标证明" in summary["conclusion"]["report_sentence"]
    credibility = summary["credibility_profile"]
    assert credibility["status"] == "ceiling_effect"
    assert credibility["ceiling_effect"]["active"] is True
    assert credibility["label"] == "高分但需压测"
    assert any(item["label"] == "天花板复核" and item["status"] == "warning" for item in credibility["gates"])


def test_evaluation_markdown_includes_report_ready_summary() -> None:
    rows = [
        {"question_id": "q1", "mode": "text", "recall_at_k": 0.5, "type_hit": 0.0, "latency_ms": 20},
        {"question_id": "q1", "mode": "summary", "recall_at_k": 0.75, "type_hit": 0.5, "latency_ms": 18},
        {"question_id": "q1", "mode": "multimodal", "recall_at_k": 1.0, "type_hit": 1.0, "latency_ms": 22},
    ]

    markdown = format_evaluation_markdown(rows)

    assert "# DocLens 三模式评测结果" in markdown
    assert "## 实验结论" in markdown
    assert "题集画像" in markdown
    assert "## 综合排序" in markdown
    assert "BBox Hit" in markdown
    assert "Answer Hit" in markdown
    assert "Citation Pass" in markdown
    assert "## 消融实验驾驶舱" in markdown
    assert "| Metric | Baseline | Best | Delta | Gate |" in markdown
    assert "关键实验动作" in markdown
    assert "## 可信度与天花板效应" in markdown
    assert "下一批压力题" in markdown
    assert "## 压力测试画像" in markdown
    assert "建议压力样本" in markdown
    assert "## 失败案例与改进动作" in markdown
    assert "多模态综合最优" in markdown
    assert "| 1 | 多模态 |" in markdown
    assert "## 明细记录" in markdown


def test_evaluation_summary_tracks_answer_and_citation_metrics() -> None:
    rows = [
        {
            "question_id": "q1",
            "mode": "text",
            "recall_at_k": 1.0,
            "type_hit": 1.0,
            "bbox_hit": 1.0,
            "answer_hit": 0.0,
            "citation_pass": 0.0,
            "latency_ms": 12,
        },
        {
            "question_id": "q1",
            "mode": "multimodal",
            "recall_at_k": 1.0,
            "type_hit": 1.0,
            "bbox_hit": 1.0,
            "answer_hit": 1.0,
            "citation_pass": 1.0,
            "latency_ms": 18,
        },
    ]

    summary = evaluation_summary(rows)

    assert summary["modes"]["text"]["answer_hit"] == 0.0
    assert summary["modes"]["text"]["citation_pass"] == 0.0
    assert summary["diagnostics"]["answer_miss_count"] == 1
    assert summary["diagnostics"]["citation_miss_count"] == 1
    assert "答案缺少预期关键事实" in summary["diagnostics"]["weak_cases"][0]["issue"]
    assert "引用自检未通过" in summary["diagnostics"]["weak_cases"][0]["issue"]
    assert summary["ranked_modes"][0]["mode"] == "multimodal"


def test_evaluation_summary_tracks_bbox_hit_as_delivery_metric() -> None:
    rows = [
        {
            "question_id": "q1",
            "mode": "text",
            "recall_at_k": 1.0,
            "type_hit": 1.0,
            "bbox_hit": 0.0,
            "latency_ms": 12,
            "expected_types": '["table", "page_summary"]',
            "retrieved_types": '["table", "page_summary"]',
        },
        {
            "question_id": "q1",
            "mode": "multimodal",
            "recall_at_k": 1.0,
            "type_hit": 1.0,
            "bbox_hit": 1.0,
            "latency_ms": 18,
            "expected_types": '["table", "page_summary"]',
            "retrieved_types": '["table", "page_summary"]',
        },
    ]

    summary = evaluation_summary(rows)

    assert summary["modes"]["text"]["bbox_hit"] == 0.0
    assert summary["diagnostics"]["bbox_miss_count"] == 1
    assert "bbox" in summary["diagnostics"]["weak_cases"][0]["issue"]
    assert summary["ranked_modes"][0]["mode"] == "multimodal"


def test_evaluation_summary_excludes_missing_gold_metrics() -> None:
    rows = [
        {
            "question_id": "q1",
            "mode": "text",
            "recall_at_k": None,
            "type_hit": 1.0,
            "bbox_hit": None,
            "answer_hit": None,
            "citation_pass": 1.0,
            "latency_ms": 10,
        },
        {
            "question_id": "q1",
            "mode": "multimodal",
            "recall_at_k": None,
            "type_hit": 1.0,
            "bbox_hit": None,
            "answer_hit": None,
            "citation_pass": 1.0,
            "latency_ms": 12,
        },
    ]

    summary = evaluation_summary(rows)
    markdown = format_evaluation_markdown(rows, summary=summary)

    assert summary["modes"]["text"]["recall_at_k"] is None
    assert summary["modes"]["text"]["answer_hit"] is None
    assert summary["modes"]["text"]["recall_at_k_count"] == 0
    assert summary["modes"]["text"]["answer_hit_count"] == 0
    assert summary["diagnostics"]["weak_case_count"] == 0
    unavailable = [item for item in summary["ablation"]["metric_deltas"] if item["status"] == "unavailable"]
    assert {item["key"] for item in unavailable} >= {"recall_at_k", "bbox_hit", "answer_hit"}
    assert "未计入（缺少 gold）" in markdown
    assert "| 1 | 纯文本" in markdown
    assert "| 1 | 纯文本 | 0.999 | - | 1.00 | - | - | 1.00 | 10 ms |" in markdown


def test_run_evaluation_load_questions_accepts_wrapped_dataset(tmp_path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(
        '{"dataset": {"questions": [{"id": "q1", "document_id": "doc", "question": "Q?"}]}}',
        encoding="utf-8",
    )

    questions = load_questions(path)

    assert questions == [{"id": "q1", "document_id": "doc", "question": "Q?"}]


def test_run_evaluation_detects_stale_backend_contract() -> None:
    old_openapi = {
        "paths": {
            "/api/health": {"get": {}},
            "/api/documents/{document_id}/ask": {"post": {}},
        }
    }

    missing = missing_backend_contract_endpoints(old_openapi, EVALUATION_REQUIRED_OPENAPI_ENDPOINTS)

    assert "POST /api/documents/upload" in missing
    assert "POST /api/projects/{project_id}/ask" in missing
    assert "GET /api/evaluation/latest" in missing


def test_run_evaluation_accepts_current_backend_contract() -> None:
    openapi = {"paths": {path: {method.lower(): {}} for method, path in EVALUATION_REQUIRED_OPENAPI_ENDPOINTS}}

    assert missing_backend_contract_endpoints(openapi, EVALUATION_REQUIRED_OPENAPI_ENDPOINTS) == []


def test_backend_contract_detects_wrong_http_method() -> None:
    openapi = {"paths": {"/api/documents/{document_id}/ask": {"get": {}}}}

    missing = missing_backend_contract_endpoints(openapi, {("POST", "/api/documents/{document_id}/ask")})

    assert missing == ["POST /api/documents/{document_id}/ask"]


def test_health_exposes_runtime_contract_metadata() -> None:
    payload = routes.health()

    assert payload["app_version"] == routes.APP_VERSION
    assert payload["feature_contract"] == routes.FEATURE_CONTRACT_VERSION
    assert "document-upload" in payload["capabilities"]
    assert "session-management" in payload["capabilities"]
    assert "project-ask" in payload["capabilities"]
    assert "evaluation-report" in payload["capabilities"]
    assert "answer-trace" in payload["capabilities"]


def test_rule_layout_evidence_gets_normalized_bbox() -> None:
    page = PageRecord(
        id="doc_p1",
        document_id="doc",
        page_no=1,
        image_path="page.png",
        width=1000,
        height=1400,
        raw_text=(
            "Table 1. Comparison between pure-text RAG and multimodal RAG\n"
            "System DocVQA ChartQA Citation\n"
            "Pure-text RAG 71 52 Medium\n"
            "Direct VLM QA 76 68 Low\n"
            "Multimodal RAG 84 79 High"
        ),
        text_blocks=[
            {"text": "Table 1. Comparison between pure-text RAG and multimodal RAG", "bbox": [0.08, 0.18, 0.62, 0.21]},
            {"text": "System DocVQA ChartQA Citation", "bbox": [0.10, 0.24, 0.68, 0.27]},
            {"text": "Pure-text RAG 71 52 Medium", "bbox": [0.10, 0.29, 0.67, 0.32]},
            {"text": "Direct VLM QA 76 68 Low", "bbox": [0.10, 0.34, 0.66, 0.37]},
            {"text": "Multimodal RAG 84 79 High", "bbox": [0.10, 0.39, 0.66, 0.42]},
        ],
    )

    evidence = build_text_evidence([page])
    table = next(item for item in evidence if item.type == "table")

    assert table.bbox is not None
    assert table.metadata["bbox_source"] == "pdf_text_blocks"
    assert all(0 <= value <= 1 for value in table.bbox)
    assert table.bbox[0] < 0.1
    assert table.bbox[3] > 0.4


def test_rule_layout_evidence_keeps_figure_alias_for_chart_questions() -> None:
    page = PageRecord(
        id="doc_p1",
        document_id="doc",
        page_no=1,
        image_path="page.png",
        width=1000,
        height=1400,
        raw_text=(
            "Figure 1. Accuracy trend on document QA tasks\n"
            "Text OCR MM-RAG\n"
            "58 63 66 62 72 84\n"
            "Pure-text RAG Multimodal RAG"
        ),
        text_blocks=[
            {"text": "Figure 1. Accuracy trend on document QA tasks", "bbox": [0.12, 0.18, 0.70, 0.22]},
            {"text": "58 63 66 62 72 84", "bbox": [0.14, 0.26, 0.66, 0.35]},
            {"text": "Pure-text RAG Multimodal RAG", "bbox": [0.14, 0.40, 0.66, 0.44]},
        ],
    )

    evidence = build_text_evidence([page])
    types = {item.type for item in evidence}
    figure = next(item for item in evidence if item.type == "figure")
    chart = next(item for item in evidence if item.type == "chart")

    assert {"figure", "chart"} <= types
    assert figure.bbox == chart.bbox
    assert figure.metadata["heuristic"] == "figure_caption"


def test_rule_layout_evidence_extracts_chinese_score_table() -> None:
    page = PageRecord(
        id="doc_p1",
        document_id="doc",
        page_no=1,
        image_path="page.png",
        width=1000,
        height=1400,
        raw_text=(
            "1.2 评分标准\n"
            "评分项 权重 说明\n"
            "开题报告 20% 调研深度、方案可行性、工作量规划\n"
            "系统实现 30% 代码质量、功能完整性、创新性\n"
            "实验评测 20% 实验设计合理性、指标选择、结果分析\n"
            "最终汇报 30% Demo演示效果、报告清晰度、团队协作"
        ),
        text_blocks=[
            {"text": "1.2 评分标准", "bbox": [0.14, 0.67, 0.32, 0.69]},
            {"text": "评分项 权重 说明", "bbox": [0.27, 0.71, 0.48, 0.73]},
            {"text": "开题报告 20% 调研深度、方案可行性、工作量规划", "bbox": [0.27, 0.74, 0.72, 0.75]},
            {"text": "系统实现 30% 代码质量、功能完整性、创新性", "bbox": [0.27, 0.76, 0.68, 0.78]},
            {"text": "实验评测 20% 实验设计合理性、指标选择、结果分析", "bbox": [0.27, 0.79, 0.72, 0.81]},
            {"text": "最终汇报 30% Demo演示效果、报告清晰度、团队协作", "bbox": [0.27, 0.82, 0.72, 0.83]},
        ],
    )

    evidence = build_text_evidence([page])
    table = next(item for item in evidence if item.type == "table")

    assert table.bbox is not None
    assert "系统实现: 30%" in table.content
    assert "最终汇报: 30%" in table.content


def test_rule_layout_evidence_extracts_metric_table() -> None:
    page = PageRecord(
        id="doc_p10",
        document_id="doc",
        page_no=10,
        image_path="page.png",
        width=1000,
        height=1400,
        raw_text=(
            "3.1 常用评测指标\n"
            "任务类型 推荐指标\n"
            "VQA 准确率（Accuracy）、F1 Score\n"
            "Image Caption BLEU、ROUGE、CIDEr、METEOR\n"
            "视频问答 准确率、时间戳精度\n"
            "Agent导航 成功率、SPL、路径长度\n"
            "AIGC生成 CLIP Score、FID、人工主观打分\n"
            "Table 1: 常用评测指标汇总"
        ),
        text_blocks=[
            {"text": "任务类型 推荐指标", "bbox": [0.30, 0.21, 0.52, 0.23]},
            {"text": "VQA 准确率（Accuracy）、F1 Score", "bbox": [0.30, 0.24, 0.69, 0.26]},
            {"text": "Image Caption BLEU、ROUGE、CIDEr、METEOR", "bbox": [0.30, 0.27, 0.67, 0.28]},
            {"text": "视频问答 准确率、时间戳精度", "bbox": [0.30, 0.29, 0.61, 0.31]},
            {"text": "Agent导航 成功率、SPL、路径长度", "bbox": [0.30, 0.32, 0.63, 0.33]},
            {"text": "AIGC生成 CLIP Score、FID、人工主观打分", "bbox": [0.30, 0.34, 0.70, 0.36]},
            {"text": "Table 1: 常用评测指标汇总", "bbox": [0.39, 0.39, 0.61, 0.40]},
        ],
    )

    evidence = build_text_evidence([page])
    table = next(item for item in evidence if item.type == "table")

    assert table.bbox is not None
    assert "视频问答: 准确率、时间戳精度" in table.content
    assert "AIGC生成: CLIP Score、FID、人工主观打分" in table.content


class FakeVisionGateway:
    config = RuntimeConfig(
        api_key="fake-key",
        chat_model="unit-test-vision",
        use_api_embeddings=False,
    )

    def vision_chat(self, prompt: str, image_path: str, *, force_refresh: bool = False) -> str:
        del prompt, image_path, force_refresh
        return (
            '{"summary":"视觉摘要",'
            '"elements":[{"type":"table","title":"Table A","summary":"A table",'
            '"bbox":[0.1,0.2,0.8,0.5]}]}'
        )


def test_visual_evidence_builder_records_api_elements_with_bbox() -> None:
    page = PageRecord(
        id="doc_vision_unit_p1",
        document_id="doc_vision_unit",
        page_no=1,
        image_path="unit-page.png",
        width=1000,
        height=1400,
        raw_text="Table A compares retrieval modes.",
    )

    evidence = build_visual_evidence([page], FakeVisionGateway(), force_rebuild=True)  # type: ignore[arg-type]

    summary = next(item for item in evidence if item.type == "page_summary")
    table = next(item for item in evidence if item.type == "table")
    assert summary.source == "vision_api"
    assert summary.content == "视觉摘要"
    assert table.source == "vision_api"
    assert table.title == "Table A"
    assert table.content == "A table"
    assert table.bbox == [0.1, 0.2, 0.8, 0.5]


class FakeRetrievalRepository:
    def list_embeddings(self, document_id: str, provider: str, model: str, *, mode: str) -> list[dict[str, object]]:
        del document_id, provider, model
        allowed = {
            "text": {"text", "ocr_text"},
            "summary": {"text", "ocr_text", "page_summary"},
            "multimodal": {"text", "ocr_text", "page_summary", "table", "chart", "figure", "formula"},
        }[mode]
        rows = []
        for item in self._evidence:
            if item.type in allowed:
                rows.append({"vector": [1.0] * 256, "evidence": item.to_dict()})
        return rows

    def list_evidence(
        self,
        document_id: str,
        *,
        page_no: int | None = None,
        mode: str = "multimodal",
    ) -> list[dict[str, object]]:
        del document_id, mode
        return [item.to_dict() for item in self._evidence if page_no is None or item.page_no == page_no]

    def __init__(self) -> None:
        self._evidence = [
            EvidenceRecord(
                id="doc_p2_text1",
                document_id="doc",
                page_id="doc_p2",
                page_no=2,
                type="text",
                title="正文块",
                content="Table 1 compares systems on ChartQA.",
            ),
            EvidenceRecord(
                id="doc_p2_summary",
                document_id="doc",
                page_id="doc_p2",
                page_no=2,
                type="page_summary",
                title="页面摘要",
                content="Table and formula evidence.",
            ),
            EvidenceRecord(
                id="doc_p2_table",
                document_id="doc",
                page_id="doc_p2",
                page_no=2,
                type="table",
                title="规则识别表格",
                content="Multimodal RAG has the highest ChartQA score.",
            ),
        ]


def test_text_retrieval_adds_same_page_structured_companion() -> None:
    repository = FakeRetrievalRepository()
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve(
        repository,
        "doc",
        "Table 1 中哪个系统在 ChartQA 上准确率最高？",
        gateway,
        top_k=2,
        mode="text",
    )

    assert [item.type for item in hits] == ["text", "table"]
    assert hits[1].metadata["retrieval_companion"] is True


def test_semantic_query_expansion_boosts_cross_lingual_table_evidence() -> None:
    repository = FakeRetrievalRepository()
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve(
        repository,
        "doc",
        "哪个系统准确率最高？",
        gateway,
        top_k=1,
        mode="multimodal",
    )

    assert hits[0].type == "table"
    retrieval = hits[0].metadata["retrieval"]
    assert retrieval["semantic_boost"] > 0
    assert {"highest", "score"} & set(retrieval["matched_expansions"])


def test_retrieval_diversifies_same_score_hits_across_page_and_type() -> None:
    repository = FakeRetrievalRepository()
    repository._evidence = [
        EvidenceRecord(
            id="doc_p1_text1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块 1",
            content="The course goal is document understanding.",
        ),
        EvidenceRecord(
            id="doc_p1_text2",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块 2",
            content="The course goal is document understanding.",
        ),
        EvidenceRecord(
            id="doc_p2_text1",
            document_id="doc",
            page_id="doc_p2",
            page_no=2,
            type="text",
            title="正文块 3",
            content="The course goal is document understanding.",
        ),
        EvidenceRecord(
            id="doc_p3_summary",
            document_id="doc",
            page_id="doc_p3",
            page_no=3,
            type="page_summary",
            title="页面摘要",
            content="The course goal is document understanding.",
        ),
    ]
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve(repository, "doc", "课程主要目标是什么？", gateway, top_k=2, mode="multimodal")

    assert [item.id for item in hits] == ["doc_p1_text1", "doc_p3_summary"]
    retrieval = hits[1].metadata["retrieval"]
    assert retrieval["coverage_boost"] > 0
    assert retrieval["redundancy_penalty"] == 0
    assert retrieval["diversity_rank"] == 2


def test_companion_retrieval_can_replace_duplicate_hits_when_top_k_is_full() -> None:
    repository = FakeRetrievalRepository()
    repository._evidence = [
        EvidenceRecord(
            id="doc_p1_text1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块 1",
            content="Figure 1 shows an accuracy trend.",
        ),
        EvidenceRecord(
            id="doc_p1_text2",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块 2",
            content="Text OCR MM-RAG 58 63 66 62 72 84.",
        ),
        EvidenceRecord(
            id="doc_p1_summary",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="page_summary",
            title="页面摘要",
            content="The page summarizes Figure 1.",
        ),
        EvidenceRecord(
            id="doc_p1_chart",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="chart",
            title="规则识别图表",
            content="Accuracy trend chart.",
        ),
        EvidenceRecord(
            id="doc_p1_figure",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="figure",
            title="规则识别图形",
            content="Figure 1 caption and visual trend.",
        ),
    ]
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve(repository, "doc", "Figure 1 表示什么趋势？", gateway, top_k=3, mode="summary")

    assert len(hits) == 3
    assert {"chart", "figure"} <= {item.type for item in hits}


def test_text_question_adds_page_summary_companion_for_context() -> None:
    repository = FakeRetrievalRepository()
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve(repository, "doc", "这个文档系统的主要目标是什么？", gateway, top_k=3, mode="text")

    assert {"text", "page_summary"} <= {item.type for item in hits}


class FakeProjectRepository:
    """两份 ready 文档 + 一份 processing 文档的项目仓储，用于跨文档问答测试。"""

    def __init__(self) -> None:
        self.project_messages: list[dict[str, object]] = []
        self.project_sessions: list[dict[str, object]] = []
        self._documents = [
            {"id": "demo", "filename": "demo_sample_document.pdf", "status": "ready", "project_id": "default"},
            {"id": "course", "filename": "课程作业说明.pdf", "status": "ready", "project_id": "default"},
            {"id": "draft", "filename": "draft.pdf", "status": "processing", "project_id": "default"},
        ]
        self._evidence = {
            "demo": [
                EvidenceRecord(
                    id="demo_p2_table",
                    document_id="demo",
                    page_id="demo_p2",
                    page_no=2,
                    type="table",
                    title="Table 1",
                    content="Multimodal RAG reaches 79 accuracy on ChartQA, higher than pure-text RAG 52.",
                ),
            ],
            "course": [
                EvidenceRecord(
                    id="course_p4_summary",
                    document_id="course",
                    page_id="course_p4",
                    page_no=4,
                    type="page_summary",
                    title="页面摘要",
                    content="题目3验收标准要求对比纯文本 RAG 与多模态 RAG 的效果差异，回答需标注引用页码。",
                ),
            ],
            "draft": [
                EvidenceRecord(
                    id="draft_p1_text",
                    document_id="draft",
                    page_id="draft_p1",
                    page_no=1,
                    type="text",
                    title="正文块",
                    content="未完成解析的文档不应进入跨文档检索。",
                ),
            ],
        }

    def list_documents(self, *, project_id: str | None = None) -> list[dict[str, object]]:
        return [doc for doc in self._documents if project_id in (None, doc["project_id"])]

    def list_embeddings(self, document_id: str, provider: str, model: str, *, mode: str) -> list[dict[str, object]]:
        del provider, model, mode
        return [
            {"vector": [1.0] * 256, "evidence": item.to_dict()}
            for item in self._evidence.get(document_id, [])
        ]

    def list_pages_for_documents(self, document_ids: list[str]) -> dict[str, list[dict[str, object]]]:
        return {document_id: [] for document_id in document_ids}

    def add_project_message(self, **kwargs: object) -> dict[str, object]:
        message = {"id": f"pmsg_{len(self.project_messages) + 1}", **kwargs}
        self.project_messages.append(message)
        return message

    def create_project_session(
        self,
        *,
        project_id: str,
        title: str = "新对话",
        title_source: str = "auto",
    ) -> dict[str, object]:
        session = {
            "id": f"pqa_{len(self.project_sessions) + 1}",
            "project_id": project_id,
            "title": title,
            "title_source": title_source,
        }
        self.project_sessions.append(session)
        return session

    def get_or_create_project_session(self, *, project_id: str, session_id: str | None) -> dict[str, object]:
        if session_id:
            for session in self.project_sessions:
                if session["id"] == session_id and session["project_id"] == project_id:
                    return session
        return self.create_project_session(project_id=project_id)

    def update_project_session(
        self,
        *,
        project_id: str,
        session_id: str,
        title: str | None = None,
        title_source: str | None = None,
    ) -> dict[str, object] | None:
        for session in self.project_sessions:
            if session["id"] == session_id and session["project_id"] == project_id:
                if title is not None:
                    session["title"] = title
                if title_source is not None:
                    session["title_source"] = title_source
                return session
        return None

    def list_project_messages(
        self,
        project_id: str,
        limit: int = 50,
        *,
        session_id: str | None = None,
    ) -> list[dict[str, object]]:
        messages = [item for item in reversed(self.project_messages) if item.get("project_id") == project_id]
        if session_id:
            messages = [item for item in messages if item.get("session_id") == session_id]
        return messages[:limit]


class CountingEmbedGateway(ModelGateway):
    def __init__(self, config: RuntimeConfig) -> None:
        super().__init__(config)
        self.embed_calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        return super().embed_texts(texts)


class PromptCaptureGateway(ModelGateway):
    def __init__(self, config: RuntimeConfig) -> None:
        super().__init__(config)
        self.chat_prompts: list[str] = []
        self.vision_prompts: list[str] = []
        self.vision_images: list[str] = []

    def chat(self, prompt: str) -> str:
        self.chat_prompts.append(prompt)
        if "生成一个简短中文标题" in prompt:
            return "验收标准追问"
        return "根据当前会话历史和候选证据回答。[第 4 页，证据 course_p4_summary]"

    def vision_chat(self, prompt: str, image_path: str, *, force_refresh: bool = False) -> str:
        del force_refresh
        self.vision_prompts.append(prompt)
        self.vision_images.append(str(image_path))
        return "直接答案：92\n\n我直接读取页面原图中的蓝色条形得到该数值。[第 1 页，证据 doc_p1_image]"


class FakeImageFirstRepository:
    def __init__(self, image_path: str) -> None:
        self.messages: list[dict[str, object]] = []
        self.sessions: list[dict[str, object]] = []
        self.image_path = image_path
        self._evidence = [
            EvidenceRecord(
                id="doc_p1_summary",
                document_id="doc",
                page_id="doc_p1",
                page_no=1,
                type="page_summary",
                title="页面摘要",
                content="图表展示多个群体的支持比例，但摘要没有描述颜色。",
                score=0.9,
            ),
            EvidenceRecord(
                id="doc_p1_image",
                document_id="doc",
                page_id="doc_p1",
                page_no=1,
                type="page_image",
                title="页面图像",
                content="整页截图，可读取颜色、位置和数值。",
                score=0.8,
            ),
        ]

    def list_embeddings(self, document_id: str, provider: str, model: str, *, mode: str) -> list[dict[str, object]]:
        del document_id, provider, model, mode
        return [{"vector": [1.0] * 256, "evidence": item.to_dict()} for item in self._evidence]

    def list_evidence(self, document_id: str, *, page_no: int | None = None, mode: str = "multimodal") -> list[dict[str, object]]:
        del document_id, mode
        return [item.to_dict() for item in self._evidence if page_no is None or item.page_no == page_no]

    def list_pages(self, document_id: str) -> list[dict[str, object]]:
        del document_id
        return [{"id": "doc_p1", "page_no": 1, "image_path": self.image_path}]

    def get_or_create_session(self, document_id: str, session_id: str | None) -> dict[str, object]:
        del session_id
        session = {"id": "qa_1", "document_id": document_id, "title": "新对话"}
        self.sessions.append(session)
        return session

    def list_messages(self, document_id: str, limit: int = 50, *, session_id: str | None = None) -> list[dict[str, object]]:
        del document_id, limit, session_id
        return []

    def add_message(self, **kwargs: object) -> dict[str, object]:
        message = {"id": f"msg_{len(self.messages) + 1}", **kwargs}
        self.messages.append(message)
        return message


class FakeNoEmbeddingImageRepository(FakeImageFirstRepository):
    def list_embeddings(self, document_id: str, provider: str, model: str, *, mode: str) -> list[dict[str, object]]:
        del document_id, provider, model, mode
        return []

    def list_evidence(self, document_id: str, *, page_no: int | None = None, mode: str = "multimodal") -> list[dict[str, object]]:
        del document_id, page_no, mode
        return []


class RejectThenImageGateway(PromptCaptureGateway):
    def vision_chat(self, prompt: str, image_path: str, *, force_refresh: bool = False) -> str:
        self.vision_prompts.append(prompt)
        self.vision_images.append(str(image_path))
        if prompt.startswith("Read the document or chart image"):
            return "insufficient evidence"
        if "上一轮回答可能过度依赖摘要" in prompt:
            assert force_refresh is True
            return "直接答案：92\n\n我直接读取页面原图中的蓝色条形得到该数值。[第 1 页，证据 doc_p1_image]"
        if "页面原图是主证据" in prompt:
            return "直接答案：证据不足\n\n候选摘要没有描述蓝色条形，所以无法判断。[第 1 页，证据 doc_p1_summary]"
        return "直接答案：92\n\n我直接读取页面原图中的蓝色条形得到该数值。[第 1 页，证据 doc_p1_image]"


def test_multimodal_answer_uses_page_image_and_retries_summary_based_refusal(tmp_path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (320, 240), "white").save(image_path)
    repository = FakeImageFirstRepository(str(image_path))
    gateway = RejectThenImageGateway(RuntimeConfig(api_key="fake-key", use_api_embeddings=False))

    result = answer_question(
        repository,
        document_id="doc",
        question="What is the value of the blue bar?",
        gateway=gateway,
        top_k=2,
        mode="multimodal",
    )

    assert result["answer"].startswith("直接答案：92")
    assert result["citation_audit"]["status"] == "passed"
    assert [item["id"] for item in result["evidence"]] == ["doc_p1_summary", "doc_p1_image"]
    assert gateway.vision_images == [str(image_path), str(image_path), str(image_path)]
    assert gateway.vision_prompts[0].startswith("Read the document or chart image")
    assert "页面原图是主证据" in gateway.vision_prompts[1]
    assert "不要把候选证据摘要当成唯一事实来源" in gateway.vision_prompts[1]
    assert "上一轮回答可能过度依赖摘要" in gateway.vision_prompts[2]
    assert repository.messages[-1]["answer"].startswith("直接答案：92")


def test_multimodal_answer_falls_back_to_page_image_when_embedding_hits_are_empty(tmp_path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (320, 240), "white").save(image_path)
    repository = FakeNoEmbeddingImageRepository(str(image_path))
    gateway = PromptCaptureGateway(RuntimeConfig(api_key="fake-key", use_api_embeddings=False))

    result = answer_question(
        repository,
        document_id="doc",
        question="What is the value of the blue bar?",
        gateway=gateway,
        top_k=2,
        mode="multimodal",
    )

    assert result["answer"].startswith("直接答案：92")
    assert result["citation_audit"]["status"] == "passed"
    assert result["evidence"][0]["id"] == "doc_p1_image_fallback"
    assert result["evidence"][0]["source"] == "page_image_fallback"
    assert gateway.vision_images == [str(image_path)]


def test_project_retrieval_covers_documents_with_single_query_embedding() -> None:
    repository = FakeProjectRepository()
    gateway = CountingEmbedGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve_across_documents(
        repository,
        ["demo", "course"],
        "对比纯文本 RAG 与多模态 RAG 的准确率结论",
        gateway,
        top_k=4,
        mode="multimodal",
    )

    assert {item.document_id for item in hits} == {"demo", "course"}
    assert gateway.embed_calls == 1


def test_delete_project_session_removes_only_that_session_messages(tmp_path) -> None:
    db_path = tmp_path / "doclens.sqlite3"
    init_db(db_path)
    repository = Repository(connect(db_path))
    try:
        first = repository.create_project_session(project_id="default", title="first")
        second = repository.create_project_session(project_id="default", title="second")
        repository.add_project_message(
            session_id=first["id"],
            project_id="default",
            question="first question",
            answer="first answer",
            evidence_ids=["e1"],
            document_ids=["doc1"],
            retrieval_mode="multimodal",
            provider="test",
            model="test",
            latency_ms=1,
        )
        repository.add_project_message(
            session_id=second["id"],
            project_id="default",
            question="second question",
            answer="second answer",
            evidence_ids=["e2"],
            document_ids=["doc2"],
            retrieval_mode="multimodal",
            provider="test",
            model="test",
            latency_ms=1,
        )

        assert repository.delete_project_session(project_id="default", session_id=first["id"]) is True
        assert repository.get_project_session(project_id="default", session_id=first["id"]) is None
        assert repository.list_project_messages("default", session_id=first["id"]) == []
        assert len(repository.list_project_messages("default", session_id=second["id"])) == 1
        assert repository.delete_project_session(project_id="default", session_id="missing") is False
    finally:
        repository.close()


def test_project_retrieval_guarantees_coverage_when_question_skews_to_one_document() -> None:
    # 模拟"验收标准对照"类问题：向量与关键词整体偏向课程文档，
    # demo 文档证据既不相似也无关键词命中，纯按分数排序会完全缺席。
    question = "实验结果是否满足题目3的最低验收标准？请逐条对照验收标准说明。"
    aligned_vector = local_hash_embedding(question)
    off_vector = local_hash_embedding("an unrelated paragraph about something else entirely")

    class SkewedProjectRepository:
        def list_embeddings(self, document_id: str, provider: str, model: str, *, mode: str) -> list[dict[str, object]]:
            del provider, model, mode
            if document_id == "course":
                return [
                    {
                        "vector": aligned_vector,
                        "evidence": EvidenceRecord(
                            id=f"course_p{page}_text",
                            document_id="course",
                            page_id=f"course_p{page}",
                            page_no=page,
                            type="text",
                            title=f"正文块 {page}",
                            content="题目3最低验收标准：支持上传多页 PDF，回答标注引用页码，逐条对照验收标准说明。",
                        ).to_dict(),
                    }
                    for page in range(1, 7)
                ]
            return [
                {
                    "vector": off_vector,
                    "evidence": EvidenceRecord(
                        id="demo_p2_result",
                        document_id="demo",
                        page_id="demo_p2",
                        page_no=2,
                        type="text",
                        title="结果块",
                        content="DocVQA accuracy values for three systems.",
                    ).to_dict(),
                }
            ]

    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    hits = retrieve_across_documents(
        SkewedProjectRepository(),
        ["demo", "course"],
        question,
        gateway,
        top_k=4,
        mode="multimodal",
    )

    by_doc = {doc_id: 0 for doc_id in ("demo", "course")}
    for item in hits:
        by_doc[item.document_id] += 1
    assert by_doc["demo"] >= 1, "缺席文档必须被来源覆盖保证拉回"
    assert by_doc["course"] >= 2
    forced = [item for item in hits if item.metadata.get("retrieval", {}).get("document_coverage")]
    assert forced and all(item.document_id == "demo" for item in forced)


def test_answer_project_question_returns_cross_document_citations() -> None:
    repository = FakeProjectRepository()
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    result = answer_project_question(
        repository,
        project_id="default",
        question="demo 文档的 ChartQA 结果满足题目3的对比要求吗？",
        gateway=gateway,
        top_k=4,
        mode="multimodal",
    )

    assert result["scope"] == "project"
    assert {item["document_id"] for item in result["evidence"]} == {"demo", "course"}
    assert result["citation_audit"]["status"] == "passed"
    hit_counts = {item["id"]: item["hit_count"] for item in result["documents"]}
    assert hit_counts == {"demo": 1, "course": 1}
    assert result["timings"]["retrieval_ms"] >= 0
    # 历史写入 project_qa_messages：记录项目、双文档与全部证据 ID
    assert result["message"] is not None
    saved = repository.project_messages[-1]
    assert saved["project_id"] == "default"
    assert set(saved["document_ids"]) == {"demo", "course"}
    assert saved["evidence_ids"] == [item["id"] for item in result["evidence"]]
    assert saved["model"] == "local-template"


def test_answer_project_question_uses_same_session_history_in_prompt() -> None:
    repository = FakeProjectRepository()
    session = repository.create_project_session(project_id="default", title="验收对话")
    repository.add_project_message(
        session_id=session["id"],
        project_id="default",
        question="上一轮问题：题目3要求什么？",
        answer="题目3要求文档理解和多模态检索问答，并展示引用证据。",
        evidence_ids=["course_p4_summary"],
        document_ids=["course"],
        retrieval_mode="multimodal",
        provider="test",
        model="test",
        latency_ms=1,
    )
    gateway = PromptCaptureGateway(RuntimeConfig(api_key="fake-key", use_api_embeddings=False))

    result = answer_project_question(
        repository,
        project_id="default",
        question="继续说明 demo 结果是否满足它。",
        gateway=gateway,
        top_k=4,
        mode="multimodal",
        session_id=str(session["id"]),
    )

    assert result["chat_session"]["id"] == session["id"]
    answer_prompt = gateway.chat_prompts[-1]
    assert "当前会话历史" in answer_prompt
    assert "上一轮问题：题目3要求什么" in answer_prompt
    assert "题目3要求文档理解和多模态检索问答" in answer_prompt


def test_answer_project_question_skips_persist_when_disabled() -> None:
    repository = FakeProjectRepository()
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    result = answer_project_question(
        repository,
        project_id="default",
        question="资料库讲了什么？",
        gateway=gateway,
        top_k=4,
        mode="multimodal",
        persist=False,
    )

    assert result["message"] is None
    assert repository.project_messages == []


def test_answer_project_question_without_ready_documents_degrades_gracefully() -> None:
    repository = FakeProjectRepository()
    repository._documents = [
        {"id": "draft", "filename": "draft.pdf", "status": "processing", "project_id": "default"},
    ]
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    result = answer_project_question(
        repository,
        project_id="default",
        question="资料库讲了什么？",
        gateway=gateway,
        top_k=4,
        mode="multimodal",
    )

    assert result["evidence"] == []
    assert "已就绪" in result["answer"]
    assert result["citation_audit"]["status"] == "missing"


def test_score_weight_question_recalls_expected_page_in_text_and_summary_modes() -> None:
    repository = FakeRetrievalRepository()
    repository._evidence = [
        EvidenceRecord(
            id="course_p6_text1",
            document_id="course",
            page_id="course_p6",
            page_no=6,
            type="text",
            title="题目5",
            content="系统方案设计和实验设想说明，包含模型选择、数据集和报告计划。",
        ),
        EvidenceRecord(
            id="course_p1_text1",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="text",
            title="评分标准正文",
            content="1.2 评分标准 评分项 权重 说明 开题报告 20% 系统实现 30% 实验评测 20% 最终汇报 30%。",
        ),
        EvidenceRecord(
            id="course_p1_summary",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="page_summary",
            title="页面摘要",
            content="本页包含课程作业评分标准，系统实现占 30%，实验评测占 20%，最终汇报占 30%。",
        ),
        EvidenceRecord(
            id="course_p1_table_rule1",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="table",
            title="评分标准",
            content="评分标准表列出各评分项权重。系统实现: 30%, 实验评测: 20%, 最终汇报: 30%。",
        ),
        EvidenceRecord(
            id="course_p10_table_rule1",
            document_id="course",
            page_id="course_p10",
            page_no=10,
            type="table",
            title="常用评测指标",
            content="常用评测指标表汇总不同任务类型的推荐指标。",
        ),
    ]
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))

    for mode in ("text", "summary"):
        hits = retrieve(repository, "course", "评分标准中系统实现占多少权重？", gateway, top_k=3, mode=mode)

        assert hits[0].page_no == 1
        assert any(item.page_no == 1 and item.type == "table" for item in hits)


def test_cross_page_retrieval_keeps_chart_and_formula_for_local_answer() -> None:
    repository = FakeRetrievalRepository()
    repository._evidence = [
        EvidenceRecord(
            id="demo_p1_text1",
            document_id="demo",
            page_id="demo_p1",
            page_no=1,
            type="text",
            title="Figure 1",
            content="Figure 1 shows an Accuracy trend on document QA tasks.",
        ),
        EvidenceRecord(
            id="demo_p1_chart_rule1",
            document_id="demo",
            page_id="demo_p1",
            page_no=1,
            type="chart",
            title="规则识别图表",
            content="Figure 1. Accuracy trend from Pure-text RAG to Multimodal RAG rises to 84.",
        ),
        EvidenceRecord(
            id="demo_p1_figure_rule1",
            document_id="demo",
            page_id="demo_p1",
            page_no=1,
            type="figure",
            title="规则识别图形",
            content="Figure caption and visual trend evidence for Accuracy.",
        ),
        EvidenceRecord(
            id="demo_p2_text1",
            document_id="demo",
            page_id="demo_p2",
            page_no=2,
            type="text",
            title="Formula 1",
            content="Formula 1 defines the final retrieval score with cosine, keyword and metadata.",
        ),
        EvidenceRecord(
            id="demo_p2_summary",
            document_id="demo",
            page_id="demo_p2",
            page_no=2,
            type="page_summary",
            title="页面摘要",
            content="This page summarizes Table 1 and Formula 1. Score = 0.70 * cosine(q,e) + keyword + metadata.",
        ),
        EvidenceRecord(
            id="demo_p2_formula_rule1",
            document_id="demo",
            page_id="demo_p2",
            page_no=2,
            type="formula",
            title="规则识别公式",
            content="Score = 0.70 * cosine(q, e) + 0.20 * keyword + 0.10 * metadata.",
        ),
    ]
    gateway = ModelGateway(RuntimeConfig(api_key="", use_api_embeddings=False))
    question = "对比第 1 页和第 2 页的结构化证据，分别支持什么结论，哪一页更需要多模态 evidence？"

    hits = retrieve(repository, "demo", question, gateway, top_k=6, mode="multimodal")
    answer = _try_direct_local_answer(question, hits)

    assert {1, 2} <= {item.page_no for item in hits}
    assert {"chart", "figure"} & {item.type for item in hits}
    assert any(item.page_no == 2 and item.type == "formula" for item in hits)
    assert "Accuracy" in answer or "Score" in answer
    assert audit_answer_citations(answer, hits)["status"] == "passed"


def test_local_answer_is_extractive_without_question_specific_templates() -> None:
    evidence = [
        EvidenceRecord(
            id="course_p1_table_rule1",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="table",
            title="评分标准",
            content="评分标准表列出各评分项权重。系统实现: 30%, 代码质量、功能完整性、创新性。",
        ),
        EvidenceRecord(
            id="course_p4_text1",
            document_id="course",
            page_id="course_p4",
            page_no=4,
            type="text",
            title="题目3",
            content=(
                "题目3：文档理解+多模态检索问答系统 针对PDF、扫描文档、PPT截图等。"
                "最低验收标准 支持上传多页PDF或图像，自动分块；"
                "支持自然语言问题查询，在回答中标出引用的页面/图号；"
                "对比纯文本RAG与多模态RAG的效果差异。"
            ),
        ),
        EvidenceRecord(
            id="course_p10_table_rule1",
            document_id="course",
            page_id="course_p10",
            page_no=10,
            type="table",
            title="常用评测指标",
            content="常用评测指标表汇总不同任务类型的推荐指标。视频问答: 准确率、时间戳精度。",
        ),
    ]

    answer = _try_direct_local_answer("题目3的最低验收标准有哪些？", evidence)

    assert "最低验收标准" in answer
    assert "引用" in answer
    assert audit_answer_citations(answer, evidence)["status"] == "passed"


def test_local_answer_does_not_invent_hidden_gold_answers() -> None:
    evidence = [
        EvidenceRecord(
            id="course_p1_text1",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="text",
            title="正文块",
            content="评分标准表列出各评分项权重，但该片段没有给出系统实现的具体比例。",
        )
    ]

    answer = _try_direct_local_answer("评分标准中系统实现占多少权重？", evidence)

    assert "30%" not in answer
    assert audit_answer_citations(answer, evidence)["status"] == "passed"


def test_answer_trace_contract_surfaces_direct_answer_and_supported_evidence() -> None:
    evidence = [
        EvidenceRecord(
            id="course_p1_table_rule1",
            document_id="course",
            page_id="course_p1",
            page_no=1,
            type="table",
            title="评分标准",
            content="评分标准表列出各评分项权重。系统实现: 30%, 代码质量、功能完整性、创新性。",
            score=0.82,
            metadata={"retrieval": {"matched_terms": ["系统实现", "30%"]}},
        ),
        EvidenceRecord(
            id="course_p4_text1",
            document_id="course",
            page_id="course_p4",
            page_no=4,
            type="text",
            title="题目3",
            content="题目3支持 PDF、扫描文档、PPT截图。",
            score=0.51,
        ),
    ]
    answer = "本地推断答案：\n评分标准中系统实现占 30%。引用：[第 1 页，证据 course_p1_table_rule1]"
    audit = audit_answer_citations(answer, evidence)
    retrieval_summary = {
        "question_type": "table_question",
        "hit_count": 2,
        "pages": [1, 4],
        "types": {"table": 1, "text": 1},
        "avg_score_parts": {"vector_score": 0.42, "keyword_boost": 0.2},
    }

    trace = build_answer_trace(
        question="评分标准中系统实现占多少权重？",
        answer=answer,
        evidence=evidence,
        retrieval_summary=retrieval_summary,
        citation_audit=audit,
        mode="multimodal",
        latency_ms=15,
    )

    assert trace["direct_answer"] == "评分标准中系统实现占 30%。引用：[第 1 页，证据 course_p1_table_rule1]"
    assert trace["citation_status"] == "passed"
    assert trace["question_type"] == "table_question"
    assert trace["pages"] == [1, 4]
    assert trace["trace_evidence"][0]["id"] == "course_p1_table_rule1"
    assert trace["trace_evidence"][0]["matched_terms"] == ["系统实现", "30%"]
    assert trace["fact_checks"][0]["claim"] == "评分标准中系统实现占 30%"
    assert trace["fact_checks"][0]["status"] == "verified"
    assert trace["fact_checks"][0]["evidence_id"] == "course_p1_table_rule1"
    assert "30%" in trace["fact_checks"][0]["matched_terms"]
    sufficiency = trace["evidence_sufficiency"]
    assert sufficiency["status"] == "sufficient"
    assert sufficiency["grade"] == "A"
    assert sufficiency["score"] >= 78
    assert "table" in sufficiency["aligned_types"]
    assert sufficiency["metrics"]["structured_count"] == 1
    assert sufficiency["metrics"]["verified_fact_count"] == 1
    assert sufficiency["actions"]


class FakeMessageRepository:
    def get_evidence_by_ids(self, evidence_ids: list[str]) -> list[dict[str, object]]:
        evidence = {
            "course_p1_table_rule1": EvidenceRecord(
                id="course_p1_table_rule1",
                document_id="course",
                page_id="course_p1",
                page_no=1,
                type="table",
                title="评分标准",
                content="评分标准表列出各评分项权重。系统实现: 30%, 代码质量、功能完整性、创新性。",
                score=0.82,
                metadata={"retrieval": {"matched_terms": ["系统实现", "30%"]}},
            ).to_dict(),
            "course_p4_text1": EvidenceRecord(
                id="course_p4_text1",
                document_id="course",
                page_id="course_p4",
                page_no=4,
                type="text",
                title="题目3",
                content="题目3支持 PDF、扫描文档、PPT截图。",
                score=0.51,
            ).to_dict(),
        }
        return [evidence[item_id] for item_id in evidence_ids if item_id in evidence]

    def get_page(self, page_id: str) -> dict[str, object] | None:
        page_no = 1 if page_id == "course_p1" else 4
        return {"id": page_id, "page_no": page_no, "image_path": f"storage/pages/{page_id}.png"}


def test_message_payload_rebuilds_traceable_history_answer() -> None:
    message = {
        "id": "msg_1",
        "question": "评分标准中系统实现占多少权重？",
        "answer": "本地推断答案：\n评分标准中系统实现占 30%。引用：[第 1 页，证据 course_p1_table_rule1]",
        "evidence_ids": ["course_p1_table_rule1", "course_p4_text1"],
        "retrieval_mode": "multimodal",
        "latency_ms": 15,
    }

    payload = _message_payload(FakeMessageRepository(), message)  # type: ignore[arg-type]

    assert payload["citation_audit"]["status"] == "passed"
    assert payload["retrieval_summary"]["question_type"] == "table_question"
    assert payload["answer_trace"]["direct_answer"].startswith("评分标准中系统实现占 30%")
    assert payload["answer_trace"]["trace_evidence"][0]["id"] == "course_p1_table_rule1"
    assert payload["answer_trace"]["fact_checks"][0]["status"] == "verified"
    assert payload["answer_trace"]["fact_checks"][0]["evidence_id"] == "course_p1_table_rule1"
    assert payload["answer_trace"]["evidence_sufficiency"]["status"] == "sufficient"
    assert payload["answer_trace"]["evidence_sufficiency"]["metrics"]["supported_count"] == 1
    assert len(payload["evidence"]) == 2


def test_citation_audit_passes_supported_page_and_evidence_id() -> None:
    evidence = [
        EvidenceRecord(
            id="doc_p2_table_rule1",
            document_id="doc",
            page_id="doc_p2",
            page_no=2,
            type="table",
            title="规则识别表格",
            content="Multimodal RAG 84 79 High",
        )
    ]
    answer = "Multimodal RAG 最高。引用：[第 2 页，证据 doc_p2_table_rule1]"

    audit = audit_answer_citations(answer, evidence)

    assert audit["status"] == "passed"
    assert audit["supported_evidence_ids"] == ["doc_p2_table_rule1"]
    assert audit["supported_pages"] == [2]


def test_citation_audit_warns_on_unsupported_reference() -> None:
    evidence = [
        EvidenceRecord(
            id="doc_p1_text1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块",
            content="Some text",
        )
    ]
    answer = "答案来自另一个证据。引用：[第 9 页，证据 missing_ev]"

    audit = audit_answer_citations(answer, evidence)

    assert audit["status"] == "warning"
    assert audit["unsupported_evidence_ids"] == ["missing_ev"]
    assert audit["unsupported_pages"] == [9]


def test_citation_audit_ignores_section_heading_without_id() -> None:
    evidence = [
        EvidenceRecord(
            id="doc_p1_text1",
            document_id="doc",
            page_id="doc_p1",
            page_no=1,
            type="text",
            title="正文块",
            content="Some text",
        )
    ]
    answer = "最相关证据：\n1. Some text [第 1 页，证据 doc_p1_text1]"

    audit = audit_answer_citations(answer, evidence)

    assert audit["status"] == "passed"
    assert audit["cited_evidence_ids"] == ["doc_p1_text1"]
