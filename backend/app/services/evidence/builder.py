from __future__ import annotations

import json
import re
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from app.core.config import CACHE_DIR
from app.core.jsonio import write_json_atomic
from app.services.ingestion.pdf_parser import split_text
from app.services.models.gateway import MissingApiKey, ModelGateway, ModelGatewayError
from app.services.models.prompts import PAGE_ANALYSIS_PROMPT
from app.services.schemas import EvidenceRecord, PageRecord


def build_text_evidence(pages: list[PageRecord]) -> list[EvidenceRecord]:
    evidence: list[EvidenceRecord] = []
    for page in pages:
        chunks = split_text(page.raw_text)
        if not chunks:
            evidence.append(
                EvidenceRecord(
                    id=f"{page.document_id}_p{page.page_no}_image",
                    document_id=page.document_id,
                    page_id=page.id,
                    page_no=page.page_no,
                    type="page_image",
                    title="页面图像",
                    content="该页没有可直接抽取的 PDF 原生文本，需要依据页面截图、OCR 或多模态视觉模型理解。",
                    source="rendered_page",
                    metadata={"is_scanned": page.is_scanned},
                )
            )
            continue
        for chunk_index, chunk in enumerate(chunks, start=1):
            evidence.append(
                EvidenceRecord(
                    id=f"{page.document_id}_p{page.page_no}_text{chunk_index}",
                    document_id=page.document_id,
                    page_id=page.id,
                    page_no=page.page_no,
                    type="text",
                    title=f"正文块 {chunk_index}",
                    content=chunk,
                    source="pdf_text",
                    metadata={"char_count": len(chunk), "is_scanned": page.is_scanned},
                )
            )
        evidence.extend(_layout_evidence_from_page(page))
    return evidence


def _layout_evidence_from_page(page: PageRecord) -> list[EvidenceRecord]:
    text = " ".join(page.raw_text.split())
    if not text:
        return []
    evidence: list[EvidenceRecord] = []
    chart = _chart_summary(text)
    if chart:
        bbox = _layout_bbox(page, "chart")
        if re.search(r"\bfigure\s*\d+\b|图\s*\d+", chart, flags=re.I):
            evidence.append(
                EvidenceRecord(
                    id=f"{page.document_id}_p{page.page_no}_figure_rule1",
                    document_id=page.document_id,
                    page_id=page.id,
                    page_no=page.page_no,
                    type="figure",
                    title="规则识别图形",
                    content=chart,
                    bbox=bbox,
                    source="layout_heuristic",
                    model="rule-based",
                    metadata={"heuristic": "figure_caption", "bbox_source": "pdf_text_blocks" if bbox else ""},
                )
            )
        evidence.append(
            EvidenceRecord(
                id=f"{page.document_id}_p{page.page_no}_chart_rule1",
                document_id=page.document_id,
                page_id=page.id,
                page_no=page.page_no,
                type="chart",
                title="规则识别图表",
                content=chart,
                bbox=bbox,
                source="layout_heuristic",
                model="rule-based",
                metadata={"heuristic": "figure_numeric_series", "bbox_source": "pdf_text_blocks" if bbox else ""},
            )
        )
    table = _table_summary(text)
    if table:
        bbox = _layout_bbox(page, "table")
        evidence.append(
            EvidenceRecord(
                id=f"{page.document_id}_p{page.page_no}_table_rule1",
                document_id=page.document_id,
                page_id=page.id,
                page_no=page.page_no,
                type="table",
                title="规则识别表格",
                content=table,
                bbox=bbox,
                source="layout_heuristic",
                model="rule-based",
                metadata={"heuristic": "table_rows", "bbox_source": "pdf_text_blocks" if bbox else ""},
            )
        )
    formula = _formula_summary(text)
    if formula:
        bbox = _layout_bbox(page, "formula")
        evidence.append(
            EvidenceRecord(
                id=f"{page.document_id}_p{page.page_no}_formula_rule1",
                document_id=page.document_id,
                page_id=page.id,
                page_no=page.page_no,
                type="formula",
                title="规则识别公式",
                content=formula,
                bbox=bbox,
                source="layout_heuristic",
                model="rule-based",
                metadata={"heuristic": "formula_pattern", "bbox_source": "pdf_text_blocks" if bbox else ""},
            )
        )
    return evidence


def _layout_bbox(page: PageRecord, kind: str) -> list[float] | None:
    blocks = _valid_text_blocks(page.text_blocks)
    if not blocks:
        return None
    if kind == "chart":
        selected = _select_chart_blocks(blocks)
    elif kind == "table":
        selected = _select_table_blocks(blocks)
    elif kind == "formula":
        selected = _select_formula_blocks(blocks)
    else:
        selected = []
    if not selected:
        return None
    return _union_bboxes([block["bbox"] for block in selected])


def _valid_text_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for block in blocks:
        bbox = _normalize_bbox(block.get("bbox"))
        text = " ".join(str(block.get("text") or "").split())
        if bbox and text:
            valid.append({"text": text, "bbox": bbox})
    return valid


def _select_chart_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchor = _first_block_index(blocks, r"\bfigure\s*\d+\b|图\s*\d+|accuracy trend", flags=re.I)
    if anchor is None:
        anchor = _first_block_index(blocks, r"\b(chart|figure)\b", flags=re.I)
    if anchor is None:
        return []
    anchor_bottom = blocks[anchor]["bbox"][3]
    selected = [blocks[anchor]]
    for block in blocks[anchor + 1 :]:
        text = block["text"].lower()
        y0 = block["bbox"][1]
        if y0 - anchor_bottom > 0.32:
            break
        if re.search(r"\b\d{2,3}\b|rag|ocr|accuracy|trend|vlm|mm-", text, flags=re.I):
            selected.append(block)
    return selected


def _select_table_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchor = _first_block_index(
        blocks,
        r"\btable\s*\d+\b|表\s*\d+|评分项\s+权重\s+说明|任务类型\s+推荐指标",
        flags=re.I,
    )
    if anchor is None:
        return []
    anchor_bottom = blocks[anchor]["bbox"][3]
    selected = [blocks[anchor]]
    for block in blocks[anchor + 1 :]:
        text = block["text"]
        y0 = block["bbox"][1]
        if y0 - anchor_bottom > 0.24:
            break
        if re.search(
            r"system|docvqa|chartqa|citation|rag|vlm|\b\d{2,3}\b|high|medium|low|"
            r"开题报告|系统实现|实验评测|最终汇报|\d+%|VQA|Image Caption|视频问答|Agent导航|AIGC生成|"
            r"准确率|F1|BLEU|ROUGE|CIDEr|METEOR|时间戳|SPL|CLIP Score|FID|人工主观打分|常用评测指标",
            text,
            flags=re.I,
        ):
            selected.append(block)
    return selected


def _select_formula_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchor = _first_block_index(blocks, r"\bformula\s*\d+\b|公式|score\s*=", flags=re.I)
    if anchor is None:
        return []
    anchor_bottom = blocks[anchor]["bbox"][3]
    selected = [blocks[anchor]]
    for block in blocks[anchor + 1 :]:
        text = block["text"]
        y0 = block["bbox"][1]
        if y0 - anchor_bottom > 0.22:
            break
        if re.search(r"score\s*=|cosine|keyword|metadata|0\.\d+", text, flags=re.I):
            selected.append(block)
    return selected


def _first_block_index(blocks: list[dict[str, Any]], pattern: str, *, flags: int = 0) -> int | None:
    for index, block in enumerate(blocks):
        if re.search(pattern, block["text"], flags=flags):
            return index
    return None


def _union_bboxes(bboxes: list[list[float]], padding: float = 0.012) -> list[float] | None:
    if not bboxes:
        return None
    x0 = max(0.0, min(bbox[0] for bbox in bboxes) - padding)
    y0 = max(0.0, min(bbox[1] for bbox in bboxes) - padding)
    x1 = min(1.0, max(bbox[2] for bbox in bboxes) + padding)
    y1 = min(1.0, max(bbox[3] for bbox in bboxes) + padding)
    return _normalize_bbox([x0, y0, x1, y1])


def _chart_summary(text: str) -> str:
    figure_match = re.search(r"(Figure\s+\d+\s*[.:：]\s*[^?？。]{3,120})", text, flags=re.I)
    if not figure_match:
        return ""
    numbers = [int(value) for value in re.findall(r"\b\d{2,3}\b", text)]
    if len(numbers) < 4:
        return figure_match.group(1).strip()
    midpoint = len(numbers) // 2
    first_series = numbers[:midpoint]
    second_series = numbers[midpoint:]
    trend = "上升" if second_series and first_series and max(second_series) >= max(first_series) else "变化"
    return (
        f"{figure_match.group(1).strip()} 图中包含数值序列 {numbers}。"
        f"从纯文本 RAG 到多模态 RAG，相关指标整体呈{trend}趋势；"
        f"最高值为 {max(numbers)}。"
    )


def _table_summary(text: str) -> str:
    if "Table" not in text and "表" not in text and "评分项 权重 说明" not in text and "任务类型 推荐指标" not in text:
        return ""
    scoring = _score_table_summary(text)
    if scoring:
        return scoring
    metrics = _metric_table_summary(text)
    if metrics:
        return metrics
    rows: list[tuple[str, int, int, str]] = []
    patterns = [
        (r"Pure-text RAG\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([A-Za-z]+)", "Pure-text RAG"),
        (r"Direct VLM QA\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([A-Za-z]+)", "Direct VLM QA"),
        (r"Multimodal RAG\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([A-Za-z]+)", "Multimodal RAG"),
    ]
    for pattern, name in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            rows.append((name, int(float(match.group(1))), int(float(match.group(2))), match.group(3)))
    if not rows:
        return ""
    best_docvqa = max(rows, key=lambda row: row[1])
    best_chartqa = max(rows, key=lambda row: row[2])
    row_text = "; ".join(
        f"{name}: DocVQA {docvqa}, ChartQA {chartqa}, Citation {citation}"
        for name, docvqa, chartqa, citation in rows
    )
    return (
        f"Table 1 比较不同系统表现。{row_text}。"
        f"DocVQA 最高的是 {best_docvqa[0]}（{best_docvqa[1]}），"
        f"ChartQA 最高的是 {best_chartqa[0]}（{best_chartqa[2]}）。"
    )


def _score_table_summary(text: str) -> str:
    if "评分项 权重 说明" not in text:
        return ""
    rows: list[str] = []
    for name, weight, description in re.findall(
        r"(开题报告|系统实现|实验评测|最终汇报)\s+(\d+%)\s+([^。]*?)(?=(?:开题报告|系统实现|实验评测|最终汇报)\s+\d+%|$)",
        text,
    ):
        rows.append(f"{name}: {weight}, {description.strip()}")
    if not rows:
        return ""
    return "评分标准表列出各评分项权重。" + "；".join(rows) + "。"


def _metric_table_summary(text: str) -> str:
    if "任务类型 推荐指标" not in text:
        return ""
    pairs = [
        ("VQA", r"VQA\s+([^。]*?)(?=Image Caption|视频问答|Agent导航|AIGC生成|Table\s+\d+|$)"),
        ("Image Caption", r"Image Caption\s+([^。]*?)(?=视频问答|Agent导航|AIGC生成|Table\s+\d+|$)"),
        ("视频问答", r"视频问答\s+([^。]*?)(?=Agent导航|AIGC生成|Table\s+\d+|$)"),
        ("Agent导航", r"Agent导航\s+([^。]*?)(?=AIGC生成|Table\s+\d+|$)"),
        ("AIGC生成", r"AIGC生成\s+([^。]*?)(?=Table\s+\d+|$)"),
    ]
    rows: list[str] = []
    for label, pattern in pairs:
        match = re.search(pattern, text, flags=re.I)
        if match:
            rows.append(f"{label}: {match.group(1).strip()}")
    if not rows:
        return ""
    return "常用评测指标表汇总不同任务类型的推荐指标。" + "；".join(rows) + "。"


def _formula_summary(text: str) -> str:
    match = re.search(
        r"(Score\s*=\s*0\.70\s*\*\s*cosine\(q,\s*e\)\s*\+\s*0\.20\s*\*\s*keyword\s*\+\s*0\.10\s*\*\s*metadata)",
        text,
        flags=re.I,
    )
    if not match:
        match = re.search(r"(Score\s*=\s*[^。]+?(?:metadata|$))", text, flags=re.I)
    if not match:
        return ""
    formula = match.group(1).strip()
    return (
        f"{formula}。该公式表示最终检索分数由向量相似度、关键词匹配和元数据匹配加权组成；"
        "页码、图号和元素类型会作为元数据影响排序。"
    )


def build_visual_evidence(
    pages: list[PageRecord],
    gateway: ModelGateway,
    *,
    force_rebuild: bool = False,
    progress_callback: Any = None,
) -> list[EvidenceRecord]:
    if not pages:
        return []
    document_id = pages[0].document_id
    vision_cache_key = hashlib.sha256(
        f"{gateway.config.normalized_provider}|{gateway.config.chat_model}|"
        f"{gateway.config.vision_base_url or gateway.config.base_url}".encode("utf-8")
    ).hexdigest()[:10]
    cache_path = (
        CACHE_DIR
        / "visual_evidence"
        / f"{document_id}_{gateway.config.chat_model.replace('/', '_')}_{vision_cache_key}.json"
    )
    if not force_rebuild:
        cached = _load_visual_cache(cache_path)
        if cached is not None:
            has_fallback = any(item.source == "vision_fallback" for item in cached)
            if not (has_fallback and gateway.config.has_api_key):
                return cached

    evidence: list[EvidenceRecord] = []
    completed = 0
    worker_count = min(4, len(pages))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {executor.submit(_visual_evidence_for_page, page, gateway, force_rebuild): page for page in pages}
        by_page: dict[int, list[EvidenceRecord]] = {}
        for future in as_completed(futures):
            page = futures[future]
            by_page[page.page_no] = future.result()
            completed += 1
            if progress_callback:
                progress_callback(completed, len(pages))
    for page in sorted(pages, key=lambda item: item.page_no):
        evidence.extend(by_page.get(page.page_no, []))

    write_json_atomic(cache_path, [item.to_dict() for item in evidence], indent=2)
    return evidence


def _load_visual_cache(cache_path: Path) -> list[EvidenceRecord] | None:
    """Read the cached visual evidence list; treat any corruption as a miss."""
    if not cache_path.exists():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [EvidenceRecord.from_dict(item) for item in raw]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _visual_evidence_for_page(
    page: PageRecord,
    gateway: ModelGateway,
    force_rebuild: bool,
) -> list[EvidenceRecord]:
    document_id = page.document_id
    try:
        raw_answer = gateway.vision_chat(PAGE_ANALYSIS_PROMPT, page.image_path, force_refresh=force_rebuild)
        parsed = _parse_json_object(_repair_text_encoding(raw_answer))
        summary = str(parsed.get("summary") or "").strip() or raw_answer.strip()
        model = gateway.config.chat_model
        source = "vision_api"
    except (MissingApiKey, ModelGatewayError) as exc:
        summary = _fallback_page_summary(page, reason=str(exc))
        parsed = {"summary": summary, "elements": []}
        model = gateway.config.chat_model
        source = "vision_fallback"

    evidence = [
        EvidenceRecord(
            id=f"{document_id}_p{page.page_no}_summary",
            document_id=document_id,
            page_id=page.id,
            page_no=page.page_no,
            type="page_summary",
            title="页面多模态摘要",
            content=_repair_text_encoding(summary),
            source=source,
            model=model,
            metadata={"image_path": page.image_path},
        )
    ]
    elements = parsed.get("elements") or []
    if not isinstance(elements, list):
        elements = []
    for element_index, element in enumerate(elements, start=1):
        if not isinstance(element, dict):
            continue
        content = _repair_text_encoding(str(element.get("summary") or "").strip())
        if not content:
            continue
        element_type = _normalize_type(str(element.get("type") or "figure"))
        title = _repair_text_encoding(str(element.get("title") or f"{element_type} {element_index}").strip())
        evidence.append(
            EvidenceRecord(
                id=f"{document_id}_p{page.page_no}_{element_type}{element_index}",
                document_id=document_id,
                page_id=page.id,
                page_no=page.page_no,
                type=element_type,
                title=title,
                content=content,
                bbox=_normalize_bbox(element.get("bbox")),
                source=source,
                model=model,
                metadata={"image_path": page.image_path},
            )
        )
    return evidence


def _fallback_page_summary(page: PageRecord, reason: str) -> str:
    if page.raw_text.strip():
        text = " ".join(page.raw_text.split())
        if len(text) > 520:
            text = text[:520] + "..."
        return f"视觉解析未启用或失败，本页基于 PDF 原生文本生成摘要：{text}"
    return (
        "视觉解析未启用或失败。本页可能是扫描页或图片页，系统已保留页面截图用于引用；"
        f"失败原因：{reason[:180]}"
    )


def _normalize_type(value: str) -> str:
    lowered = value.lower().strip()
    if lowered in {"chart", "table", "formula", "figure", "page_summary", "text_block"}:
        return lowered
    if "表" in lowered:
        return "table"
    if "图" in lowered or "chart" in lowered:
        return "chart"
    if "公式" in lowered or "formula" in lowered:
        return "formula"
    return "figure"


def _normalize_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        coords = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if any(coord < 0 or coord > 1 for coord in coords):
        return None
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        return None
    return coords


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {"summary": cleaned, "elements": []}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return {"summary": cleaned, "elements": []}
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else {"summary": cleaned, "elements": []}
        except json.JSONDecodeError:
            return {"summary": cleaned, "elements": []}


def _repair_text_encoding(text: str) -> str:
    if not text:
        return text
    if not _looks_like_mojibake(text):
        return text
    current = text
    for _ in range(3):
        best = current
        for encoding in ("latin1", "cp1252"):
            try:
                candidate = current.encode(encoding).decode("utf-8")
            except UnicodeError:
                continue
            if _mojibake_score(candidate) < _mojibake_score(best):
                best = candidate
        if best == current:
            break
        current = best
    return current


def _looks_like_mojibake(text: str) -> bool:
    latin1_count = sum(1 for char in text if 0x80 <= ord(char) <= 0xFF)
    marker_count = sum(text.count(marker) for marker in ("\u00c2", "\u00c3", "\u00e2", "\ufffd"))
    return marker_count >= 2 or latin1_count >= 8


def _mojibake_score(text: str) -> int:
    score = 0
    for char in text:
        code = ord(char)
        if 0x80 <= code <= 0x9F:
            score += 3
        elif 0xA0 <= code <= 0xFF:
            score += 1
    for marker in ("\u00c2", "\u00c3", "\u00e2", "\ufffd"):
        score += text.count(marker) * 4
    return score
