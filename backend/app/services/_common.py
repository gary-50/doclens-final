from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable


STRUCTURED_TYPES = frozenset({"chart", "table", "formula", "figure"})
PAGE_VISUAL_TYPES = frozenset({"page_summary", "page_image"})
VISUAL_TYPES = STRUCTURED_TYPES | PAGE_VISUAL_TYPES
VISUAL_SOURCES = frozenset({"vision_api", "vision_fallback"})
TYPE_LABELS = {
    "text": "正文",
    "ocr_text": "OCR",
    "page_summary": "页面摘要",
    "chart": "图表",
    "table": "表格",
    "formula": "公式",
    "figure": "图片",
    "page_image": "页面图",
    "cross_page": "跨页",
    "unknown": "未知",
}
MODE_LABELS = {
    "text": "纯文本",
    "summary": "页面摘要",
    "multimodal": "多模态",
}
MODE_FULL_LABELS = {
    "text": "纯文本 RAG",
    "summary": "页面摘要 RAG",
    "multimodal": "多模态 Evidence RAG",
}
QUESTION_TYPE_LABELS = {
    "chart_question": "图表问题",
    "table_question": "表格问题",
    "formula_question": "公式问题",
    "cross_page_question": "跨页结构化问题",
    "locator_question": "定位问题",
    "text_question": "正文问题",
}


def evidence_type(item: dict[str, Any]) -> str:
    return str(item.get("type") or "unknown")


def evidence_source(item: dict[str, Any]) -> str:
    return str(item.get("source") or "unknown")


def is_structured_evidence(item: dict[str, Any]) -> bool:
    return evidence_type(item) in STRUCTURED_TYPES


def is_visual_evidence(item: dict[str, Any]) -> bool:
    return evidence_source(item) in VISUAL_SOURCES or evidence_type(item) in VISUAL_TYPES


def type_counts(evidence: list[dict[str, Any]]) -> Counter[str]:
    return Counter(evidence_type(item) for item in evidence)


def source_counts(evidence: list[dict[str, Any]]) -> Counter[str]:
    return Counter(evidence_source(item) for item in evidence)


def dedupe(items: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[Any] = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def normalize_bbox(value: Any) -> list[float] | None:
    """Validate a normalized [x0, y0, x1, y1] bbox; return None when invalid."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        coords = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if any(coord < 0.0 or coord > 1.0 for coord in coords):
        return None
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        return None
    return coords


def download_filename(filename: str, suffix: str) -> str:
    stem = Path(filename).stem if filename else ""
    safe = "".join(
        char if char.isascii() and (char.isalnum() or char in {"-", "_"}) else "_"
        for char in stem
    ).strip("_")
    return f"{safe or 'doclens'}_{suffix}"


def weak(severity: str, title: str, detail: str, action: str) -> dict[str, str]:
    return {"severity": severity, "title": title, "detail": detail, "action": action}


def first(items: list[Any], fallback: str) -> str:
    return str(items[0]) if items else fallback
