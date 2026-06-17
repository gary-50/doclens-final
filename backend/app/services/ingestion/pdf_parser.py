from __future__ import annotations

import math
import re
from pathlib import Path

import fitz

from app.core.config import PAGES_DIR, max_render_pixels
from app.services.schemas import PageRecord


def render_pdf(pdf_path: Path, document_id: str, max_pages: int, zoom: float) -> list[PageRecord]:
    pages_dir = PAGES_DIR / document_id
    pages_dir.mkdir(parents=True, exist_ok=True)
    pages: list[PageRecord] = []
    with fitz.open(pdf_path) as document:
        if document.needs_pass and not document.authenticate(""):
            raise ValueError("PDF 已加密，当前无法解析。请上传未加密 PDF。")
        page_count = min(len(document), max_pages)
        pixel_limit = max_render_pixels()
        for page_index in range(page_count):
            pdf_page = document[page_index]
            page_zoom = _safe_zoom(pdf_page, zoom, pixel_limit)
            matrix = fitz.Matrix(page_zoom, page_zoom)
            pix = pdf_page.get_pixmap(matrix=matrix, alpha=False)
            image_path = pages_dir / f"page_{page_index + 1}.png"
            pix.save(str(image_path))
            raw_text = normalize_text(pdf_page.get_text("text"))
            text_blocks = extract_text_blocks(pdf_page)
            pages.append(
                PageRecord(
                    id=f"{document_id}_p{page_index + 1}",
                    document_id=document_id,
                    page_no=page_index + 1,
                    image_path=str(image_path),
                    width=pix.width,
                    height=pix.height,
                    raw_text=raw_text,
                    is_scanned=len(raw_text) < 30,
                    text_blocks=text_blocks,
                )
            )
    return pages


def _safe_zoom(pdf_page: fitz.Page, requested_zoom: float, pixel_limit: int) -> float:
    rect = pdf_page.rect
    estimated_pixels = max(float(rect.width), 1.0) * max(float(rect.height), 1.0) * requested_zoom * requested_zoom
    if estimated_pixels <= pixel_limit:
        return requested_zoom
    scale = math.sqrt(pixel_limit / estimated_pixels)
    return max(0.5, round(requested_zoom * scale, 3))


def extract_text_blocks(pdf_page: fitz.Page) -> list[dict[str, object]]:
    width = float(pdf_page.rect.width) or 1.0
    height = float(pdf_page.rect.height) or 1.0
    blocks: list[dict[str, object]] = []
    for block in pdf_page.get_text("blocks"):
        if len(block) < 5:
            continue
        text = normalize_text(str(block[4]))
        if not text:
            continue
        x0, y0, x1, y1 = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        if x1 <= x0 or y1 <= y0:
            continue
        blocks.append(
            {
                "text": " ".join(text.split()),
                "bbox": [
                    _clamp01(x0 / width),
                    _clamp01(y0 / height),
                    _clamp01(x1 / width),
                    _clamp01(y1 / height),
                ],
            }
        )
    return blocks


def normalize_text(text: str) -> str:
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, round(value, 6)))


def split_text(text: str, max_chars: int = 720) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        while len(paragraph) > max_chars:
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        current = paragraph
    if current:
        chunks.append(current)
    return chunks
