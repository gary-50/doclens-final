from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import PAGES_DIR, max_render_pixels
from app.services.schemas import PageRecord


def load_image_page(image_path: Path, document_id: str) -> list[PageRecord]:
    pages_dir = PAGES_DIR / document_id
    pages_dir.mkdir(parents=True, exist_ok=True)
    target = pages_dir / "page_1.png"
    pixel_limit = max_render_pixels()
    Image.MAX_IMAGE_PIXELS = pixel_limit
    try:
        with Image.open(image_path) as image:
            converted = ImageOps.exif_transpose(image).convert("RGB")
            converted.thumbnail(_max_size(converted.size, pixel_limit), Image.Resampling.LANCZOS)
            converted.save(target)
            width, height = converted.size
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"图片无法解析或尺寸过大：{exc}") from exc
    return [
        PageRecord(
            id=f"{document_id}_p1",
            document_id=document_id,
            page_no=1,
            image_path=str(target),
            width=width,
            height=height,
            raw_text="",
            is_scanned=True,
        )
    ]


def _max_size(size: tuple[int, int], pixel_limit: int) -> tuple[int, int]:
    width, height = size
    pixels = max(width, 1) * max(height, 1)
    if pixels <= pixel_limit:
        return width, height
    scale = (pixel_limit / pixels) ** 0.5
    return max(1, int(width * scale)), max(1, int(height * scale))
