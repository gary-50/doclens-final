from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from app.core.config import ORIGINALS_DIR, ensure_directories


SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".ppt", ".pptx"}


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def document_id_from_hash(doc_hash: str) -> str:
    return doc_hash[:16]


def file_type_from_name(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image"
    if suffix in {".ppt", ".pptx"}:
        return "pptx"
    return "unknown"


def save_original(filename: str, data: bytes) -> tuple[str, str, Path, str]:
    ensure_directories()
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("仅支持 PDF、PNG/JPG/WEBP 图片和 PPT/PPTX 文件。")
    doc_hash = file_sha256(data)
    document_id = document_id_from_hash(doc_hash)
    file_type = file_type_from_name(filename)
    safe_suffix = suffix or ".bin"
    target = ORIGINALS_DIR / f"{document_id}{safe_suffix}"
    target.write_bytes(data)
    return document_id, doc_hash, target, file_type


def copy_sample(source: Path) -> tuple[str, str, Path, str]:
    data = source.read_bytes()
    document_id, doc_hash, target, file_type = save_original(source.name, data)
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    return document_id, doc_hash, target, file_type
