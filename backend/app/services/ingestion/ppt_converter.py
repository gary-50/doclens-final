from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from app.core.config import CACHE_DIR


def convert_ppt_to_pdf(source: Path, document_id: str) -> Path:
    executable = shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        raise RuntimeError(
            "当前系统未找到 LibreOffice/soffice，无法直接导入 PPT/PPTX。"
            "请先将 PPT 导出为 PDF 后上传，或安装 LibreOffice。"
        )
    output_dir = CACHE_DIR / "pptx_converted" / document_id
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [
                executable,
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(output_dir),
                str(source),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("PPT/PPTX 转 PDF 超时，请先手动导出 PDF 后上传。") from exc
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"PPT/PPTX 转 PDF 失败：{message}")
    matches = sorted(output_dir.glob("*.pdf"))
    if not matches:
        raise RuntimeError("PPT/PPTX 转 PDF 未生成输出文件。")
    return matches[0]
