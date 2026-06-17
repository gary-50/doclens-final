from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PageRecord:
    id: str
    document_id: str
    page_no: int
    image_path: str
    width: int
    height: int
    raw_text: str = ""
    is_scanned: bool = False
    text_blocks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "page_no": self.page_no,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "raw_text": self.raw_text,
            "is_scanned": self.is_scanned,
            "text_blocks": self.text_blocks,
        }


@dataclass
class EvidenceRecord:
    id: str
    document_id: str
    page_id: str
    page_no: int
    type: str
    title: str
    content: str
    bbox: list[float] | None = None
    source: str = ""
    model: str = ""
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    image_url: str | None = None

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "EvidenceRecord":
        return cls(
            id=item["id"],
            document_id=item["document_id"],
            page_id=item["page_id"],
            page_no=int(item["page_no"]),
            type=item.get("type", "text"),
            title=item.get("title", ""),
            content=item.get("content", ""),
            bbox=item.get("bbox"),
            source=item.get("source", ""),
            model=item.get("model", ""),
            confidence=item.get("confidence"),
            metadata=item.get("metadata") or {},
            score=float(item.get("score", 0.0)),
            image_url=item.get("image_url"),
        )

    def citation(self) -> str:
        return f"第 {self.page_no} 页，{self.title or self.type}，证据 {self.id}"

    def embedding_text(self) -> str:
        return "\n".join(
            [
                f"页码：第 {self.page_no} 页",
                f"证据类型：{self.type}",
                f"标题：{self.title}",
                f"内容：{self.content}",
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "page_id": self.page_id,
            "page_no": self.page_no,
            "type": self.type,
            "title": self.title,
            "content": self.content,
            "bbox": self.bbox,
            "source": self.source,
            "model": self.model,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "score": self.score,
            "citation": self.citation(),
            "image_url": self.image_url,
        }
