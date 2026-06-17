from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.core.config import CACHE_DIR
from app.db.repository import Repository, new_id
from app.services.models.gateway import ModelGateway, local_hash_embedding
from app.services.schemas import EvidenceRecord

VISUAL_EMBEDDING_TYPES = {"page_summary", "page_image", "chart", "figure", "table", "formula"}
REGION_EMBEDDING_TYPES = {"chart", "figure", "table", "formula"}


def build_embeddings(
    repository: Repository,
    document_id: str,
    evidence: list[EvidenceRecord],
    gateway: ModelGateway,
) -> tuple[str, str, int]:
    inputs = _embedding_inputs(repository, evidence)
    vectors = gateway.embed_inputs(inputs)
    rows: list[dict[str, Any]] = []
    for item, input_item, vector in zip(evidence, inputs, vectors, strict=True):
        rows.append(
            {
                "id": new_id("emb"),
                "evidence_id": item.id,
                "text_hash": hashlib.sha256(_embedding_hash_source(input_item).encode("utf-8")).hexdigest(),
                "vector": vector,
            }
        )
    repository.replace_embeddings(document_id, gateway.embedding_provider, gateway.embedding_model, rows)
    return gateway.embedding_provider, gateway.embedding_model, len(rows)


def _embedding_inputs(repository: Repository, evidence: list[EvidenceRecord]) -> list[dict[str, str]]:
    page_image_cache: dict[str, str] = {}
    inputs: list[dict[str, str]] = []
    for item in evidence:
        image_path, modality = _embedding_image_path(repository, item, page_image_cache)
        inputs.append({"text": item.embedding_text(), "image_path": image_path, "modality": modality})
    return inputs


def _embedding_hash_source(input_item: dict[str, str]) -> str:
    return "\n".join(
        [
            str(input_item.get("text") or ""),
            f"image_path:{input_item.get('image_path') or ''}",
            f"modality:{input_item.get('modality') or 'text'}",
        ]
    )


def _embedding_image_path(
    repository: Repository,
    item: EvidenceRecord,
    page_image_cache: dict[str, str],
) -> tuple[str, str]:
    """Return the image input for multimodal embeddings.

    Text evidence stays text-only. Visual evidence uses the rendered page image,
    and structured evidence with a bbox uses a cropped region so the embedding is
    anchored to the actual chart/table/formula instead of the whole page.
    """
    if item.type not in VISUAL_EMBEDDING_TYPES:
        return "", "text"
    page_image = _page_image_path(repository, item, page_image_cache)
    if not page_image:
        return "", "visual-text"
    if item.type in REGION_EMBEDDING_TYPES and item.bbox:
        crop_path = _embedding_region_crop(item, page_image)
        if crop_path:
            return crop_path, "image-region"
    return page_image, "image-page"


def _page_image_path(
    repository: Repository,
    item: EvidenceRecord,
    page_image_cache: dict[str, str],
) -> str:
    image_path = str(item.metadata.get("image_path") or "").strip()
    if not image_path and item.page_id:
        if item.page_id not in page_image_cache:
            page = repository.get_page(item.page_id) or {}
            page_image_cache[item.page_id] = str(page.get("image_path") or "")
        image_path = page_image_cache[item.page_id]
    path = Path(image_path) if image_path else None
    return str(path) if path and path.exists() else ""


def _embedding_region_crop(item: EvidenceRecord, page_image: str) -> str:
    bbox = _valid_bbox(item.bbox)
    if not bbox:
        return ""
    source = Path(page_image)
    if not source.exists():
        return ""
    digest = hashlib.sha256(
        "|".join(
            [
                item.id,
                str(source.resolve()),
                str(int(source.stat().st_mtime)),
                ",".join(f"{value:.6f}" for value in bbox),
            ]
        ).encode("utf-8")
    ).hexdigest()[:16]
    crop_dir = CACHE_DIR / "embedding_regions" / item.document_id
    crop_dir.mkdir(parents=True, exist_ok=True)
    target = crop_dir / f"{item.id}_{digest}.jpg"
    if target.exists():
        return str(target)
    try:
        with Image.open(source) as image:
            converted = ImageOps.exif_transpose(image).convert("RGB")
            width, height = converted.size
            padding_x = max(8, int(width * 0.012))
            padding_y = max(8, int(height * 0.012))
            left = max(0, int(bbox[0] * width) - padding_x)
            top = max(0, int(bbox[1] * height) - padding_y)
            right = min(width, int(bbox[2] * width) + padding_x)
            bottom = min(height, int(bbox[3] * height) + padding_y)
            if right - left < 8 or bottom - top < 8:
                return ""
            converted.crop((left, top, right, bottom)).save(target, format="JPEG", quality=90, optimize=True)
    except OSError:
        return ""
    return str(target)


def _valid_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        bbox = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if any(item < 0.0 or item > 1.0 for item in bbox):
        return None
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        return None
    return bbox


def retrieve(
    repository: Repository,
    document_id: str,
    question: str,
    gateway: ModelGateway,
    *,
    top_k: int,
    mode: str = "multimodal",
) -> list[EvidenceRecord]:
    rows = repository.list_embeddings(
        document_id,
        gateway.embedding_provider,
        gateway.embedding_model,
        mode=mode,
    )
    use_local_fallback = False
    provider = gateway.embedding_provider
    model = gateway.embedding_model
    if not rows and gateway.embedding_provider != "local-hash":
        rows = repository.list_embeddings(
            document_id,
            "local-hash",
            "hashing-256",
            mode=mode,
        )
        use_local_fallback = bool(rows)
        provider = "local-hash"
        model = "hashing-256"
    if not rows:
        return []
    query_embedding = local_hash_embedding(question) if use_local_fallback else gateway.embed_texts([question])[0]
    query_vector = np.asarray(query_embedding, dtype=np.float32)
    ranked = _rank_embedding_rows(question, _tokens(question), rows, query_vector, provider, model)
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    hits = _select_diverse_hits(ranked, top_k)
    return _add_structured_companions(repository, document_id, question, hits, top_k, mode)


def retrieve_across_documents(
    repository: Repository,
    document_ids: list[str],
    question: str,
    gateway: ModelGateway,
    *,
    top_k: int,
    mode: str = "multimodal",
) -> list[EvidenceRecord]:
    """跨文档检索：查询向量只计算一次，所有文档的证据统一打分排序。

    每个文档独立回退：主索引（API embedding）缺失的文档使用 local-hash 索引，
    两组各用与索引匹配的查询向量打分后合并。不做结构化伴随补充（multimodal
    模式下伴随类型本来为空，跨文档场景保持检索结果纯粹由统一打分决定）。
    """
    primary_rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    for document_id in document_ids:
        rows = repository.list_embeddings(
            document_id,
            gateway.embedding_provider,
            gateway.embedding_model,
            mode=mode,
        )
        if rows:
            primary_rows.extend(rows)
            continue
        if gateway.embedding_provider != "local-hash":
            rows = repository.list_embeddings(document_id, "local-hash", "hashing-256", mode=mode)
            if rows:
                fallback_rows.extend(rows)
    if not primary_rows and not fallback_rows:
        return []
    query_tokens = _tokens(question)
    ranked: list[tuple[float, EvidenceRecord]] = []
    if primary_rows:
        query_vector = np.asarray(gateway.embed_texts([question])[0], dtype=np.float32)
        ranked.extend(
            _rank_embedding_rows(
                question,
                query_tokens,
                primary_rows,
                query_vector,
                gateway.embedding_provider,
                gateway.embedding_model,
            )
        )
    if fallback_rows:
        query_vector = np.asarray(local_hash_embedding(question), dtype=np.float32)
        ranked.extend(
            _rank_embedding_rows(question, query_tokens, fallback_rows, query_vector, "local-hash", "hashing-256")
        )
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    hits = _select_diverse_hits(ranked, top_k)
    return _ensure_document_coverage(ranked, hits, top_k)


def _ensure_document_coverage(
    ranked: list[tuple[float, EvidenceRecord]],
    hits: list[EvidenceRecord],
    top_k: int,
) -> list[EvidenceRecord]:
    """跨文档检索的来源覆盖保证：有索引的文档至少贡献 min_per_doc 条证据。

    对照类问题（“A 文档的结果是否满足 B 文档的要求”）的关键词常整体偏向
    其中一份文档，纯按分数排序会让另一份文档完全缺席，模型只能回答
    “证据不足”。这里在保留整体 top-1 的前提下，把缺席文档的最高分证据
    换进来，并在 retrieval 元数据中标记 document_coverage 以保持可解释性。
    """
    doc_ids = {item.document_id for _, item in ranked}
    if len(doc_ids) <= 1 or not hits:
        return hits
    min_per_doc = max(1, min(2, top_k // len(doc_ids)))
    counts = Counter(item.document_id for item in hits)
    selected_ids = {item.id for item in hits}
    additions: list[EvidenceRecord] = []
    for doc_id in sorted(doc_ids):
        need = min_per_doc - counts.get(doc_id, 0)
        for _, item in ranked:
            if need <= 0:
                break
            if item.document_id != doc_id or item.id in selected_ids:
                continue
            retrieval = item.metadata.get("retrieval") if isinstance(item.metadata, dict) else {}
            if not isinstance(retrieval, dict):
                retrieval = {}
            item.metadata = {**item.metadata, "retrieval": {**retrieval, "document_coverage": True}}
            additions.append(item)
            selected_ids.add(item.id)
            need -= 1
    if not additions:
        return hits
    result = list(hits)
    while len(result) + len(additions) > top_k:
        doc_counts = Counter(item.document_id for item in result)
        removable = [item for item in result[1:] if doc_counts[item.document_id] > min_per_doc]
        if not removable:
            break
        worst = min(removable, key=lambda item: float(item.score or 0))
        result.remove(worst)
    result.extend(additions)
    result.sort(key=lambda item: float(item.score or 0), reverse=True)
    return result[:top_k]


def _rank_embedding_rows(
    question: str,
    query_tokens: set[str],
    rows: list[dict[str, Any]],
    query_vector: np.ndarray,
    provider: str,
    model: str,
) -> list[tuple[float, EvidenceRecord]]:
    matrix = np.asarray([row["vector"] for row in rows], dtype=np.float32)
    matrix_norm = np.linalg.norm(matrix, axis=1)
    query_norm = float(np.linalg.norm(query_vector))
    scores = matrix @ query_vector / (matrix_norm * query_norm + 1e-8)
    ranked: list[tuple[float, EvidenceRecord]] = []
    for score, row in zip(scores.tolist(), rows, strict=True):
        item = EvidenceRecord.from_dict(row["evidence"])
        breakdown = _score_breakdown(question, query_tokens, item, float(score))
        boosted = float(breakdown["total_score"])
        item.score = boosted
        item.metadata = {
            **item.metadata,
            "retrieval": breakdown,
            "retrieval_index": {"provider": provider, "model": model},
        }
        ranked.append((boosted, item))
    return ranked


def question_type(question: str) -> str:
    lowered = question.lower()
    explicit_pages = _explicit_pages(question)
    cross_page_markers = ("跨页", "对比第", "分别支持", "两个页面", "多页")
    if len(explicit_pages) >= 2 or any(marker in question for marker in cross_page_markers):
        return "cross_page_question"
    if any(key in question for key in ("公式", "变量", "符号", "推导", "formula", "score")):
        return "formula_question"
    if any(key in question for key in ("图", "趋势", "折线", "柱状", "曲线", "figure", "chart")):
        return "chart_question"
    if (
        any(key in question for key in ("表格", "最高", "最低", "比较", "数值", "指标", "权重", "评分标准", "推荐指标", "table"))
        or re.search(r"表\s*\d+", question)
    ):
        return "table_question"
    if any(key in question for key in ("第几页", "在哪", "位置", "引用", "哪一页")):
        return "locator_question"
    return "text_question"


def _add_structured_companions(
    repository: Repository,
    document_id: str,
    question: str,
    hits: list[EvidenceRecord],
    top_k: int,
    mode: str,
) -> list[EvidenceRecord]:
    qtype = question_type(question)
    companion_types = _companion_types(qtype, mode)
    if not companion_types or not hits:
        return hits
    existing_ids = {item.id for item in hits}
    existing_types = {item.type for item in hits}
    existing_pairs = {(item.page_no, item.type) for item in hits}
    pages = _ordered_unique([item.page_no for item in hits] + _explicit_pages(question))
    companions: list[EvidenceRecord] = []
    type_rank = {item_type: index for index, item_type in enumerate(companion_types)}
    allow_repeat_types = qtype == "cross_page_question"
    for page_no in pages:
        candidates = [
            EvidenceRecord.from_dict(raw)
            for raw in repository.list_evidence(document_id, page_no=page_no)
        ]
        candidates.sort(key=lambda item: type_rank.get(item.type, len(type_rank)))
        for item in candidates:
            if item.id in existing_ids or item.type not in companion_types:
                continue
            if allow_repeat_types:
                if (item.page_no, item.type) in existing_pairs:
                    continue
            elif item.type in existing_types:
                continue
            breakdown = _companion_breakdown(question, item)
            item.score = float(breakdown["total_score"])
            item.metadata = {
                **item.metadata,
                "retrieval": breakdown,
                "retrieval_companion": True,
            }
            companions.append(item)
            existing_ids.add(item.id)
            existing_types.add(item.type)
            existing_pairs.add((item.page_no, item.type))
    return _merge_companions(hits, companions, top_k)


def _companion_types(qtype: str, mode: str) -> list[str]:
    if mode == "multimodal":
        return ["page_image"]
    if qtype == "cross_page_question":
        return ["chart", "figure", "formula", "table", "page_summary"]
    if qtype == "chart_question":
        return ["chart", "figure", "page_summary"]
    if qtype == "table_question":
        return ["table", "page_summary"]
    if qtype == "formula_question":
        return ["formula", "page_summary"]
    if qtype == "text_question" and mode == "text":
        return ["page_summary"]
    return []


def _companion_breakdown(query: str, item: EvidenceRecord) -> dict[str, Any]:
    breakdown = _score_breakdown(query, _tokens(query), item, 0.0)
    breakdown["companion_boost"] = 0.18
    breakdown["total_score"] = round(float(breakdown["total_score"]) + 0.18, 6)
    return breakdown


def _merge_companions(
    hits: list[EvidenceRecord],
    companions: list[EvidenceRecord],
    top_k: int,
) -> list[EvidenceRecord]:
    if not companions:
        return hits[:top_k]
    if len(hits) + len(companions) <= top_k:
        return hits + companions
    selected: list[EvidenceRecord] = []
    seen: set[str] = set()

    def add(item: EvidenceRecord) -> None:
        if len(selected) >= top_k or item.id in seen:
            return
        selected.append(item)
        seen.add(item.id)

    add(hits[0])
    for item in companions:
        add(item)
    for item in hits[1:]:
        add(item)
    return selected


def _select_diverse_hits(
    ranked: list[tuple[float, EvidenceRecord]],
    top_k: int,
) -> list[EvidenceRecord]:
    if top_k <= 0:
        return []
    pool = [item for _, item in ranked[: max(top_k * 4, top_k + 8)]]
    selected: list[EvidenceRecord] = []
    remaining = list(pool)
    seen_ids: set[str] = set()

    while remaining and len(selected) < top_k:
        if not selected:
            item = remaining.pop(0)
            _apply_diversity_metadata(item, float(item.score or 0), 0.0, 0.0, len(selected) + 1)
            selected.append(item)
            seen_ids.add(item.id)
            continue
        best_index = 0
        best_adjusted = -float("inf")
        best_bonus = 0.0
        best_penalty = 0.0
        for index, item in enumerate(remaining):
            if item.id in seen_ids:
                continue
            bonus, penalty = _diversity_adjustment(item, selected)
            adjusted = float(item.score or 0) + bonus - penalty
            if adjusted > best_adjusted:
                best_index = index
                best_adjusted = adjusted
                best_bonus = bonus
                best_penalty = penalty
        item = remaining.pop(best_index)
        _apply_diversity_metadata(item, best_adjusted, best_bonus, best_penalty, len(selected) + 1)
        selected.append(item)
        seen_ids.add(item.id)

    for _, item in ranked:
        if len(selected) >= top_k:
            break
        if item.id in seen_ids:
            continue
        _apply_diversity_metadata(item, float(item.score or 0), 0.0, 0.0, len(selected) + 1)
        selected.append(item)
        seen_ids.add(item.id)
    return selected


def _diversity_adjustment(item: EvidenceRecord, selected: list[EvidenceRecord]) -> tuple[float, float]:
    # 页码与组合键都带 document_id：单文档检索时等价于原 page_no 键，
    # 跨文档检索时不同文档的同号页不会被误判为冗余。
    selected_docs = {entry.document_id for entry in selected}
    selected_pages = {(entry.document_id, entry.page_no) for entry in selected}
    selected_types = {entry.type for entry in selected}
    selected_pairs = {(entry.document_id, entry.page_no, entry.type) for entry in selected}
    bonus = 0.0
    penalty = 0.0
    if item.document_id not in selected_docs:
        bonus += 0.03
    if (item.document_id, item.page_no) not in selected_pages:
        bonus += 0.025
    else:
        penalty += 0.035
    if item.type not in selected_types:
        bonus += 0.025
    else:
        penalty += 0.025
    if (item.document_id, item.page_no, item.type) in selected_pairs:
        penalty += 0.08
    return bonus, penalty


def _apply_diversity_metadata(
    item: EvidenceRecord,
    adjusted_score: float,
    coverage_boost: float,
    redundancy_penalty: float,
    rank: int,
) -> None:
    retrieval = item.metadata.get("retrieval") if isinstance(item.metadata, dict) else {}
    if not isinstance(retrieval, dict):
        retrieval = {}
    retrieval = {
        **retrieval,
        "diversity_rank": rank,
        "coverage_boost": round(coverage_boost, 6),
        "redundancy_penalty": round(redundancy_penalty, 6),
        "diversity_adjusted_score": round(adjusted_score, 6),
    }
    item.metadata = {**item.metadata, "retrieval": retrieval}


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[A-Za-z0-9_.-]+", text.lower()))
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    words.update(chinese_terms)
    words.update(_chinese_ngrams(chinese_terms))
    return words


def _chinese_ngrams(terms: list[str]) -> set[str]:
    grams: set[str] = set()
    for term in terms:
        compact = re.sub(r"\s+", "", term)
        for size in (2, 3, 4):
            if len(compact) <= size:
                continue
            grams.update(compact[index : index + size] for index in range(len(compact) - size + 1))
    return grams


def _explicit_pages(text: str) -> list[int]:
    return _ordered_unique(int(match.group(1)) for match in re.finditer(r"第\s*(\d+)\s*页", text))


def _ordered_unique(values: Any) -> list[Any]:
    ordered: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _score_breakdown(
    query: str,
    query_tokens: set[str],
    item: EvidenceRecord,
    vector_score: float,
) -> dict[str, Any]:
    haystack = f"{item.title}\n{item.content}".lower()
    keyword_boost = 0.0
    matched_terms: list[str] = []
    for token in query_tokens:
        if token and token.lower() in haystack:
            keyword_boost += 0.035
            matched_terms.append(token)
    keyword_boost = min(keyword_boost, 0.245)
    page_boost = 0.0
    if item.page_no in _explicit_pages(query):
        page_boost += 0.28
    qtype = question_type(query)
    expanded_terms = _query_expansion_terms(query, qtype, query_tokens)
    matched_expansions = [
        term
        for term in expanded_terms
        if term.lower() in haystack and term.lower() not in {matched.lower() for matched in matched_terms}
    ]
    semantic_boost = min(len(matched_expansions) * 0.026, 0.208)
    type_boost = 0.0
    if qtype == "cross_page_question":
        if item.type in {"chart", "figure", "table", "formula"}:
            type_boost += 0.22
        elif item.type == "page_summary":
            type_boost += 0.08
    if qtype == "chart_question":
        if item.type in {"chart", "figure"}:
            type_boost += 0.24
        elif item.type == "page_summary":
            type_boost += 0.08
    if qtype == "table_question":
        if item.type == "table":
            type_boost += 0.24
        elif item.type == "page_summary":
            type_boost += 0.08
    if qtype == "formula_question":
        if item.type == "formula":
            type_boost += 0.24
        elif item.type == "page_summary":
            type_boost += 0.08
    if qtype == "locator_question":
        type_boost += 0.06
    penalty = 0.0
    if item.type == "page_image":
        penalty -= 0.02
    total = vector_score + keyword_boost + semantic_boost + page_boost + type_boost + penalty
    if not math.isfinite(total):
        total = 0.0
    return {
        "question_type": qtype,
        "vector_score": round(vector_score, 6),
        "keyword_boost": round(keyword_boost, 6),
        "semantic_boost": round(semantic_boost, 6),
        "page_boost": round(page_boost, 6),
        "type_boost": round(type_boost, 6),
        "penalty": round(penalty, 6),
        "total_score": round(total, 6),
        "matched_terms": sorted(matched_terms)[:12],
        "matched_expansions": sorted(matched_expansions)[:12],
        "expanded_terms": sorted(expanded_terms)[:18],
    }


def _query_expansion_terms(query: str, qtype: str, query_tokens: set[str]) -> set[str]:
    lowered = query.lower()
    terms: set[str] = set()
    if qtype == "cross_page_question":
        terms.update(
            {
                "chart",
                "figure",
                "table",
                "formula",
                "section",
                "summary",
                "compare",
                "trend",
                "value",
            }
        )
    elif qtype == "chart_question":
        terms.update({"chart", "figure", "trend", "curve", "increase", "rise", "rising", "decrease"})
    elif qtype == "table_question":
        terms.update({"table", "row", "column", "value", "total", "compare", "comparison", "maximum", "minimum"})
    elif qtype == "formula_question":
        terms.update({"formula", "equation", "variable", "coefficient", "weight", "term", "combine", "relationship"})
    elif qtype == "locator_question":
        terms.update({"page", "location", "reference", "section"})

    trigger_map = {
        ("最高", "最好", "最高值", "top", "highest", "best"): {"highest", "best", "maximum", "max", "top"},
        ("最低", "最低值", "lowest", "minimum"): {"lowest", "minimum", "min"},
        ("趋势", "变化", "图", "figure", "chart"): {"trend", "change", "increase", "decrease", "figure", "chart"},
        ("准确率", "性能", "效果", "accuracy", "performance"): {"accuracy", "performance", "result"},
        ("权重", "评分", "占多少", "weight", "criterion"): {
            "weight",
            "scoring",
            "criterion",
            "criteria",
            "权重",
            "占比",
        },
        ("指标", "metric"): {
            "metric",
            "precision",
            "recall",
            "f1",
            "指标",
        },
        ("公式", "变量", "符号", "formula", "equation"): {"formula", "equation", "variable", "coefficient", "weight"},
        ("目标", "目的", "主要目标", "goal", "objective"): {"goal", "objective", "purpose", "target"},
        ("验收", "要求", "标准", "requirement"): {"requirement", "acceptance", "baseline", "standard"},
        ("文档类型", "支持哪些文档", "pdf", "ppt"): {"pdf", "scanned", "document", "slide", "screenshot", "image"},
    }
    for triggers, expansions in trigger_map.items():
        if any(trigger in lowered or trigger in query for trigger in triggers):
            terms.update(expansions)
    token_keys = {token.lower() for token in query_tokens}
    return {term for term in terms if term.lower() not in token_keys}
