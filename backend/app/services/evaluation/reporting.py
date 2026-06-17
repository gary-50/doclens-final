from __future__ import annotations

import json
from typing import Any


MODE_LABELS = {"text": "纯文本", "summary": "页面摘要", "multimodal": "多模态"}
CORE_METRICS = (
    ("recall_at_k", "Recall@K", 0.95),
    ("type_hit", "Type Hit", 0.90),
    ("bbox_hit", "BBox Hit", 0.85),
    ("answer_hit", "Answer Hit", 0.90),
    ("citation_pass", "Citation Pass", 0.95),
)
CORE_METRIC_KEYS = tuple(key for key, _, _ in CORE_METRICS)
DECISION_WEIGHTS = {
    "recall_at_k": 0.34,
    "type_hit": 0.22,
    "bbox_hit": 0.14,
    "answer_hit": 0.20,
    "citation_pass": 0.08,
}
EVIDENCE_TYPE_LABELS = {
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
STRESS_FOCUS_LABELS = {
    "table_value_reasoning": "表格数值",
    "chart_trend_reasoning": "图表趋势",
    "formula_grounding": "公式落点",
    "figure_detail_grounding": "图片细节",
    "page_image_detail": "截图细节",
    "cross_page_structured": "跨页结构",
    "near_duplicate_page": "相邻页干扰",
    "chart_text_consistency": "图文一致",
}
SOURCE_TYPE_PRIORITY = (
    "cross_page",
    "table",
    "chart",
    "formula",
    "figure",
    "page_image",
    "page_summary",
    "ocr_text",
    "text",
)
LIST_FIELD_KEYS = (
    "expected_pages",
    "retrieved_pages",
    "expected_types",
    "retrieved_types",
    "expected_answer_terms",
)


def evaluation_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = _normalized_rows(rows)
    by_mode: dict[str, dict[str, Any]] = {}
    for row in rows:
        mode = str(row.get("mode") or "unknown")
        bucket = by_mode.setdefault(
            mode,
            {
                "count": 0.0,
                "recall_at_k": 0.0,
                "type_hit": 0.0,
                "bbox_hit": 0.0,
                "answer_hit": 0.0,
                "citation_pass": 0.0,
                "latency_ms": 0.0,
            },
        )
        bucket["count"] += 1
        for key in CORE_METRIC_KEYS:
            value = _optional_float(row.get(key))
            if value is None:
                continue
            bucket[key] += value
            bucket[f"{key}_count"] = bucket.get(f"{key}_count", 0.0) + 1
        bucket["latency_ms"] += _safe_float(row.get("latency_ms"))
    for bucket in by_mode.values():
        count = max(bucket["count"], 1.0)
        for key in CORE_METRIC_KEYS:
            metric_count = bucket.get(f"{key}_count", 0.0)
            bucket[key] = round(bucket[key] / metric_count, 3) if metric_count else None
            bucket[f"{key}_count"] = int(metric_count)
        bucket["latency_ms"] = round(bucket["latency_ms"] / count, 1)
    dataset_profile = _dataset_profile(rows, by_mode)
    ranked_modes = _ranked_modes(by_mode)
    conclusion = _conclusion(ranked_modes, len(rows))
    diagnostics = _diagnostics(rows)
    ablation = _ablation_dashboard(by_mode, ranked_modes, diagnostics)
    stress_profile = _stress_profile(rows, dataset_profile, ranked_modes, diagnostics, ablation)
    credibility_profile = _credibility_profile(
        rows,
        dataset_profile,
        ranked_modes,
        diagnostics,
        ablation,
        stress_profile,
    )
    return {
        "modes": by_mode,
        "row_count": len(rows),
        "dataset_profile": dataset_profile,
        "ranked_modes": ranked_modes,
        "conclusion": conclusion,
        "diagnostics": diagnostics,
        "ablation": ablation,
        "stress_profile": stress_profile,
        "credibility_profile": credibility_profile,
    }


def evaluation_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    normalized_rows = _normalized_rows(rows)
    summary = evaluation_summary(normalized_rows)
    return {"summary": summary, "markdown": format_evaluation_markdown(normalized_rows, summary=summary)}


def format_evaluation_markdown(rows: list[dict[str, Any]], *, summary: dict[str, Any] | None = None) -> str:
    rows = _normalized_rows(rows)
    summary = summary or evaluation_summary(rows)
    conclusion = summary["conclusion"]
    ranked_modes = summary["ranked_modes"]
    modes = summary["modes"]
    diagnostics = summary["diagnostics"]
    stress_profile = summary["stress_profile"]
    credibility = summary["credibility_profile"]
    lines = [
        "# DocLens 三模式评测结果",
        "",
        "## 实验结论",
        "",
        f"- 样本记录：{summary['row_count']} 条。",
        f"- 题集画像：{_dataset_profile_sentence(summary['dataset_profile'])}",
        f"- 可信度画像：{credibility['label']}，{credibility['report_sentence']}",
        f"- 压力测试画像：{stress_profile['label']}，{stress_profile['report_sentence']}",
        f"- 结论：{conclusion['headline']}",
        f"- 报告表述：{conclusion['report_sentence']}",
        "",
        "## 综合排序",
        "",
        "| Rank | Mode | Score | Recall@K | Type Hit | BBox Hit | Answer Hit | Citation Pass | Latency |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, item in enumerate(ranked_modes, start=1):
        lines.append(
            f"| {index} | {item['label']} | {item['decision_score']:.3f} | "
            f"{_metric_cell(item.get('recall_at_k'))} | {_metric_cell(item.get('type_hit'))} | "
            f"{_metric_cell(item.get('bbox_hit'))} | {_metric_cell(item.get('answer_hit'))} | "
            f"{_metric_cell(item.get('citation_pass'))} | {item['latency_ms']:.0f} ms |"
        )
    ablation = summary["ablation"]
    lines.extend(
        [
            "",
            "## 消融实验驾驶舱",
            "",
            f"- 基线：{ablation['baseline_label']}；推荐：{ablation['best_label']}；结论：{ablation['headline']}",
            f"- 解释：{ablation['report_sentence']}",
            "",
            "| Metric | Baseline | Best | Delta | Gate |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for item in ablation["metric_deltas"]:
        lines.append(
            f"| {item['label']} | {_metric_cell(item.get('baseline'))} | {_metric_cell(item.get('best'))} | "
            f"{_signed_metric_cell(item.get('delta'))} | {item['gate_label']} |"
        )
    lines.extend(["", "关键实验动作："])
    for action in ablation["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(
        [
            "",
            "## 可信度与天花板效应",
            "",
            f"- 状态：{credibility['label']}；可信度得分：{credibility['score']} / 100。",
            f"- 报告口径：{credibility['report_position']}",
            f"- 天花板效应：{credibility['ceiling_effect']['label']}，"
            f"{credibility['ceiling_effect']['explanation']}",
            "",
            "| Gate | Status | Value | Detail |",
            "| --- | --- | --- | --- |",
        ]
    )
    for gate in credibility["gates"]:
        lines.append(
            f"| {gate['label']} | {gate['status_label']} | {gate['value']} | {gate['detail']} |"
        )
    lines.extend(["", "下一批压力题："])
    for item in credibility["next_stress_questions"]:
        lines.append(f"- {item['title']}：{item['question']}（{item['why']}）")
    lines.extend(
        [
            "",
            "## 压力测试画像",
            "",
            f"- 状态：{stress_profile['label']}；得分：{stress_profile['score']} / 100。",
            f"- 说明：{stress_profile['report_sentence']}",
            f"- 模式差距：Best-Text {stress_profile['decision_gap_to_baseline']:+.3f}，"
            f"Best-Second {stress_profile['decision_gap_to_second']:+.3f}，"
            f"最大核心指标差 {stress_profile['max_metric_delta']:+.3f}，"
            f"打平指标 {stress_profile['flat_metric_count']} / 5。",
            "",
            "| Gate | Status | Value | Detail |",
            "| --- | --- | --- | --- |",
        ]
    )
    for gate in stress_profile["gates"]:
        lines.append(
            f"| {gate['label']} | {gate['status_label']} | {gate['value']} | {gate['detail']} |"
        )
    coverage_profile = stress_profile.get("coverage_profile") or _empty_stress_coverage_profile()
    lines.extend(
        [
            "",
            "### 压力覆盖轴",
            "",
            f"- 覆盖状态：{coverage_profile['label']}，"
            f"{coverage_profile['covered_axis_count']} / {coverage_profile['axis_count']} 个覆盖轴达标，"
            f"综合覆盖率 {float(coverage_profile['coverage_ratio']):.0%}。",
            "",
            "| Axis | Status | Coverage | Covered | Missing |",
            "| --- | --- | ---: | --- | --- |",
        ]
    )
    for axis in coverage_profile["axes"]:
        lines.append(
            f"| {axis['label']} | {axis['status_label']} | {axis['value']} | "
            f"{'、'.join(axis['covered']) or '-'} | {'、'.join(axis['missing']) or '-'} |"
        )
    lines.extend(
        [
            "",
            "### 压力覆盖矩阵",
            "",
            "| Type | Questions | Stress | Pages | Expected Evidence | Focus |",
            "| --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for item in coverage_profile["matrix"]:
        pages = "、".join(f"P{page}" for page in item["pages"]) or "-"
        expected = "、".join(_evidence_type_label(item_type) for item_type in item["expected_types"]) or "-"
        focuses = "、".join(_stress_focus_label(focus) for focus in item["stress_focuses"]) or "-"
        lines.append(
            f"| {item['label']} | {item['question_count']} | {item['stress_question_count']} | "
            f"{pages} | {expected} | {focuses} |"
        )
    lines.extend(["", "覆盖缺口："])
    for item in coverage_profile["gaps"]:
        lines.append(f"- {item}")
    lines.extend(["", "建议压力样本："])
    for item in stress_profile["recommended_cases"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## 模式均值",
            "",
            "| Mode | Count | Recall@K | Type Hit | BBox Hit | Answer Hit | Citation Pass | Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in ("text", "summary", "multimodal"):
        row = modes.get(mode)
        if not row:
            continue
        lines.append(
            f"| {MODE_LABELS.get(mode, mode)} | {int(row.get('count') or 0)} | "
            f"{_metric_cell(row.get('recall_at_k'))} | "
            f"{_metric_cell(row.get('type_hit'))} | "
            f"{_metric_cell(row.get('bbox_hit'))} | "
            f"{_metric_cell(row.get('answer_hit'))} | "
            f"{_metric_cell(row.get('citation_pass'))} | "
            f"{float(row.get('latency_ms') or 0):.0f} ms |"
        )
    lines.extend(
        [
            "",
            "## 失败案例与改进动作",
            "",
            f"- 弱项记录：{diagnostics['weak_case_count']} 条；页码漏召回：{diagnostics['page_miss_count']} 条；类型漏命中：{diagnostics['type_miss_count']} 条；bbox 漏定位：{diagnostics['bbox_miss_count']} 条；答案事实未命中：{diagnostics['answer_miss_count']} 条；引用未通过：{diagnostics['citation_miss_count']} 条。",
        ]
    )
    for item in diagnostics["recommendations"]:
        lines.append(f"- 建议：{item}")
    lines.extend(
        [
            "",
            "| Question | Mode | Issue | Action |",
            "| --- | --- | --- | --- |",
        ]
    )
    weak_cases = diagnostics["weak_cases"]
    if weak_cases:
        for item in weak_cases:
            lines.append(
                f"| {item['question_id']} | {item['label']} | {item['issue']} | {item['action']} |"
            )
    else:
        lines.append("| - | - | 暂无明显失败案例 | 继续扩展评测集覆盖真实课程资料 |")
    lines.extend(
        [
            "",
            "## 明细记录",
            "",
            "| Question | Mode | Recall@K | Type Hit | BBox Hit | Answer Hit | Citation Pass | Latency |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['question_id']} | {MODE_LABELS.get(str(row['mode']), row['mode'])} | "
            f"{_metric_cell(row.get('recall_at_k'))} | {_metric_cell(row.get('type_hit'))} | "
            f"{_metric_cell(row.get('bbox_hit'))} | "
            f"{_metric_cell(row.get('answer_hit'))} | "
            f"{_metric_cell(row.get('citation_pass'))} | "
            f"{int(_safe_float(row.get('latency_ms')))} ms |"
        )
    return "\n".join(lines) + "\n"


def _dataset_profile(rows: list[dict[str, Any]], by_mode: dict[str, dict[str, Any]]) -> dict[str, Any]:
    question_signatures: set[str] = set()
    documents: set[str] = set()
    pages: set[int] = set()
    expected_type_counts: dict[str, int] = {}
    stress_focus_counts: dict[str, int] = {}
    structured_question_count = 0
    stress_question_count = 0

    for index, row in enumerate(rows):
        question_id = str(row.get("question_id") or "").strip()
        question = str(row.get("question") or "").strip()
        signature = question_id or question or f"row:{index}"
        if signature in question_signatures:
            continue
        question_signatures.add(signature)

        document_id = str(row.get("document_id") or "").strip()
        if document_id:
            documents.add(document_id)

        row_types = {str(item) for item in _loads_list(row.get("expected_types")) if str(item)}
        if row_types & {"chart", "table", "formula", "figure"}:
            structured_question_count += 1
        for item_type in row_types:
            expected_type_counts[item_type] = expected_type_counts.get(item_type, 0) + 1

        difficulty = str(row.get("difficulty") or "").strip()
        stress_focus = str(row.get("stress_focus") or "").strip()
        if difficulty.startswith("stress") or stress_focus or "_stress_" in question_id:
            stress_question_count += 1
            focus_key = stress_focus or difficulty or "stress"
            stress_focus_counts[focus_key] = stress_focus_counts.get(focus_key, 0) + 1

        for page in _loads_list(row.get("expected_pages")):
            try:
                pages.add(int(page))
            except (TypeError, ValueError):
                continue

    question_count = len(question_signatures)
    page_numbers = sorted(pages)
    mode_keys = sorted(by_mode.keys(), key=lambda mode: ("text", "summary", "multimodal", mode).index(mode) if mode in {"text", "summary", "multimodal"} else 99)
    return {
        "row_count": len(rows),
        "question_count": question_count,
        "mode_count": len(by_mode),
        "modes": mode_keys,
        "mode_labels": [MODE_LABELS.get(mode, mode) for mode in mode_keys],
        "document_count": len(documents),
        "documents": sorted(documents),
        "page_count": len(page_numbers),
        "page_numbers": page_numbers[:24],
        "page_range_label": _page_range_label(page_numbers),
        "structured_question_count": structured_question_count,
        "structured_question_ratio": round(structured_question_count / max(question_count, 1), 3),
        "stress_question_count": stress_question_count,
        "stress_question_ratio": round(stress_question_count / max(question_count, 1), 3),
        "stress_focus_counts": dict(sorted(stress_focus_counts.items())),
        "expected_type_counts": dict(sorted(expected_type_counts.items())),
    }


def _dataset_profile_sentence(profile: dict[str, Any]) -> str:
    return (
        f"{int(profile.get('question_count') or 0)} 道原始题，"
        f"{int(profile.get('mode_count') or 0)} 种模式，"
        f"{int(profile.get('document_count') or 0)} 份文档，"
        f"覆盖 {profile.get('page_range_label') or '暂无页码'}，"
        f"结构化题 {int(profile.get('structured_question_count') or 0)} 道"
        f"（{float(profile.get('structured_question_ratio') or 0):.0%}），"
        f"压力题 {int(profile.get('stress_question_count') or 0)} 道。"
    )


def _page_range_label(pages: list[int]) -> str:
    if not pages:
        return "暂无页码"
    if len(pages) == 1:
        return f"P{pages[0]}"
    if len(pages) <= 6:
        return "、".join(f"P{page}" for page in pages)
    return f"P{pages[0]}-P{pages[-1]}（{len(pages)} 页）"


def _ranked_modes(by_mode: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for mode, row in by_mode.items():
        metric_values = {key: _optional_float(row.get(key)) for key in CORE_METRIC_KEYS}
        latency = float(row.get("latency_ms") or 0)
        score = _decision_score(metric_values, latency)
        ranked.append(
            {
                "mode": mode,
                "label": MODE_LABELS.get(mode, mode),
                "decision_score": round(score, 4),
                **{key: _round_optional(metric_values[key]) for key in CORE_METRIC_KEYS},
                "available_metric_count": sum(1 for value in metric_values.values() if value is not None),
                "latency_ms": round(latency, 1),
                "capability_bonus": 0.0,
            }
        )
    return sorted(
        ranked,
        key=lambda item: (
            item["decision_score"],
            _sort_metric(item.get("recall_at_k")),
            _sort_metric(item.get("type_hit")),
            _sort_metric(item.get("bbox_hit")),
            _sort_metric(item.get("answer_hit")),
            _sort_metric(item.get("citation_pass")),
            -item["latency_ms"],
        ),
        reverse=True,
    )


def _decision_score(metric_values: dict[str, float | None], latency: float) -> float:
    available_weight = sum(DECISION_WEIGHTS[key] for key, value in metric_values.items() if value is not None)
    if not available_weight:
        return -min(latency / 10000, 0.08)
    weighted_score = sum(
        (value or 0.0) * DECISION_WEIGHTS[key]
        for key, value in metric_values.items()
        if value is not None
    ) / available_weight
    return weighted_score - min(latency / 10000, 0.08)


def _ablation_dashboard(
    by_mode: dict[str, dict[str, Any]],
    ranked_modes: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    if not ranked_modes:
        return {
            "available": False,
            "baseline_mode": "text",
            "baseline_label": "纯文本",
            "best_mode": "",
            "best_label": "暂无",
            "headline": "尚未形成消融结论。",
            "report_sentence": "运行评测后才能解释三种检索模式的贡献。",
            "metric_deltas": [],
            "gates": [],
            "mode_cards": [],
            "contribution_stack": [],
            "next_actions": ["先运行 evaluation/scripts/run_evaluation.py 生成三模式结果。"],
        }
    baseline_mode = "text" if "text" in by_mode else ranked_modes[-1]["mode"]
    best = ranked_modes[0]
    best_mode = str(best["mode"])
    baseline = by_mode.get(baseline_mode, {})
    best_row = by_mode.get(best_mode, {})
    metric_deltas = [
        _metric_delta_payload(key, label, threshold, baseline, best_row)
        for key, label, threshold in CORE_METRICS
    ]
    gates = _quality_gates(metric_deltas, best_row)
    mode_cards = [_mode_ablation_card(item, by_mode.get(str(item["mode"]), {}), baseline) for item in ranked_modes]
    contribution_stack = _contribution_stack(metric_deltas, best)
    passed_gates = sum(1 for item in gates if item["status"] == "passed")
    headline = (
        f"{best['label']}通过 {passed_gates}/{len(gates)} 项实验门禁，"
        f"相对{MODE_LABELS.get(baseline_mode, baseline_mode)}综合差值 {best['decision_score'] - _rank_score(ranked_modes, baseline_mode):+.3f}。"
    )
    available_deltas = _available_deltas(metric_deltas)
    if available_deltas and all(abs(value) < 0.001 for value in available_deltas):
        report_sentence = (
            "核心指标当前与纯文本基线基本打平，报告应如实标注并继续扩大真实扫描/PPT样本，"
            "用更强压力题验证三种模式的真实边界。"
        )
    else:
        positive = [item for item in metric_deltas if _optional_float(item.get("delta")) is not None and float(item["delta"]) > 0]
        report_sentence = (
            f"{best['label']}的主要增益来自"
            f"{'、'.join(item['label'] for item in positive[:3]) if positive else '综合稳定性'}；"
            "驾驶舱已把收益、代价和未通过门禁拆开，便于报告中解释消融实验。"
        )
    return {
        "available": True,
        "baseline_mode": baseline_mode,
        "baseline_label": MODE_LABELS.get(baseline_mode, baseline_mode),
        "best_mode": best_mode,
        "best_label": best["label"],
        "headline": headline,
        "report_sentence": report_sentence,
        "metric_deltas": metric_deltas,
        "gates": gates,
        "mode_cards": mode_cards,
        "contribution_stack": contribution_stack,
        "next_actions": _ablation_actions(metric_deltas, gates, diagnostics),
    }


def _metric_delta_payload(
    key: str,
    label: str,
    threshold: float,
    baseline: dict[str, Any],
    best: dict[str, Any],
) -> dict[str, Any]:
    baseline_value = _optional_float(baseline.get(key))
    best_value = _optional_float(best.get(key))
    if baseline_value is None or best_value is None:
        return {
            "key": key,
            "label": label,
            "baseline": None,
            "best": None,
            "delta": None,
            "threshold": threshold,
            "status": "unavailable",
            "gate_label": "未计入（缺少 gold）",
            "tone": "unavailable",
        }
    delta = round(best_value - baseline_value, 3)
    status = "passed" if best_value >= threshold else "warning"
    return {
        "key": key,
        "label": label,
        "baseline": round(baseline_value, 3),
        "best": round(best_value, 3),
        "delta": delta,
        "threshold": threshold,
        "status": status,
        "gate_label": f"{'通过' if status == 'passed' else '待补'} >= {threshold:.2f}",
        "tone": "gain" if delta > 0 else "flat" if abs(delta) < 0.001 else "loss",
    }


def _quality_gates(metric_deltas: list[dict[str, Any]], best_row: dict[str, Any]) -> list[dict[str, Any]]:
    gates = [
        {
            "label": item["label"],
            "value": item["best"],
            "threshold": item["threshold"],
            "status": item["status"],
            "status_label": _gate_status_label(str(item["status"])),
            "detail": item["gate_label"],
        }
        for item in metric_deltas
    ]
    latency = float(best_row.get("latency_ms") or 0.0)
    gates.append(
        {
            "label": "Latency",
            "value": round(latency, 1),
            "threshold": 1500,
            "status": "passed" if latency <= 1500 else "warning",
            "status_label": "通过" if latency <= 1500 else "待补",
            "detail": "通过 <= 1500ms" if latency <= 1500 else "待补 <= 1500ms",
        }
    )
    return gates


def _mode_ablation_card(
    ranked_item: dict[str, Any],
    row: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    metrics = {key: _round_optional(_optional_float(row.get(key))) for key, _, _ in CORE_METRICS}
    deltas = {
        key: _delta_optional(row.get(key), baseline.get(key))
        for key, _, _ in CORE_METRICS
    }
    risks = []
    for key, label, threshold in CORE_METRICS:
        value = _optional_float(row.get(key))
        if value is None:
            risks.append(f"{label} 缺少 gold，未计入门禁")
        elif value < threshold:
            risks.append(f"{label} 未过 {threshold:.2f}")
    if not risks:
        risks.append("核心门禁通过，可作为报告候选。")
    strengths = [
        label
        for key, label, _ in CORE_METRICS
        if (_optional_float(row.get(key)) or 0.0) >= 0.999
    ][:3]
    return {
        "mode": ranked_item["mode"],
        "label": ranked_item["label"],
        "score": ranked_item["decision_score"],
        "latency_ms": round(float(row.get("latency_ms") or 0.0), 1),
        "metrics": metrics,
        "deltas": deltas,
        "strengths": strengths or ["仍需扩大评测样本"],
        "risks": risks[:3],
    }


def _contribution_stack(metric_deltas: list[dict[str, Any]], best: dict[str, Any]) -> list[dict[str, Any]]:
    stack = [
        {
            "label": item["label"],
            "value": item["delta"],
            "detail": f"{_metric_cell(item.get('baseline'))} -> {_metric_cell(item.get('best'))}",
        }
        for item in metric_deltas
        if _optional_float(item.get("delta")) is not None and float(item["delta"]) > 0
    ]
    if not stack:
        stack.append(
            {
                "label": "稳定性",
                "value": 0.0,
                "detail": "当前样本未拉开差距，需要扩大评测集寻找真实边界。",
            }
        )
    return stack[:5]


def _ablation_actions(
    metric_deltas: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> list[str]:
    actions: list[str] = []
    weak_gates = [item for item in gates if item["status"] != "passed"]
    if weak_gates:
        actions.append(f"优先补齐 {weak_gates[0]['label']} 门禁，再重新跑三模式评测。")
    if diagnostics.get("weak_case_count"):
        actions.append("把失败案例加入回归题集，答辩时展示从失败到修复的闭环。")
    if any(item.get("status") == "unavailable" for item in metric_deltas):
        actions.append("为未计入的 Answer/BBox 等指标补充人工或外部 gold 后再复测。")
    available_deltas = _available_deltas(metric_deltas)
    if available_deltas and all(abs(value) < 0.001 for value in available_deltas):
        actions.append("当前核心指标打平，下一轮增加扫描件、PPT截图和跨页表格题拉开消融差异。")
    actions.append("报告中保留纯文本基线、页面摘要中间层、多模态 evidence 三段式消融解释。")
    return actions[:4]


def _stress_profile(
    rows: list[dict[str, Any]],
    dataset_profile: dict[str, Any],
    ranked_modes: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    ablation: dict[str, Any],
) -> dict[str, Any]:
    if not rows or not ranked_modes:
        return {
            "available": False,
            "status": "missing",
            "label": "待生成",
            "tone": "warning",
            "score": 0,
            "headline": "尚未形成压力测试画像。",
            "report_sentence": "运行三模式评测后才能判断题集是否足以拉开模式差距。",
            "question_count": 0,
            "row_count": 0,
            "document_count": 0,
            "structured_question_ratio": 0.0,
            "stress_question_count": 0,
            "stress_question_ratio": 0.0,
            "stress_focus_count": 0,
            "stress_focus_counts": {},
            "decision_gap_to_baseline": 0.0,
            "decision_gap_to_second": 0.0,
            "max_metric_delta": 0.0,
            "flat_metric_count": 5,
            "passed_gate_count": 0,
            "gate_count": 0,
            "gates": [],
            "coverage_profile": _empty_stress_coverage_profile(),
            "recommended_cases": ["先运行 evaluation/scripts/run_evaluation.py 生成三模式结果。"],
        }

    coverage_profile = _stress_coverage_profile(rows, dataset_profile)
    question_count = int(dataset_profile.get("question_count") or 0)
    row_count = int(dataset_profile.get("row_count") or len(rows))
    document_count = int(dataset_profile.get("document_count") or 0)
    mode_set = {str(mode) for mode in dataset_profile.get("modes") or []}
    structured_count = int(dataset_profile.get("structured_question_count") or 0)
    structured_ratio = float(dataset_profile.get("structured_question_ratio") or 0.0)
    stress_question_count = int(dataset_profile.get("stress_question_count") or 0)
    stress_question_ratio = float(dataset_profile.get("stress_question_ratio") or 0.0)
    stress_focus_counts = dataset_profile.get("stress_focus_counts") or {}
    stress_focus_count = len(stress_focus_counts) if isinstance(stress_focus_counts, dict) else 0
    weak_case_count = int(diagnostics.get("weak_case_count") or 0)
    best = ranked_modes[0]
    second = ranked_modes[1] if len(ranked_modes) > 1 else ranked_modes[0]
    baseline = next((item for item in ranked_modes if item["mode"] == "text"), ranked_modes[-1])
    best_score = float(best.get("decision_score") or 0.0)
    baseline_score = float(baseline.get("decision_score") or 0.0)
    second_score = float(second.get("decision_score") or 0.0)
    metric_deltas = ablation.get("metric_deltas") or []
    abs_deltas = [abs(value) for value in _available_deltas(metric_deltas)]
    max_metric_delta = round(max(abs_deltas or [0.0]), 3)
    flat_metric_count = sum(1 for value in abs_deltas if value < 0.02)
    expected_rows = question_count * max(len(mode_set), 1)
    completeness = row_count / max(expected_rows, 1)
    gates = [
        _stress_gate(
            "题量",
            question_count >= 8,
            f"{question_count} 题",
            "建议至少 8 道原始题，避免单个样例把三模式打平。",
        ),
        _stress_gate(
            "模式覆盖",
            {"text", "summary", "multimodal"}.issubset(mode_set) and completeness >= 0.95,
            f"{len(mode_set)} 种 / {row_count} 条",
            "需要 text、summary、multimodal 三组都参与同一批题。",
        ),
        _stress_gate(
            "结构化压力",
            structured_count >= 3 and structured_ratio >= 0.35,
            f"{structured_count} 题 / {structured_ratio:.0%}",
            "至少覆盖图表、表格、公式或图片问题，才能检验多模态 evidence。",
        ),
        _stress_gate(
            "压力题覆盖",
            stress_question_count >= 3 and stress_focus_count >= 2,
            f"{stress_question_count} 题 / {stress_focus_count} 类",
            "默认评测应包含可复现压力题，而不只在题集设计器里临时生成。",
        ),
        _stress_gate(
            "文档覆盖",
            document_count >= 2 or question_count >= 12,
            f"{document_count} 份文档",
            "多文档或更大单文档题集更能暴露泛化边界。",
        ),
        _stress_gate(
            "差距可解释",
            max_metric_delta >= 0.05 or weak_case_count > 0,
            f"最大差 {max_metric_delta:.2f} / 弱项 {weak_case_count}",
            "如果核心指标几乎全打平，需要加入更难样本解释模式边界。",
        ),
    ]
    passed_gate_count = sum(1 for gate in gates if gate["status"] == "passed")
    decision_gap_to_baseline = round(best_score - baseline_score, 3)
    decision_gap_to_second = round(best_score - second_score, 3)
    spread_points = min(max_metric_delta, 0.25) / 0.25 * 30
    coverage_points = passed_gate_count / max(len(gates), 1) * 40
    axis_points = float(coverage_profile.get("coverage_ratio") or 0.0) * 15
    weak_points = min(weak_case_count, max(question_count, 1)) / max(question_count, 1) * 15
    score = int(round(min(100, coverage_points + axis_points + spread_points + weak_points)))
    if passed_gate_count >= 4 and (max_metric_delta >= 0.05 or weak_case_count > 0):
        status = "ready"
        label = "可支撑对比"
        tone = "passed"
        report_sentence = (
            "当前题集已经具备基础压力，能把三模式收益、代价和失败边界写入报告。"
        )
    elif passed_gate_count >= 3:
        status = "limited"
        label = "区分度有限"
        tone = "caution"
        report_sentence = (
            "当前题集覆盖了部分压力维度，但样本规模或指标差距仍偏弱，报告中应说明仍需扩展。"
        )
    else:
        status = "insufficient"
        label = "需要压力样本"
        tone = "warning"
        report_sentence = (
            "当前样本不足以证明三模式真实差异，应加入扫描件、PPT截图、跨页表格和图表推理题。"
        )
    headline = (
        f"{label}：{question_count} 题、{document_count} 份文档、"
        f"结构化占比 {structured_ratio:.0%}，最大核心指标差 {max_metric_delta:.2f}。"
    )
    return {
        "available": True,
        "status": status,
        "label": label,
        "tone": tone,
        "score": score,
        "headline": headline,
        "report_sentence": report_sentence,
        "question_count": question_count,
        "row_count": row_count,
        "document_count": document_count,
        "structured_question_count": structured_count,
        "structured_question_ratio": round(structured_ratio, 3),
        "stress_question_count": stress_question_count,
        "stress_question_ratio": round(stress_question_ratio, 3),
        "stress_focus_count": stress_focus_count,
        "stress_focus_counts": stress_focus_counts if isinstance(stress_focus_counts, dict) else {},
        "decision_gap_to_baseline": decision_gap_to_baseline,
        "decision_gap_to_second": decision_gap_to_second,
        "max_metric_delta": max_metric_delta,
        "flat_metric_count": flat_metric_count,
        "passed_gate_count": passed_gate_count,
        "gate_count": len(gates),
        "gates": gates,
        "coverage_profile": coverage_profile,
        "recommended_cases": _stress_recommended_cases(gates, flat_metric_count, weak_case_count, coverage_profile),
    }


def _empty_stress_coverage_profile() -> dict[str, Any]:
    return {
        "axis_count": 0,
        "covered_axis_count": 0,
        "coverage_ratio": 0.0,
        "label": "待生成",
        "axes": [],
        "matrix": [],
        "gaps": ["先运行三模式评测，再生成压力覆盖画像。"],
        "focus_gaps": [],
    }


def _stress_coverage_profile(rows: list[dict[str, Any]], dataset_profile: dict[str, Any]) -> dict[str, Any]:
    unique_rows = _unique_question_rows(rows)
    question_count = int(dataset_profile.get("question_count") or len(unique_rows))
    expected_type_counts = dict(dataset_profile.get("expected_type_counts") or {})
    stress_focus_counts = dict(dataset_profile.get("stress_focus_counts") or {})
    source_type_counts: dict[str, int] = {}
    stress_source_type_counts: dict[str, int] = {}
    difficulty_counts: dict[str, int] = {}
    pages: set[int] = set()
    matrix: dict[str, dict[str, Any]] = {}

    for row in unique_rows:
        row_types = {str(item) for item in _loads_list(row.get("expected_types")) if str(item)}
        source_type = _infer_source_type(row.get("source_type"), row_types)
        source_type_counts[source_type] = source_type_counts.get(source_type, 0) + 1
        difficulty = str(row.get("difficulty") or _difficulty_bucket(row_types, source_type)).strip() or "unknown"
        difficulty_counts[difficulty] = difficulty_counts.get(difficulty, 0) + 1
        is_stress = _is_stress_row(row)
        if is_stress:
            stress_source_type_counts[source_type] = stress_source_type_counts.get(source_type, 0) + 1
        bucket = matrix.setdefault(
            source_type,
            {
                "source_type": source_type,
                "label": _evidence_type_label(source_type),
                "question_count": 0,
                "stress_question_count": 0,
                "pages": set(),
                "expected_types": set(),
                "stress_focuses": set(),
            },
        )
        bucket["question_count"] += 1
        bucket["stress_question_count"] += 1 if is_stress else 0
        bucket["expected_types"].update(row_types)
        focus = str(row.get("stress_focus") or "").strip()
        if focus:
            bucket["stress_focuses"].add(focus)
        for page in _loads_list(row.get("expected_pages")):
            try:
                page_no = int(page)
            except (TypeError, ValueError):
                continue
            pages.add(page_no)
            bucket["pages"].add(page_no)

    structured_types = {"chart", "table", "formula", "figure"}
    covered_structured = sorted(set(expected_type_counts) & structured_types)
    covered_question_layers = _covered_question_layers(source_type_counts, stress_source_type_counts)
    covered_focuses = sorted(key for key, count in stress_focus_counts.items() if count)
    difficulty_layers = _covered_difficulty_layers(difficulty_counts)
    axes = [
        _coverage_axis(
            "题型层级",
            covered_question_layers,
            ["正文基线", "页面摘要", "结构化", "跨页", "截图/OCR"],
            "至少覆盖正文、页面级、结构化、跨页和截图/OCR题，才能贴近真实课程材料。",
        ),
        _coverage_axis(
            "结构化证据",
            [_evidence_type_label(item) for item in covered_structured],
            ["表格", "图表", "公式", "图片"],
            "图表、表格、公式和图片是开题报告里的多模态验收重点。",
        ),
        _coverage_axis(
            "压力场景",
            [_stress_focus_label(item) for item in covered_focuses],
            ["表格数值", "图表趋势", "公式落点", "跨页结构", "截图细节"],
            "压力题要能拉开纯文本、摘要和多模态链路的边界。",
        ),
        _coverage_axis(
            "难度梯度",
            difficulty_layers,
            ["基础题", "结构化题", "视觉压力", "跨页压力"],
            "同一题集应同时保留基线题和更难的视觉/跨页回归题。",
        ),
    ]
    covered_axis_count = sum(1 for axis in axes if axis["status"] == "passed")
    coverage_ratio = round(sum(float(axis["score"]) for axis in axes) / max(len(axes), 1), 3)
    matrix_rows = [_coverage_matrix_row(item) for item in matrix.values()]
    gaps = _coverage_gaps(axes, source_type_counts, stress_source_type_counts, stress_focus_counts, question_count)
    if coverage_ratio >= 0.80:
        label = "覆盖扎实"
    elif coverage_ratio >= 0.55:
        label = "覆盖中等"
    else:
        label = "覆盖偏弱"
    return {
        "axis_count": len(axes),
        "covered_axis_count": covered_axis_count,
        "coverage_ratio": coverage_ratio,
        "label": label,
        "question_count": question_count,
        "page_count": len(pages),
        "source_type_counts": dict(sorted(source_type_counts.items())),
        "stress_source_type_counts": dict(sorted(stress_source_type_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "axes": axes,
        "matrix": sorted(matrix_rows, key=lambda item: _source_type_order(str(item["source_type"]))),
        "gaps": gaps,
        "focus_gaps": _focus_gaps(stress_focus_counts),
    }


def _coverage_axis(label: str, covered: list[str], required: list[str], detail: str) -> dict[str, Any]:
    covered_unique = _unique_preserve_order(covered)
    missing = [item for item in required if item not in covered_unique]
    score = round(min(len(covered_unique) / max(len(required), 1), 1.0), 3)
    status = "passed" if score >= 0.75 else "warning"
    return {
        "label": label,
        "status": status,
        "status_label": "通过" if status == "passed" else "待补",
        "score": score,
        "value": f"{len(covered_unique)}/{len(required)}",
        "covered": covered_unique,
        "missing": missing,
        "detail": detail,
    }


def _coverage_matrix_row(item: dict[str, Any]) -> dict[str, Any]:
    expected_types = sorted(str(value) for value in item["expected_types"])
    stress_focuses = sorted(str(value) for value in item["stress_focuses"])
    pages = sorted(int(value) for value in item["pages"])
    source_type = str(item["source_type"])
    question_count = int(item["question_count"])
    stress_question_count = int(item["stress_question_count"])
    needs_stress = source_type in {"chart", "table", "formula", "figure", "page_image", "cross_page"}
    status = "passed" if question_count and (not needs_stress or stress_question_count) else "warning"
    return {
        "source_type": source_type,
        "label": item["label"],
        "status": status,
        "status_label": "通过" if status == "passed" else "待补",
        "question_count": question_count,
        "stress_question_count": stress_question_count,
        "pages": pages[:10],
        "expected_types": expected_types,
        "stress_focuses": stress_focuses,
        "detail": (
            f"{question_count} 题，压力 {stress_question_count} 题，覆盖 {len(pages)} 页；"
            f"期望证据 {', '.join(_evidence_type_label(item_type) for item_type in expected_types) or '暂无'}。"
        ),
    }


def _coverage_gaps(
    axes: list[dict[str, Any]],
    source_type_counts: dict[str, int],
    stress_source_type_counts: dict[str, int],
    stress_focus_counts: dict[str, int],
    question_count: int,
) -> list[str]:
    gaps: list[str] = []
    for axis in axes:
        if axis["status"] == "passed":
            continue
        missing = "、".join(axis["missing"][:3])
        gaps.append(f"{axis['label']}缺口：补齐 {missing}。")
    if question_count < 8:
        gaps.append("题量仍低于 8 道，建议把自动题集扩到 8-12 道后再写强结论。")
    if not source_type_counts.get("cross_page") and not stress_focus_counts.get("cross_page_structured"):
        gaps.append("缺少跨页结构化比较题，难以验证多页课程资料的真实召回边界。")
    if not (source_type_counts.get("page_image") or source_type_counts.get("ocr_text") or stress_focus_counts.get("page_image_detail")):
        gaps.append("缺少扫描件/PPT截图细节题，无法证明视觉 evidence 对纯文本的补足。")
    if not any(stress_source_type_counts.get(item) for item in ("table", "chart", "formula", "figure", "page_image", "cross_page")):
        gaps.append("压力题没有绑定结构化或视觉证据，三模式差异可能被样本天花板掩盖。")
    return _unique_preserve_order(gaps)[:5]


def _focus_gaps(stress_focus_counts: dict[str, int]) -> list[dict[str, str]]:
    required = {
        "table_value_reasoning": "加入只看表格数值的比较题。",
        "chart_trend_reasoning": "加入图表趋势与正文结论核对题。",
        "formula_grounding": "加入公式变量、符号和 bbox 定位题。",
        "cross_page_structured": "加入跨页表格/图表对比题。",
        "page_image_detail": "加入扫描件或 PPT 截图中只靠视觉可见的术语题。",
    }
    gaps = []
    for key, action in required.items():
        if stress_focus_counts.get(key):
            continue
        gaps.append({"focus": key, "label": _stress_focus_label(key), "action": action})
    return gaps[:4]


def _covered_question_layers(
    source_type_counts: dict[str, int],
    stress_source_type_counts: dict[str, int],
) -> list[str]:
    layers: list[str] = []
    if source_type_counts.get("text") or source_type_counts.get("ocr_text"):
        layers.append("正文基线")
    if source_type_counts.get("page_summary"):
        layers.append("页面摘要")
    if any(source_type_counts.get(item) for item in ("table", "chart", "formula", "figure")):
        layers.append("结构化")
    if source_type_counts.get("cross_page") or stress_source_type_counts.get("cross_page"):
        layers.append("跨页")
    if source_type_counts.get("page_image") or source_type_counts.get("ocr_text") or stress_source_type_counts.get("page_image"):
        layers.append("截图/OCR")
    return layers


def _covered_difficulty_layers(difficulty_counts: dict[str, int]) -> list[str]:
    labels: list[str] = []
    if any(key in difficulty_counts for key in ("text_baseline", "visual_summary")):
        labels.append("基础题")
    if "structured" in difficulty_counts:
        labels.append("结构化题")
    if any(str(key).startswith("stress_visual") for key in difficulty_counts):
        labels.append("视觉压力")
    if any("cross_page" in str(key) for key in difficulty_counts):
        labels.append("跨页压力")
    return labels


def _unique_question_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        question_id = str(row.get("question_id") or "").strip()
        question = str(row.get("question") or "").strip()
        signature = question_id or question or f"row:{index}"
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(row)
    return unique


def _infer_source_type(source_type: Any, row_types: set[str]) -> str:
    explicit = str(source_type or "").strip()
    if explicit:
        return explicit
    for item_type in SOURCE_TYPE_PRIORITY:
        if item_type in row_types:
            return item_type
    return next(iter(sorted(row_types)), "unknown")


def _difficulty_bucket(row_types: set[str], source_type: str) -> str:
    if source_type == "cross_page":
        return "stress_cross_page"
    if row_types & {"chart", "table", "formula", "figure"}:
        return "structured"
    if row_types & {"page_summary", "page_image"}:
        return "visual_summary"
    return "text_baseline"


def _is_stress_row(row: dict[str, Any]) -> bool:
    question_id = str(row.get("question_id") or "")
    difficulty = str(row.get("difficulty") or "")
    return difficulty.startswith("stress") or bool(str(row.get("stress_focus") or "").strip()) or "_stress_" in question_id


def _evidence_type_label(item_type: str) -> str:
    return EVIDENCE_TYPE_LABELS.get(item_type, item_type or "未知")


def _stress_focus_label(focus: str) -> str:
    return STRESS_FOCUS_LABELS.get(focus, focus or "压力")


def _source_type_order(item_type: str) -> int:
    try:
        return SOURCE_TYPE_PRIORITY.index(item_type)
    except ValueError:
        return len(SOURCE_TYPE_PRIORITY)


def _unique_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _stress_gate(label: str, passed: bool, value: str, detail: str) -> dict[str, Any]:
    return {
        "label": label,
        "status": "passed" if passed else "warning",
        "status_label": "通过" if passed else "待补",
        "value": value,
        "detail": detail,
    }


def _stress_recommended_cases(
    gates: list[dict[str, Any]],
    flat_metric_count: int,
    weak_case_count: int,
    coverage_profile: dict[str, Any],
) -> list[str]:
    actions: list[str] = []
    missing_labels = {str(gate["label"]) for gate in gates if gate["status"] != "passed"}
    if "题量" in missing_labels:
        actions.append("把自动题集扩到至少 8-12 道，并保持每题三模式都跑完。")
    if "结构化压力" in missing_labels:
        actions.append("补充图表趋势、表格数值比较、公式解释和图片定位题。")
    if "文档覆盖" in missing_labels:
        actions.append("加入第二份课程资料或扫描/PPT导出文档，验证跨文档泛化。")
    if "差距可解释" in missing_labels or flat_metric_count >= 4:
        actions.append("加入纯文本容易漏掉的视觉题，例如跨页表格、图注引用和只在截图中出现的术语。")
    for gap in (coverage_profile.get("gaps") or [])[:2]:
        actions.append(str(gap))
    if weak_case_count:
        actions.append("把已有弱项问题固定为回归样本，复测修复前后的指标变化。")
    actions.append("最终报告中明确标注当前题集规模，避免把小样本结论表述为大规模泛化。")
    return actions[:5]


def _credibility_profile(
    rows: list[dict[str, Any]],
    dataset_profile: dict[str, Any],
    ranked_modes: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    ablation: dict[str, Any],
    stress_profile: dict[str, Any],
) -> dict[str, Any]:
    if not rows or not ranked_modes:
        return {
            "available": False,
            "status": "missing",
            "label": "待生成",
            "tone": "warning",
            "score": 0,
            "headline": "尚未形成评测可信度画像。",
            "report_sentence": "运行三模式评测后才能判断结果是否具备报告说服力。",
            "report_position": "先生成 evaluation/results，再把样本规模、模式覆盖和失败边界写入报告。",
            "ceiling_effect": _ceiling_effect_payload(False, 0, 0.0),
            "gates": [],
            "evidence_strength": [],
            "next_stress_questions": _next_stress_questions({}, stress_profile, 5, 0, 0),
        }

    question_count = int(dataset_profile.get("question_count") or 0)
    row_count = int(dataset_profile.get("row_count") or len(rows))
    document_count = int(dataset_profile.get("document_count") or 0)
    mode_set = {str(mode) for mode in dataset_profile.get("modes") or []}
    structured_count = int(dataset_profile.get("structured_question_count") or 0)
    structured_ratio = float(dataset_profile.get("structured_question_ratio") or 0.0)
    stress_question_count = int(dataset_profile.get("stress_question_count") or 0)
    stress_focus_counts = dataset_profile.get("stress_focus_counts") or {}
    stress_focus_count = len(stress_focus_counts) if isinstance(stress_focus_counts, dict) else 0
    weak_case_count = int(diagnostics.get("weak_case_count") or 0)
    metric_deltas = ablation.get("metric_deltas") or []
    abs_deltas = [abs(value) for value in _available_deltas(metric_deltas)]
    max_metric_delta = round(max(abs_deltas or [0.0]), 3)
    flat_metric_count = int(stress_profile.get("flat_metric_count") or sum(1 for value in abs_deltas if value < 0.02))
    expected_rows = question_count * max(len(mode_set), 1)
    completeness = row_count / max(expected_rows, 1)
    best = ranked_modes[0]
    best_metric_values = [_optional_float(best.get(key)) for key, _, _ in CORE_METRICS]
    available_best_metric_values = [value for value in best_metric_values if value is not None]
    best_metric_floor = round(min(available_best_metric_values or [0.0]), 3)
    ceiling_active = (
        len(available_best_metric_values) == len(CORE_METRICS)
        and best_metric_floor >= 0.999
        and flat_metric_count >= 4
        and max_metric_delta < 0.02
    )
    gates = [
        _credibility_gate(
            "样本规模",
            question_count >= 12,
            f"{question_count} 题",
            "建议至少 12 道题支撑课程项目报告；8 道以下只适合作为功能回归。",
        ),
        _credibility_gate(
            "文档多样性",
            document_count >= 2 or question_count >= 20,
            f"{document_count} 份",
            "多文档或更大题集能降低单一样例材料带来的偶然性。",
        ),
        _credibility_gate(
            "三模式闭环",
            {"text", "summary", "multimodal"}.issubset(mode_set) and completeness >= 0.95,
            f"{len(mode_set)} 种 / {row_count} 条",
            "同一批题必须同时跑完 text、summary、multimodal，才可做消融排序。",
        ),
        _credibility_gate(
            "结构化覆盖",
            structured_count >= 4 and structured_ratio >= 0.35,
            f"{structured_count} 题 / {structured_ratio:.0%}",
            "图表、表格、公式和图片题能证明系统不只是普通文本 RAG。",
        ),
        _credibility_gate(
            "压力样本",
            stress_question_count >= 4 and stress_focus_count >= 3,
            f"{stress_question_count} 题 / {stress_focus_count} 类",
            "需要显式包含视觉、跨页和定位压力题，才能解释模式边界。",
        ),
        _credibility_gate(
            "边界证据",
            max_metric_delta >= 0.05 or weak_case_count > 0,
            f"最大差 {max_metric_delta:.2f} / 弱项 {weak_case_count}",
            "至少应出现可解释差距或弱项，否则只能说明题集太容易。",
        ),
        _credibility_gate(
            "天花板复核",
            not ceiling_active,
            f"打平 {flat_metric_count}/5",
            "核心指标全 1.00 时应标注天花板效应，并继续加入更难样本。",
        ),
    ]
    sample_points = min(question_count / 20, 1.0) * 22
    document_points = min(document_count / 3, 1.0) * 14
    structured_points = min(structured_ratio / 0.45, 1.0) * 16
    stress_points = min(stress_question_count / 6, 1.0) * 14
    mode_points = min(completeness, 1.0) * (14 if {"text", "summary", "multimodal"}.issubset(mode_set) else 7)
    spread_points = min(max_metric_delta / 0.12, 1.0) * 14
    boundary_points = min(weak_case_count / max(question_count, 1), 0.20) / 0.20 * 6
    score = sample_points + document_points + structured_points + stress_points + mode_points + spread_points + boundary_points
    if ceiling_active:
        score -= 18
    score = int(round(max(0, min(100, score))))

    if ceiling_active:
        status = "ceiling_effect"
        label = "高分但需压测"
        tone = "caution"
        report_sentence = (
            "主指标已经稳定，但当前题集触发天花板效应，报告中应把结论限定为小样本回归验证，"
            "并展示下一轮压力题如何继续检验泛化。"
        )
        report_position = (
            "可以写成“当前题集三模式均通过，推荐多模态作为可解释交付路径”；"
            "不宜写成“大规模泛化显著优于基线”。"
        )
    elif score >= 75 and (max_metric_delta >= 0.05 or weak_case_count > 0):
        status = "report_ready"
        label = "可写入报告"
        tone = "passed"
        report_sentence = "当前评测同时具备覆盖度和边界证据，可以支撑三模式收益、代价和失败案例分析。"
        report_position = "可在最终报告中作为主实验结果，并保留弱项样本作为工业级回归门禁。"
    elif score >= 55:
        status = "limited"
        label = "可信度中等"
        tone = "caution"
        report_sentence = "当前评测有基础覆盖，但样本规模、边界差距或压力类型仍不足，应作为阶段性结果。"
        report_position = "报告中可描述为原型验证结果，同时列出扩展题集和复测计划。"
    else:
        status = "insufficient"
        label = "证据不足"
        tone = "warning"
        report_sentence = "当前评测证据还不足以支撑强结论，应先补齐题量、压力样本和失败边界。"
        report_position = "报告中只作为调试记录，正式结论应等待扩展评测集后再写。"

    missing_labels = {str(gate["label"]) for gate in gates if gate["status"] != "passed"}
    return {
        "available": True,
        "status": status,
        "label": label,
        "tone": tone,
        "score": score,
        "headline": f"{label}：{question_count} 题、{document_count} 份文档、可信度 {score}/100。",
        "report_sentence": report_sentence,
        "report_position": report_position,
        "ceiling_effect": _ceiling_effect_payload(ceiling_active, flat_metric_count, best_metric_floor),
        "gates": gates,
        "evidence_strength": [
            {"label": "样本", "value": f"{question_count} 题", "score": round(sample_points, 1)},
            {"label": "文档", "value": f"{document_count} 份", "score": round(document_points, 1)},
            {"label": "结构化", "value": f"{structured_ratio:.0%}", "score": round(structured_points, 1)},
            {"label": "压力", "value": f"{stress_question_count} 题", "score": round(stress_points, 1)},
            {"label": "边界", "value": f"差 {max_metric_delta:.2f}", "score": round(spread_points + boundary_points, 1)},
        ],
        "next_stress_questions": _next_stress_questions(
            stress_focus_counts if isinstance(stress_focus_counts, dict) else {},
            stress_profile,
            flat_metric_count,
            weak_case_count,
            len(missing_labels),
        ),
    }


def _credibility_gate(label: str, passed: bool, value: str, detail: str) -> dict[str, Any]:
    return {
        "label": label,
        "status": "passed" if passed else "warning",
        "status_label": "通过" if passed else "待补",
        "value": value,
        "detail": detail,
    }


def _ceiling_effect_payload(active: bool, flat_metric_count: int, best_metric_floor: float) -> dict[str, Any]:
    if active:
        return {
            "active": True,
            "severity": "high" if flat_metric_count >= 5 else "medium",
            "label": "已触发",
            "flat_metric_count": flat_metric_count,
            "best_metric_floor": round(best_metric_floor, 3),
            "explanation": "最优模式核心指标接近满分且模式间差距过小，说明当前样本已不足以继续区分能力。",
        }
    return {
        "active": False,
        "severity": "low",
        "label": "未触发",
        "flat_metric_count": flat_metric_count,
        "best_metric_floor": round(best_metric_floor, 3),
        "explanation": "当前评测仍能暴露指标差距或弱项，可继续作为消融分析依据。",
    }


def _next_stress_questions(
    stress_focus_counts: dict[str, Any],
    stress_profile: dict[str, Any],
    flat_metric_count: int,
    weak_case_count: int,
    missing_gate_count: int,
) -> list[dict[str, str]]:
    existing_focus = {str(key) for key in stress_focus_counts}
    cases = [
        {
            "title": "扫描/PPT截图定位题",
            "question": "只根据一页扫描件或 PPT 截图，指出正文 OCR 不完整但图中可见的关键术语，并给出页码和 bbox。",
            "expected_types": "page_image, figure, page_summary",
            "mode_hint": "multimodal",
            "why": "验证视觉 evidence 是否真正补足纯文本基线。",
            "focus": "page_image_detail",
        },
        {
            "title": "跨页表格追问",
            "question": "对比两页表格中的同一指标，判断哪个方案更优，并说明每个数值来自哪一页。",
            "expected_types": "table, page_summary",
            "mode_hint": "multimodal",
            "why": "压测跨页召回、表格数值比较和引用闭环。",
            "focus": "cross_page_structured",
        },
        {
            "title": "图表-正文一致性题",
            "question": "图表趋势和正文结论是否一致？若不完全一致，请分别引用图表和正文证据。",
            "expected_types": "chart, figure, text",
            "mode_hint": "multimodal",
            "why": "避免系统只命中摘要而没有真正读取视觉证据。",
            "focus": "chart_text_consistency",
        },
        {
            "title": "公式变量落点题",
            "question": "指出公式中每个变量的含义、公式所在页码，并解释它如何影响最终排序分数。",
            "expected_types": "formula, page_summary",
            "mode_hint": "multimodal",
            "why": "检验公式区域定位和答案事实完整性。",
            "focus": "formula_grounding",
        },
        {
            "title": "反事实干扰题",
            "question": "在相邻页存在相似标题时，只回答目标页的结论，并说明为什么没有采用另一页证据。",
            "expected_types": "text, page_summary, table",
            "mode_hint": "summary",
            "why": "暴露页码、标题和相邻页重排的鲁棒性边界。",
            "focus": "near_duplicate_page",
        },
    ]
    prioritized = sorted(
        cases,
        key=lambda item: (
            str(item["focus"]) in existing_focus,
            not (flat_metric_count >= 4 and item["focus"] in {"page_image_detail", "cross_page_structured", "chart_text_consistency"}),
            not (weak_case_count == 0 and missing_gate_count > 0),
        ),
    )
    if not stress_profile.get("available"):
        prioritized.insert(
            0,
            {
                "title": "先生成基线评测",
                "question": "运行 evaluation/scripts/run_evaluation.py，确保同一批题覆盖 text、summary、multimodal 三种模式。",
                "expected_types": "text, page_summary",
                "mode_hint": "text",
                "why": "没有评测结果时无法判断下一批压力样本优先级。",
                "focus": "evaluation_bootstrap",
            },
        )
    return prioritized[:4]


def _rank_score(ranked_modes: list[dict[str, Any]], mode: str) -> float:
    for item in ranked_modes:
        if item["mode"] == mode:
            return float(item["decision_score"])
    return 0.0


def _conclusion(ranked_modes: list[dict[str, Any]], row_count: int) -> dict[str, Any]:
    if not ranked_modes:
        return {
            "best_mode": "",
            "best_label": "暂无",
            "baseline_mode": "text",
            "baseline_label": "纯文本",
            "delta": {
                "recall_at_k": 0.0,
                "type_hit": 0.0,
                "bbox_hit": 0.0,
                "answer_hit": 0.0,
                "citation_pass": 0.0,
                "latency_ms": 0.0,
            },
            "headline": "尚未形成评测结论。",
            "report_sentence": "尚未运行评测脚本，无法比较三种 RAG 模式。",
        }
    best = ranked_modes[0]
    baseline = next((item for item in ranked_modes if item["mode"] == "text"), ranked_modes[-1])
    delta = {
        "recall_at_k": _delta_optional(best.get("recall_at_k"), baseline.get("recall_at_k")),
        "type_hit": _delta_optional(best.get("type_hit"), baseline.get("type_hit")),
        "bbox_hit": _delta_optional(best.get("bbox_hit"), baseline.get("bbox_hit")),
        "answer_hit": _delta_optional(best.get("answer_hit"), baseline.get("answer_hit")),
        "citation_pass": _delta_optional(best.get("citation_pass"), baseline.get("citation_pass")),
        "latency_ms": round(float(best["latency_ms"]) - float(baseline["latency_ms"]), 1),
    }
    headline = (
        f"{best['label']}综合最优：Recall@K {_metric_cell(best.get('recall_at_k'))}，"
        f"Type Hit {_metric_cell(best.get('type_hit'))}，BBox Hit {_metric_cell(best.get('bbox_hit'))}，"
        f"Answer Hit {_metric_cell(best.get('answer_hit'))}，Citation {_metric_cell(best.get('citation_pass'))}，"
        f"平均延迟 {best['latency_ms']:.0f}ms。"
    )
    available_deltas = [value for key, value in delta.items() if key != "latency_ms" and value is not None]
    if available_deltas and all(abs(value) < 0.001 for value in available_deltas):
        report_sentence = (
            f"在 {row_count} 条评测记录上，三种模式的 Recall@K、Type Hit、BBox Hit、Answer Hit 与 Citation Pass 已基本打平；"
            "当前结论应按并列或延迟差异如实呈现，不能把多模态优势写成已经被指标证明。"
        )
    elif best["mode"] == "multimodal":
        report_sentence = (
            f"在 {row_count} 条评测记录上，{best['label']}相对{baseline['label']}"
            f"的 Recall@K 提升 {_signed_metric_cell(delta['recall_at_k'])}，"
            f"类型命中率提升 {_signed_metric_cell(delta['type_hit'])}，"
            f"bbox 定位提升 {_signed_metric_cell(delta['bbox_hit'])}，"
            f"答案事实命中提升 {_signed_metric_cell(delta['answer_hit'])}，"
            f"引用通过率提升 {_signed_metric_cell(delta['citation_pass'])}，"
            f"平均延迟变化 {delta['latency_ms']:+.0f}ms，说明统一多模态 evidence 对结构化问题更有优势。"
        )
    else:
        report_sentence = (
            f"在 {row_count} 条评测记录上，{best['label']}当前综合得分最高；"
            f"多模态链路仍可通过扩展视觉 evidence、bbox 和评测集继续增强。"
        )
    return {
        "best_mode": best["mode"],
        "best_label": best["label"],
        "baseline_mode": baseline["mode"],
        "baseline_label": baseline["label"],
        "delta": delta,
        "headline": headline,
        "report_sentence": report_sentence,
    }


def _diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    weak_cases: list[dict[str, Any]] = []
    mode_counts: dict[str, int] = {}
    page_miss_count = 0
    type_miss_count = 0
    bbox_miss_count = 0
    answer_miss_count = 0
    citation_miss_count = 0
    for row in rows:
        mode = str(row.get("mode") or "unknown")
        recall = _optional_float(row.get("recall_at_k"))
        type_hit = _optional_float(row.get("type_hit"))
        bbox_hit = _optional_float(row.get("bbox_hit"))
        answer_hit = _optional_float(row.get("answer_hit"))
        citation_pass = _optional_float(row.get("citation_pass"))
        page_miss = recall is not None and recall < 0.999
        type_miss = type_hit is not None and type_hit < 0.999
        bbox_miss = bbox_hit is not None and bbox_hit < 0.999
        answer_miss = answer_hit is not None and answer_hit < 0.999
        citation_miss = citation_pass is not None and citation_pass < 0.999
        if not page_miss and not type_miss and not bbox_miss and not answer_miss and not citation_miss:
            continue
        page_miss_count += 1 if page_miss else 0
        type_miss_count += 1 if type_miss else 0
        bbox_miss_count += 1 if bbox_miss else 0
        answer_miss_count += 1 if answer_miss else 0
        citation_miss_count += 1 if citation_miss else 0
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        expected_pages = _loads_list(row.get("expected_pages"))
        retrieved_pages = _loads_list(row.get("retrieved_pages"))
        expected_types = _loads_list(row.get("expected_types"))
        retrieved_types = _loads_list(row.get("retrieved_types"))
        weak_cases.append(
            {
                "question_id": str(row.get("question_id") or "-"),
                "question": str(row.get("question") or ""),
                "mode": mode,
                "label": MODE_LABELS.get(mode, mode),
                "recall_at_k": _round_optional(recall),
                "type_hit": _round_optional(type_hit),
                "bbox_hit": _round_optional(bbox_hit),
                "answer_hit": _round_optional(answer_hit),
                "citation_pass": _round_optional(citation_pass),
                "expected_pages": expected_pages,
                "retrieved_pages": retrieved_pages,
                "expected_types": expected_types,
                "retrieved_types": retrieved_types,
                "issue": _issue(page_miss, type_miss, bbox_miss, answer_miss, citation_miss, expected_types, retrieved_types),
                "action": _action(mode, page_miss, type_miss, bbox_miss, answer_miss, citation_miss, expected_types),
            }
        )
    weak_cases.sort(
        key=lambda item: (
            sum(_weak_case_sort_metric(item.get(key)) for key in CORE_METRIC_KEYS),
            item["mode"],
        )
    )
    recommendations = _recommendations(
        weak_cases=weak_cases,
        mode_counts=mode_counts,
        page_miss_count=page_miss_count,
        type_miss_count=type_miss_count,
        bbox_miss_count=bbox_miss_count,
        answer_miss_count=answer_miss_count,
        citation_miss_count=citation_miss_count,
    )
    return {
        "weak_case_count": len(weak_cases),
        "page_miss_count": page_miss_count,
        "type_miss_count": type_miss_count,
        "bbox_miss_count": bbox_miss_count,
        "answer_miss_count": answer_miss_count,
        "citation_miss_count": citation_miss_count,
        "mode_counts": mode_counts,
        "weak_cases": weak_cases[:6],
        "recommendations": recommendations,
    }


def _issue(
    page_miss: bool,
    type_miss: bool,
    bbox_miss: bool,
    answer_miss: bool,
    citation_miss: bool,
    expected_types: list[Any],
    retrieved_types: list[Any],
) -> str:
    parts: list[str] = []
    if page_miss:
        parts.append("期望页码未完全召回")
    if type_miss:
        missing_types = sorted(str(item) for item in set(expected_types) - set(retrieved_types))
        parts.append("证据类型不足" + (f"：{', '.join(missing_types)}" if missing_types else ""))
    if bbox_miss:
        parts.append("结构化证据缺少 bbox 定位")
    if answer_miss:
        parts.append("答案缺少预期关键事实")
    if citation_miss:
        parts.append("引用自检未通过")
    return "；".join(parts) or "需要复核"


def _action(
    mode: str,
    page_miss: bool,
    type_miss: bool,
    bbox_miss: bool,
    answer_miss: bool,
    citation_miss: bool,
    expected_types: list[Any],
) -> str:
    structured = {"chart", "table", "formula", "figure"}
    expected_type_set = {str(item) for item in expected_types}
    if type_miss and mode == "text" and expected_type_set & structured:
        return "结构化题优先使用多模态模式，并保留纯文本作为对照基线。"
    if type_miss and mode == "summary":
        return "补强页面摘要到元素级 evidence 的映射，避免摘要覆盖但类型缺失。"
    if page_miss:
        return "增加页码、标题和图表编号关键词权重，扩大相邻页召回窗口。"
    if bbox_miss:
        return "补强结构化 evidence 的 bbox 规则或人工标注，用页面高亮验证定位闭环。"
    if answer_miss:
        return "补充可验证短答案模板或改进生成提示词，确保回答包含标准答案关键词。"
    if citation_miss:
        return "强化回答后处理，要求答案显式引用本次 top-k evidence ID 或页码。"
    if type_miss:
        return "扩充视觉 evidence 与 bbox 标注，重建索引后复测。"
    return "保留为失败案例，在报告中说明边界。"


def _recommendations(
    *,
    weak_cases: list[dict[str, Any]],
    mode_counts: dict[str, int],
    page_miss_count: int,
    type_miss_count: int,
    bbox_miss_count: int,
    answer_miss_count: int,
    citation_miss_count: int,
) -> list[str]:
    if not weak_cases:
        return ["当前评测集没有明显失败记录，下一步应扩大样本量和真实扫描/PPT 数据覆盖。"]
    recommendations: list[str] = []
    worst_mode = max(mode_counts.items(), key=lambda item: item[1])[0] if mode_counts else ""
    if worst_mode:
        recommendations.append(f"{MODE_LABELS.get(worst_mode, worst_mode)}弱项最多，报告中应把它作为对照基线解释。")
    if type_miss_count:
        recommendations.append("优先补强结构化 evidence 类型识别，尤其是图表、表格、公式到 bbox 的稳定映射。")
    if bbox_miss_count:
        recommendations.append("把 bbox 命中纳入回归标准，优先检查图表、表格、公式的页面高亮框。")
    if answer_miss_count:
        recommendations.append("补充人工或外部 gold 答案术语，并改进生成提示词，避免只召回证据但回答不落到结论。")
    if citation_miss_count:
        recommendations.append("把 citation audit 作为交付门禁，确保答案引用来自本次 top-k evidence。")
    if page_miss_count:
        recommendations.append("继续调优页码/标题/图号等元数据召回权重，降低跨页问题漏召回。")
    recommendations.append("把弱项问题加入下一轮回归评测集，避免优化只提升演示样例。")
    return recommendations[:4]


def _loads_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    try:
        loaded = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    return loaded if isinstance(loaded, list) else []


def _normalized_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for key in LIST_FIELD_KEYS:
            if key in item:
                item[key] = _loads_list(item.get(key))
        normalized.append(item)
    return normalized


def _safe_float(value: Any, *, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _round_optional(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _sort_metric(value: Any) -> float:
    parsed = _optional_float(value)
    return parsed if parsed is not None else -1.0


def _weak_case_sort_metric(value: Any) -> float:
    parsed = _optional_float(value)
    return parsed if parsed is not None else 1.0


def _delta_optional(value: Any, baseline: Any) -> float | None:
    parsed_value = _optional_float(value)
    parsed_baseline = _optional_float(baseline)
    if parsed_value is None or parsed_baseline is None:
        return None
    return round(parsed_value - parsed_baseline, 3)


def _available_deltas(metric_deltas: list[dict[str, Any]]) -> list[float]:
    return [
        parsed
        for item in metric_deltas
        if (parsed := _optional_float(item.get("delta"))) is not None
    ]


def _gate_status_label(status: str) -> str:
    if status == "passed":
        return "通过"
    if status == "unavailable":
        return "未计入"
    return "待补"


def _metric_cell(value: Any) -> str:
    parsed = _optional_float(value)
    return "-" if parsed is None else f"{parsed:.2f}"


def _signed_metric_cell(value: Any) -> str:
    parsed = _optional_float(value)
    return "-" if parsed is None else f"{parsed:+.2f}"
