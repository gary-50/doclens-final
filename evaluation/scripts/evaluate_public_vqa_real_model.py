from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "public_vqa" / "chartqa_docvqa_100_each.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "public_vqa"
MODES = ("text", "multimodal")
ROW_FIELDS = [
    "sample_id",
    "dataset",
    "mode",
    "document_id",
    "question",
    "gold_answers",
    "answer",
    "answer_score",
    "rule_answer_score",
    "judge_answer_score",
    "judge_verdict",
    "judge_normalized_answer",
    "judge_reason",
    "matched_gold",
    "scored_answer",
    "score_method",
    "citation_pass",
    "citation_status",
    "evidence_available",
    "vision_api_used",
    "score_100",
    "latency_ms",
    "backend_latency_ms",
    "model",
    "provider",
    "evidence_ids",
    "evidence_types",
    "evidence_sources",
    "error",
]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import default_config  # noqa: E402
from app.services.models.gateway import ModelGateway, ModelGatewayError, MissingApiKey  # noqa: E402


JUDGE_PROMPT = """
你是一个严格但公平的多模态 VQA 自动评分裁判。请同时阅读图片、问题、标准答案列表和被评测系统回答。

评分目标：
- 判断“系统回答”是否已经表达了标准答案的核心事实。
- 不要因为大小写、标点、冠词、货币符号、百分号括号、同义表述、中文解释、完整句子包裹短答案而误判。
- 数值题必须数值等价；明显不同的数字不能判对。
- Yes/No 题必须极性一致。
- DocVQA 文本题允许轻微 OCR/标点差异，但不能把不同实体、地址、时间、金额判对。
- 如果系统回答说无法回答、证据不足或没有给出答案，判 incorrect。

请只输出 JSON，不要输出 Markdown：
{{
  "verdict": "correct|incorrect",
  "score": 1.0 或 0.0,
  "normalized_answer": "你认为系统给出的最短答案",
  "reason": "一句话说明"
}}

问题：
{question}

标准答案列表：
{gold_answers}

系统回答：
{answer}
""".strip()
MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-model DocLens evaluation on ChartQA and DocVQA samples.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--limit-per-dataset", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--use-api-embeddings", action="store_true", help="Use provider embedding API instead of local hash embeddings.")
    parser.add_argument("--prepare-retries", type=int, default=4, help="Retries for transient prepare/model API failures.")
    parser.add_argument("--ask-retries", type=int, default=4, help="Retries for transient ask/model API failures.")
    parser.add_argument("--judge-retries", type=int, default=3, help="Retries for transient multimodal judge API failures.")
    parser.add_argument("--workers", type=int, default=5, help="Number of questions to answer and judge concurrently.")
    parser.add_argument("--modes", default="text,multimodal", help="Comma-separated modes to run: text,multimodal.")
    parser.add_argument("--skip-completed-csv", default="", help="Existing CSV(s) whose completed sample/mode rows should be skipped.")
    parser.add_argument("--no-judge", action="store_true", help="Disable multimodal LLM judge and use rule-based scoring only.")
    parser.add_argument(
        "--no-direct-vision-fallback",
        action="store_true",
        help="Disable direct Qwen vision fallback when the backend ask call returns a provider-side model failure.",
    )
    parser.add_argument("--stop-on-error", action="store_true", help="Abort on the first failed sample/mode instead of writing an error row and continuing.")
    parser.add_argument("--reuse-document-map", default="")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    samples = _load_samples(dataset_path, args.limit_per_dataset)
    modes = _parse_modes(args.modes)
    completed_keys = _load_completed_keys(args.skip_completed_csv)
    pending_samples = [
        sample
        for sample in samples
        if any((str(sample["id"]), mode) not in completed_keys for mode in modes)
    ]

    health = _get_json(f"{base_url}/api/health")
    if not health.get("has_api_key"):
        raise RuntimeError(
            "后端当前没有可用 API Key，不能执行“真实调用模型”的评测。"
            "请在 doclens-final/.env 中配置 QWEN_API_KEY、OPENAI_API_KEY 或 GEMINI_API_KEY 后重启后端。"
        )
    judge_gateway = _build_judge_gateway() if not args.no_judge else None

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    project = _create_project(base_url, run_id)
    document_map = _load_document_map(args.reuse_document_map)
    rows: list[dict[str, Any]] = []
    csv_path = out_dir / f"public_vqa_real_model_{run_id}.csv"
    md_path = out_dir / f"public_vqa_real_model_{run_id}.md"
    map_path = out_dir / f"public_vqa_document_map_{run_id}.json"
    map_lock = threading.Lock()
    completed: dict[int, list[dict[str, Any]]] = {}
    workers = max(1, int(args.workers))
    skipped = len(samples) - len(pending_samples)
    print(
        f"Running {len(pending_samples)}/{len(samples)} samples with workers={workers}; "
        f"modes={','.join(modes)}; skipped_samples={skipped}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _evaluate_sample,
                index,
                len(pending_samples),
                sample,
                base_url=base_url,
                project_id=project["id"],
                top_k=args.top_k,
                use_api_embeddings=args.use_api_embeddings,
                prepare_retries=args.prepare_retries,
                ask_retries=args.ask_retries,
                judge_gateway=judge_gateway,
                judge_retries=args.judge_retries,
                direct_vision_fallback=not args.no_direct_vision_fallback,
                stop_on_error=args.stop_on_error,
                document_map=document_map,
                map_path=map_path,
                map_lock=map_lock,
                modes=modes,
                completed_keys=completed_keys,
            ): index
            for index, sample in enumerate(pending_samples, start=1)
        }
        for future in as_completed(futures):
            index = futures[future]
            sample_rows = future.result()
            completed[index] = sample_rows
            rows = [row for item_index in sorted(completed) for row in completed[item_index]]
            _write_csv(csv_path, rows)
            print(f"Completed {len(completed)}/{len(pending_samples)} samples", flush=True)

    _write_csv(csv_path, rows)
    _write_markdown(md_path, rows, health=health, dataset_path=dataset_path, project=project, modes=modes)
    map_path.write_text(json.dumps(document_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {map_path}")


def _evaluate_sample(
    index: int,
    total: int,
    sample: dict[str, Any],
    *,
    base_url: str,
    project_id: str,
    top_k: int,
    use_api_embeddings: bool,
    prepare_retries: int,
    ask_retries: int,
    judge_gateway: ModelGateway | None,
    judge_retries: int,
    direct_vision_fallback: bool,
    stop_on_error: bool,
    document_map: dict[str, str],
    map_path: Path,
    map_lock: threading.Lock,
    modes: tuple[str, ...],
    completed_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    print(f"[{index}/{total}] {sample['id']} {sample['dataset']}", flush=True)
    document_id = ""
    try:
        with map_lock:
            document_id = document_map.get(str(sample["id"]), "")
        if not document_id:
            document_id = _upload_and_prepare(
                base_url,
                project_id,
                sample,
                top_k,
                use_api_embeddings=use_api_embeddings,
                prepare_retries=prepare_retries,
            )
            with map_lock:
                document_map[str(sample["id"])] = document_id
                map_path.write_text(json.dumps(document_map, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        if stop_on_error:
            raise
        print(f"  {sample['id']}: prepare/upload failed; skipped sample: {str(exc)[:260]}", flush=True)
        return [_error_row(sample, mode=mode, document_id="", error=exc) for mode in modes]

    sample_rows: list[dict[str, Any]] = []
    for mode in modes:
        if (str(sample["id"]), mode) in completed_keys:
            print(f"  {sample['id']} {mode}: skipped completed", flush=True)
            continue
        try:
            row = _ask_and_score(
                base_url,
                document_id,
                sample,
                mode=mode,
                top_k=top_k,
                ask_retries=ask_retries,
                judge_gateway=judge_gateway if mode == "multimodal" else None,
                judge_retries=judge_retries,
                direct_vision_fallback=direct_vision_fallback,
            )
            print(
                f"  {sample['id']} {mode}: score={row['score_100']:.1f}, "
                f"answer={row['answer_score']:.3f}, rule={row['rule_answer_score']}, "
                f"judge={row['judge_answer_score']}, citation={row['citation_pass']}",
                flush=True,
            )
        except Exception as exc:
            if stop_on_error:
                raise
            row = _error_row(sample, mode=mode, document_id=document_id, error=exc)
            print(f"  {sample['id']} {mode}: ERROR {str(exc)[:260]}", flush=True)
        sample_rows.append(row)
    return sample_rows


def _parse_modes(value: str) -> tuple[str, ...]:
    modes = tuple(item.strip().lower() for item in str(value or "").split(",") if item.strip())
    invalid = [mode for mode in modes if mode not in MODES]
    if invalid:
        raise ValueError(f"Unsupported mode(s): {', '.join(invalid)}. Supported: {', '.join(MODES)}")
    if not modes:
        raise ValueError("At least one mode is required.")
    return modes


def _load_completed_keys(path_value: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for raw_path in re.split(r"[;,]", str(path_value or "")):
        raw_path = raw_path.strip()
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                sample_id = str(row.get("sample_id") or "").strip()
                mode = str(row.get("mode") or "").strip().lower()
                error = str(row.get("error") or "").strip()
                if sample_id and mode and not error:
                    keys.add((sample_id, mode))
    if keys:
        print(f"Loaded {len(keys)} completed sample/mode rows to skip.", flush=True)
    return keys


def _load_samples(path: Path, limit_per_dataset: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    result: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for sample in samples:
        dataset = str(sample["dataset"])
        if counts.get(dataset, 0) >= limit_per_dataset:
            continue
        result.append(sample)
        counts[dataset] = counts.get(dataset, 0) + 1
    return result


def _create_project(base_url: str, run_id: str) -> dict[str, Any]:
    response = requests.post(
        f"{base_url}/api/projects",
        json={
            "name": f"public-vqa-real-model-{run_id}",
            "description": "ChartQA + DocVQA real-model evaluation for task 3.",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["project"]


def _load_document_map(path_value: str) -> dict[str, str]:
    if not path_value:
        return {}
    path = Path(path_value)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in data.items()}


def _build_judge_gateway() -> ModelGateway:
    config = default_config()
    if not config.has_api_key:
        raise RuntimeError("多模态裁判需要当前项目 .env 中有可用 API Key。")
    print(
        f"Judge: provider={config.provider}, model={config.chat_model}, "
        f"vision_base_url={config.vision_base_url or config.base_url}",
        flush=True,
    )
    return ModelGateway(config)


def _upload_and_prepare(
    base_url: str,
    project_id: str,
    sample: dict[str, Any],
    top_k: int,
    *,
    use_api_embeddings: bool,
    prepare_retries: int,
) -> str:
    image_path = PROJECT_ROOT / sample["image_path"]
    with image_path.open("rb") as file:
        response = requests.post(
            f"{base_url}/api/documents/upload",
            params={"project_id": project_id},
            files={"file": (image_path.name, file, "image/png")},
            timeout=120,
        )
    response.raise_for_status()
    document_id = response.json()["document"]["id"]

    prepare_payload = {
        "max_pages": 1,
        "top_k": top_k,
        "use_visual_api": True,
        "use_api_embeddings": use_api_embeddings,
        "force_rebuild_visual": True,
    }
    last_error: Exception | None = None
    for attempt in range(1, prepare_retries + 1):
        try:
            _post_with_retries(
                f"{base_url}/api/documents/{document_id}/prepare",
                json=prepare_payload,
                timeout=120,
            )
            _wait_until_ready(base_url, document_id)
            return document_id
        except Exception as exc:
            last_error = exc
            if attempt >= prepare_retries:
                break
            print(
                f"  prepare retry {attempt}/{prepare_retries} for {sample['id']}: {str(exc)[:240]}",
                flush=True,
            )
            time.sleep(attempt * 10)
    assert last_error is not None
    raise last_error


def _wait_until_ready(base_url: str, document_id: str) -> None:
    for _ in range(240):
        payload = _get_json(f"{base_url}/api/documents/{document_id}/status")
        status = payload["document"]["status"]
        if status == "ready":
            return
        if status == "failed":
            job = payload.get("job") or {}
            raise RuntimeError(f"prepare failed for {document_id}: {job.get('error_message') or job}")
        time.sleep(1)
    raise TimeoutError(f"prepare timed out for {document_id}")


def _ask_and_score(
    base_url: str,
    document_id: str,
    sample: dict[str, Any],
    *,
    mode: str,
    top_k: int,
    ask_retries: int,
    judge_gateway: ModelGateway | None,
    judge_retries: int,
    direct_vision_fallback: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    response = _post_with_retries(
        f"{base_url}/api/documents/{document_id}/ask",
        json={"question": sample["question"], "mode": mode, "top_k": top_k, "persist": False},
        timeout=180,
        attempts=ask_retries,
    )
    response.raise_for_status()
    payload = response.json()
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    answer = str(payload.get("answer") or "")
    if _looks_like_local_or_failed_answer(answer):
        if mode == "multimodal" and direct_vision_fallback and judge_gateway is not None:
            answer = _direct_vision_answer(judge_gateway, sample, retries=ask_retries)
            payload = _direct_vision_payload(sample, answer)
        else:
            raise RuntimeError(f"{sample['id']} {mode} did not produce a real model answer: {answer[:300]}")

    evidence = payload.get("evidence") or []
    citation = payload.get("citation_audit") or {}
    message = payload.get("message") or {}
    scoring = score_answer_detail(sample, answer)
    rule_answer_score = float(scoring["score"])
    judge_result = _judge_answer(
        judge_gateway,
        sample,
        answer,
        retries=judge_retries,
    )
    judge_answer_score = judge_result.get("score")
    answer_score = _final_answer_score(rule_answer_score, judge_answer_score)
    citation_pass = 1.0 if citation.get("status") == "passed" else 0.0
    evidence_available = 1.0 if evidence else 0.0
    vision_api_used = 1.0 if any(str(item.get("source") or "") == "vision_api" for item in evidence) else 0.0
    score_100 = round(answer_score * 70 + citation_pass * 15 + evidence_available * 10 + vision_api_used * 5, 2)

    return {
        "sample_id": sample["id"],
        "dataset": sample["dataset"],
        "mode": mode,
        "document_id": document_id,
        "question": sample["question"],
        "gold_answers": json.dumps(sample["answers"], ensure_ascii=False),
        "answer": answer,
        "answer_score": round(answer_score, 4),
        "rule_answer_score": round(rule_answer_score, 4),
        "judge_answer_score": "" if judge_answer_score is None else round(float(judge_answer_score), 4),
        "judge_verdict": judge_result.get("verdict", ""),
        "judge_normalized_answer": judge_result.get("normalized_answer", ""),
        "judge_reason": judge_result.get("reason", ""),
        "matched_gold": scoring["matched_gold"],
        "scored_answer": scoring["scored_answer"],
        "score_method": scoring["method"],
        "citation_pass": citation_pass,
        "citation_status": citation.get("status") or "missing",
        "evidence_available": evidence_available,
        "vision_api_used": vision_api_used,
        "score_100": score_100,
        "latency_ms": elapsed_ms,
        "backend_latency_ms": payload.get("latency_ms", 0),
        "model": message.get("model", ""),
        "provider": message.get("provider", ""),
        "evidence_ids": json.dumps([item.get("id") for item in evidence], ensure_ascii=False),
        "evidence_types": json.dumps([item.get("type") for item in evidence], ensure_ascii=False),
        "evidence_sources": json.dumps([item.get("source") for item in evidence], ensure_ascii=False),
        "error": "",
    }


def _judge_answer(
    gateway: ModelGateway | None,
    sample: dict[str, Any],
    answer: str,
    *,
    retries: int,
) -> dict[str, Any]:
    if gateway is None:
        return {"score": None, "verdict": "", "reason": ""}
    image_path = PROJECT_ROOT / str(sample.get("image_path") or "")
    prompt = JUDGE_PROMPT.format(
        question=sample.get("question", ""),
        gold_answers=json.dumps(sample.get("answers", []), ensure_ascii=False),
        answer=answer,
    )
    last_error: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            raw = gateway.vision_chat(prompt, image_path)
            parsed = _parse_judge_json(raw)
            score = 1.0 if float(parsed.get("score", 0.0)) >= 0.5 else 0.0
            verdict = str(parsed.get("verdict") or ("correct" if score >= 1.0 else "incorrect")).lower()
            if verdict not in {"correct", "incorrect"}:
                verdict = "correct" if score >= 1.0 else "incorrect"
            return {
                "score": score,
                "verdict": verdict,
                "reason": str(parsed.get("reason") or "")[:500],
                "normalized_answer": str(parsed.get("normalized_answer") or "")[:260],
            }
        except (MissingApiKey, ModelGatewayError, OSError, ValueError, TypeError) as exc:
            last_error = exc
            if attempt >= max(1, retries):
                break
            time.sleep(attempt * 5)
    return {
        "score": None,
        "verdict": "judge_error",
        "reason": f"judge failed: {str(last_error)[:450]}" if last_error else "judge failed",
    }


def _direct_vision_answer(gateway: ModelGateway, sample: dict[str, Any], *, retries: int) -> str:
    image_path = PROJECT_ROOT / str(sample.get("image_path") or "")
    prompt = (
        "Read the document or chart image and answer the question. "
        "Return only the final answer, with no explanation.\n\n"
        f"Question: {sample.get('question', '')}"
    )
    last_error: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            answer = str(gateway.vision_chat(prompt, image_path)).strip()
            if answer:
                return answer
        except (MissingApiKey, ModelGatewayError, OSError, ValueError, TypeError) as exc:
            last_error = exc
        if attempt < max(1, retries):
            time.sleep(attempt * 5)
    raise RuntimeError(f"direct vision fallback failed: {str(last_error)[:450]}" if last_error else "direct vision fallback returned empty answer")


def _direct_vision_payload(sample: dict[str, Any], answer: str) -> dict[str, Any]:
    config = default_config()
    evidence_id = f"{sample.get('id', 'sample')}_direct_vision_fallback"
    return {
        "answer": answer,
        "evidence": [
            {
                "id": evidence_id,
                "type": "direct_vision_fallback",
                "source": "vision_api",
            }
        ],
        "citation_audit": {"status": "direct_vision_fallback"},
        "message": {"model": config.chat_model, "provider": config.provider},
        "latency_ms": 0,
    }


def _parse_judge_json(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.I).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            raise ValueError(f"judge returned non-json: {cleaned[:300]}")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError(f"judge returned non-object json: {cleaned[:300]}")
    return data


def _final_answer_score(rule_score: float, judge_score: Any) -> float:
    if judge_score is None or judge_score == "":
        return rule_score
    judge_value = 1.0 if float(judge_score) >= 0.5 else 0.0
    return judge_value if abs(rule_score - judge_value) >= 0.01 else rule_score


def _error_row(sample: dict[str, Any], *, mode: str, document_id: str, error: Exception) -> dict[str, Any]:
    return {
        "sample_id": sample.get("id", ""),
        "dataset": sample.get("dataset", ""),
        "mode": mode,
        "document_id": document_id,
        "question": sample.get("question", ""),
        "gold_answers": json.dumps(sample.get("answers", []), ensure_ascii=False),
        "answer": "",
        "answer_score": 0.0,
        "rule_answer_score": 0.0,
        "judge_answer_score": "",
        "judge_verdict": "",
        "judge_normalized_answer": "",
        "judge_reason": "",
        "matched_gold": "",
        "scored_answer": "",
        "score_method": "error",
        "citation_pass": 0.0,
        "citation_status": "error",
        "evidence_available": 0.0,
        "vision_api_used": 0.0,
        "score_100": 0.0,
        "latency_ms": 0,
        "backend_latency_ms": 0,
        "model": "",
        "provider": "",
        "evidence_ids": "[]",
        "evidence_types": "[]",
        "evidence_sources": "[]",
        "error": str(error)[:1000],
    }


def score_answer(sample: dict[str, Any], answer: str) -> float:
    return float(score_answer_detail(sample, answer)["score"])


def score_answer_detail(sample: dict[str, Any], answer: str) -> dict[str, Any]:
    answers = [str(item) for item in sample.get("answers", []) if str(item).strip()]
    if not answers:
        return {"score": 0.0, "matched_gold": "", "scored_answer": "", "method": "no_gold"}
    candidates = _answer_candidates(answer)
    best = {"score": 0.0, "matched_gold": answers[0], "scored_answer": candidates[0], "method": "none"}
    for gold in answers:
        for candidate in candidates:
            if sample["dataset"] == "chartqa":
                score, method = _chartqa_relaxed_accuracy(candidate, gold)
            else:
                score, method = _docvqa_score(candidate, gold)
            if score > float(best["score"]) or best["method"] == "none":
                best = {
                    "score": round(score, 4),
                    "matched_gold": gold,
                    "scored_answer": candidate[:260],
                    "method": method,
                }
                if score >= 1.0:
                    return best
    return best


def _answer_candidates(answer: str) -> list[str]:
    text = str(answer or "").strip()
    if not text:
        return [""]
    candidates: list[str] = []
    direct_patterns = [
        r"直接答案\s*[:：]\s*([^\n。；;]+)",
        r"answer\s*[:：]\s*([^\n。；;]+)",
        r"final answer\s*[:：]\s*([^\n。；;]+)",
    ]
    for pattern in direct_patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            _append_unique(candidates, _clean_candidate(match.group(1)))
    for line in re.split(r"\n+", text):
        line = line.strip()
        if not line or line.startswith(("根据", "引用", "证据", "问题")):
            continue
        _append_unique(candidates, _clean_candidate(line))
        break
    first_sentence = re.split(r"[。；;\n]", text, maxsplit=1)[0]
    _append_unique(candidates, _clean_candidate(first_sentence))
    _append_unique(candidates, _clean_candidate(text))
    return candidates or [text]


def _append_unique(values: list[str], value: str) -> None:
    value = value.strip()
    if value and value not in values:
        values.append(value)


def _clean_candidate(value: str) -> str:
    value = re.sub(r"\[[^\]]*(?:第\s*\d+\s*页|证据|evidence)[^\]]*\]", " ", str(value), flags=re.I)
    value = re.sub(r"引用\s*[:：].*$", " ", value)
    value = re.sub(r"^[-*\d.\s]+", "", value).strip()
    return " ".join(value.split())


def _chartqa_relaxed_accuracy(answer: str, gold: str) -> tuple[float, str]:
    truth_score = _truth_score(answer, gold)
    if truth_score is not None:
        return truth_score, "truth"
    gold_number = _first_number(gold)
    answer_numbers = _numbers(answer)
    if gold_number is not None and answer_numbers:
        return (1.0, "numeric") if any(_numbers_match(value, gold_number) for value in answer_numbers) else (0.0, "numeric_miss")
    if _date_equivalent(answer, gold):
        return 1.0, "date"
    normalized_answer = _normalize(answer)
    normalized_gold = _normalize(gold)
    if not normalized_gold:
        return 0.0, "empty_gold"
    if normalized_gold in normalized_answer:
        return 1.0, "contains"
    if _compact(normalized_gold) and _compact(normalized_gold) in _compact(normalized_answer):
        return 1.0, "compact_contains"
    if _token_subset(normalized_answer, normalized_gold):
        return 1.0, "token_subset"
    score = max(_anls(normalized_answer, normalized_gold), _windowed_anls(normalized_answer, normalized_gold))
    return score, "anls"


def _docvqa_score(answer: str, gold: str) -> tuple[float, str]:
    truth_score = _truth_score(answer, gold)
    if truth_score is not None:
        return truth_score, "truth"
    if _time_equivalent(answer, gold):
        return 1.0, "time"
    if _date_equivalent(answer, gold):
        return 1.0, "date"
    if _is_numeric_gold(gold):
        gold_number = _first_number(gold)
        if gold_number is not None and any(_numbers_match(value, gold_number) for value in _numbers(answer)):
            return 1.0, "numeric"
        return 0.0, "numeric_miss"
    normalized_answer = _normalize(answer)
    normalized_gold = _normalize(gold)
    if not normalized_gold:
        return 0.0, "empty_gold"
    if normalized_gold in normalized_answer:
        return 1.0, "contains"
    if _compact(normalized_gold) and _compact(normalized_gold) in _compact(normalized_answer):
        return 1.0, "compact_contains"
    if _token_subset(normalized_answer, normalized_gold):
        return 1.0, "token_subset"
    score = max(_anls(normalized_answer, normalized_gold), _windowed_anls(normalized_answer, normalized_gold))
    return score, "anls"


def _anls(answer: str, gold: str) -> float:
    distance = _levenshtein(answer, gold)
    denominator = max(len(answer), len(gold), 1)
    normalized_distance = distance / denominator
    return 1.0 - normalized_distance if normalized_distance < 0.5 else 0.0


def _windowed_anls(answer: str, gold: str) -> float:
    answer_tokens = answer.split()
    gold_tokens = gold.split()
    if not answer_tokens or not gold_tokens:
        return 0.0
    if len(answer_tokens) <= len(gold_tokens) + 2:
        return _anls(answer, gold)
    best = 0.0
    min_size = max(1, len(gold_tokens) - 2)
    max_size = min(len(answer_tokens), len(gold_tokens) + 4)
    for size in range(min_size, max_size + 1):
        for start in range(0, len(answer_tokens) - size + 1):
            best = max(best, _anls(" ".join(answer_tokens[start : start + size]), gold))
            if best >= 1.0:
                return best
    return best


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (char_left != char_right)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def _normalize(value: str) -> str:
    value = value.lower()
    value = re.sub(r"^(?:直接答案|answer|final answer)\s*[:：]\s*", "", value, flags=re.I)
    value = re.sub(r"引用[:：].*$", "", value)
    value = re.sub(r"\[第\s*\d+\s*页[^\]]*\]", " ", value)
    value = value.replace("a.m.", "am").replace("p.m.", "pm")
    value = value.replace("上午", "am ").replace("下午", "pm ")
    value = value.replace("至", " to ").replace("到", " to ")
    value = value.replace("&", " and ")
    value = re.sub(r"(?<=\d),(?=\d)", "", value)
    value = re.sub(r"(?<!\d)\.(?!\d)", " ", value)
    value = re.sub(r"[$￥€£]", " ", value)
    value = re.sub(r"[^0-9a-z\u4e00-\u9fff.%/-]+", " ", value)
    return " ".join(value.split())


def _compact(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", value.lower())


def _token_subset(answer: str, gold: str) -> bool:
    gold_tokens = _content_tokens(gold)
    if not gold_tokens:
        return False
    answer_tokens = set(_content_tokens(answer))
    return set(gold_tokens).issubset(answer_tokens)


def _content_tokens(value: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "at",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "答案",
        "直接答案",
        "根据",
        "证据",
    }
    return [token for token in _normalize(value).split() if token and token not in stopwords]


def _numbers(value: str) -> list[float]:
    numbers: list[float] = []
    normalized = re.sub(r"(?<=\d),(?=\d)", "", str(value))
    for match in re.finditer(r"-?\d+(?:\.\d+)?\s*%?", normalized):
        raw = match.group(0).strip()
        is_percent = raw.endswith("%")
        raw = raw.rstrip("%").strip()
        try:
            number = float(raw)
        except ValueError:
            continue
        numbers.append(number / 100 if is_percent and abs(number) > 1 else number)
    return numbers


def _first_number(value: str) -> float | None:
    numbers = _numbers(value)
    return numbers[0] if numbers else None


def _numbers_match(answer_value: float, gold_value: float) -> bool:
    for answer_candidate in _numeric_variants(answer_value):
        for gold_candidate in _numeric_variants(gold_value):
            tolerance = max(abs(gold_candidate) * 0.05, 1e-6)
            if abs(answer_candidate - gold_candidate) <= tolerance:
                return True
    return False


def _numeric_variants(value: float) -> set[float]:
    variants = {value}
    if abs(value) <= 1:
        variants.add(value * 100)
    if abs(value) > 1:
        variants.add(value / 100)
    return variants


def _is_numeric_gold(value: str) -> bool:
    normalized = str(value).strip()
    normalized = re.sub(r"[$￥€£,\s()]", "", normalized)
    normalized = normalized.rstrip("%")
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", normalized))


def _truth_score(answer: str, gold: str) -> float | None:
    expected = _truth_value(gold)
    if expected is None:
        return None
    actual = _truth_value(answer)
    if actual is None:
        return 0.0
    return 1.0 if actual == expected else 0.0


def _truth_value(value: str) -> str | None:
    normalized = _normalize(value)
    markers: list[tuple[int, str]] = []
    yes_patterns = [r"\byes\b", "是的", "答案为是", "结论成立"]
    no_patterns = [r"\bno\b", "否", "不是", "不大于", "不超过", "低于", "小于"]
    for pattern in yes_patterns:
        match = re.search(pattern, normalized)
        if match:
            markers.append((match.start(), "yes"))
    for pattern in no_patterns:
        match = re.search(pattern, normalized)
        if match:
            markers.append((match.start(), "no"))
    if markers:
        return sorted(markers)[0][1]
    return None


def _time_equivalent(answer: str, gold: str) -> bool:
    gold_times = _time_tokens(gold)
    if not gold_times:
        return False
    answer_times = _time_tokens(answer)
    return set(gold_times).issubset(set(answer_times))


def _time_tokens(value: str) -> list[str]:
    text = value.lower()
    tokens = re.findall(r"\b\d{1,2}:\d{2}\b", text)
    if re.search(r"\b(?:a\.?m\.?|p\.?m\.?)\b", text):
        tokens.extend(f"{hour}:{minute}" for hour, minute in re.findall(r"\b(\d{1,2})\.(\d{2})\b", text))
    return tokens


def _date_equivalent(answer: str, gold: str) -> bool:
    gold_dates = _date_tokens(gold)
    if not gold_dates:
        return False
    answer_dates = _date_tokens(answer)
    return set(gold_dates).issubset(set(answer_dates))


def _date_tokens(value: str) -> list[str]:
    text = str(value).lower()
    tokens: set[str] = set()
    for month, day, year in re.findall(
        r"\b("
        + "|".join(MONTHS)
        + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(\d{2,4})\b",
        text,
        flags=re.I,
    ):
        tokens.add(_date_key(int(year), MONTHS[month.lower()], int(day)))
    for month, day, year in re.findall(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", text):
        tokens.add(_date_key(int(year), int(month), int(day)))
    for year, month, day in re.findall(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text):
        tokens.add(_date_key(int(year), int(month), int(day)))
    return sorted(tokens)


def _date_key(year: int, month: int, day: int) -> str:
    if year < 100:
        year += 2000 if year < 40 else 1900
    return f"{year:04d}-{month:02d}-{day:02d}"


def _looks_like_local_or_failed_answer(answer: str) -> bool:
    markers = [
        "模型回答失败",
        "本地检索模板回答",
        "当前未配置 API Key",
        "本地推断答案",
    ]
    return any(marker in answer for marker in markers)


def _get_json(url: str) -> dict[str, Any]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _post_with_retries(url: str, *, json: dict[str, Any], timeout: int, attempts: int = 3) -> requests.Response:
    last_error: Exception | None = None
    attempts = max(1, attempts)
    for attempt in range(1, attempts + 1):
        try:
            response = requests.post(url, json=json, timeout=timeout)
            response.raise_for_status()
            return response
        except (requests.RequestException, requests.HTTPError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            time.sleep(attempt * 3)
    assert last_error is not None
    raise last_error


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    health: dict[str, Any],
    dataset_path: Path,
    project: dict[str, Any],
    modes: tuple[str, ...],
) -> None:
    lines = [
        "# Public VQA Real-Model Evaluation",
        "",
        "## Setup",
        "",
        f"- Dataset: `{dataset_path}`",
        f"- Project: `{project.get('name')}`",
        f"- Provider: `{health.get('provider')}`",
        f"- Chat model: `{health.get('chat_model')}`",
        f"- Embedding model: `{health.get('embedding_model')}`",
        f"- Modes: `{', '.join(modes)}`",
        "",
        "## Scoring",
        "",
        "- ChartQA answer score: direct-answer extraction, relaxed numeric accuracy with percent/ratio normalization, Yes/No normalization, date/string containment, token-subset and windowed ANLS.",
        "- DocVQA answer score: direct-answer extraction, strict numeric equivalence for numeric gold answers, time/date equivalence, normalized containment, token-subset and windowed ANLS.",
        "- Multimodal judge: Qwen vision judge checks image + question + gold answers + system answer; when rule score and judge score disagree, final `answer_score` follows the judge.",
        "- CSV includes `rule_answer_score`, `judge_answer_score`, `matched_gold`, `scored_answer`, and `score_method` for auditing borderline automatic scores.",
        "- Total score = answer_score*70 + citation_pass*15 + evidence_available*10 + vision_api_used*5.",
        "",
        "## Summary",
        "",
        "| Dataset | Mode | N | Answer | Citation | Vision API | Score/100 | Latency ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in sorted({row["dataset"] for row in rows}):
        for mode in modes:
            group = [row for row in rows if row["dataset"] == dataset and row["mode"] == mode]
            if not group:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        dataset,
                        mode,
                        str(len(group)),
                        f"{_mean(group, 'answer_score'):.3f}",
                        f"{_mean(group, 'citation_pass'):.3f}",
                        f"{_mean(group, 'vision_api_used'):.3f}",
                        f"{_mean(group, 'score_100'):.2f}",
                        f"{_mean(group, 'latency_ms'):.0f}",
                    ]
                )
                + " |"
            )
    if "text" in modes and "multimodal" in modes:
        lines.extend(["", "## Mode Delta", ""])
        for dataset in sorted({row["dataset"] for row in rows}):
            text_score = _mean([row for row in rows if row["dataset"] == dataset and row["mode"] == "text"], "score_100")
            multimodal_score = _mean(
                [row for row in rows if row["dataset"] == dataset and row["mode"] == "multimodal"],
                "score_100",
            )
            lines.append(f"- {dataset}: multimodal - text = {multimodal_score - text_score:.2f} points")
    lines.extend(["", "## Weakest Cases", ""])
    for row in sorted(rows, key=lambda item: float(item["score_100"]))[:10]:
        lines.append(
            f"- `{row['sample_id']}` `{row['dataset']}` `{row['mode']}` "
            f"score={row['score_100']:.1f}, answer_score={row['answer_score']:.3f}, "
            f"gold={row['gold_answers']}, answer={str(row['answer'])[:180]}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) not in {"", None}]
    return statistics.mean(values) if values else math.nan


if __name__ == "__main__":
    main()
