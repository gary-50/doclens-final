from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import requests

from app.core.config import CACHE_DIR, RuntimeConfig
from app.core.jsonio import write_json_atomic


class ModelGatewayError(RuntimeError):
    pass


class MissingApiKey(ModelGatewayError):
    pass


class ModelGateway:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.cache_dir = CACHE_DIR / "model_cache" / config.normalized_provider
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def embedding_provider(self) -> str:
        if self.config.use_api_embeddings and self.config.has_api_key:
            return self.config.normalized_provider
        return "local-hash"

    @property
    def embedding_model(self) -> str:
        if self.config.use_api_embeddings and self.config.has_api_key:
            return self.config.embedding_model
        return "hashing-256"

    def chat(self, prompt: str) -> str:
        self._require_api_key("聊天/问答")
        chat_base_url = self._chat_base_url()
        cache_key = self._cache_key("chat", self.config.chat_model, chat_base_url, prompt)
        cached = self._read_cache(cache_key)
        if cached:
            return str(cached["text"])
        if self.config.normalized_provider == "gemini":
            text = self._gemini_generate(prompt, base_url=chat_base_url, usage="聊天/问答")
        else:
            text = self._openai_compatible_chat(prompt, base_url=chat_base_url)
        self._write_cache(cache_key, {"text": text})
        return text

    def vision_chat(self, prompt: str, image_path: str | Path, force_refresh: bool = False) -> str:
        self._require_api_key("视觉理解")
        image_path = Path(image_path)
        image_bytes, mime_type = _read_vision_image(image_path)
        vision_base_url = self._vision_base_url()
        cache_key = self._cache_key("vision", self.config.chat_model, vision_base_url, prompt, image_bytes)
        if not force_refresh:
            cached = self._read_cache(cache_key)
            if cached:
                return str(cached["text"])
        if self.config.normalized_provider == "gemini":
            text = self._gemini_generate(
                prompt,
                image_bytes,
                mime_type=mime_type,
                base_url=vision_base_url,
                usage="视觉理解",
            )
        else:
            text = self._openai_compatible_chat(prompt, image_bytes, mime_type=mime_type, base_url=vision_base_url)
        self._write_cache(cache_key, {"text": text})
        return text

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_inputs([{"text": text} for text in texts])

    def embed_inputs(self, inputs: list[dict[str, str]]) -> list[list[float]]:
        texts = [str(item.get("text") or "") for item in inputs]
        if not texts:
            return []
        if not self.config.use_api_embeddings or not self.config.has_api_key:
            return [_hash_embedding(text) for text in texts]

        vectors: list[list[float]] = []
        missing: list[tuple[int, str, dict[str, str]] | tuple[int, str, str]] = []
        embedding_base_url = self._embedding_base_url()
        native_dashscope = self._uses_dashscope_multimodal_embedding(embedding_base_url)
        for index, item in enumerate(inputs):
            text = texts[index]
            image_bytes, _ = self._embedding_image_bytes(item) if native_dashscope else (b"", "")
            cache_key = self._cache_key("embedding", self.config.embedding_model, embedding_base_url, text, image_bytes)
            cached = self._read_cache(cache_key)
            if cached:
                vectors.append(cached["vector"])
            else:
                vectors.append([])
                missing.append((index, cache_key, item if native_dashscope else text))
        if not missing:
            return vectors

        if native_dashscope:
            fetch_single = self._dashscope_multimodal_embedding
        elif self.config.normalized_provider == "gemini":
            fetch_single = self._gemini_embedding
        elif self._uses_modelscope_inference(embedding_base_url):
            fetch_single = self._openai_compatible_embedding
        else:
            fetch_single = None

        if fetch_single is not None:
            # 逐条请求并立即写缓存，中途失败时已获取的向量不会丢失。
            for index, cache_key, item in missing:
                vector = fetch_single(item)  # type: ignore[arg-type]
                vectors[index] = vector
                self._write_cache(cache_key, {"vector": vector})
        else:
            new_vectors = self._openai_compatible_embeddings([item[2] for item in missing])
            for (index, cache_key, _), vector in zip(missing, new_vectors, strict=True):
                vectors[index] = vector
                self._write_cache(cache_key, {"vector": vector})
        return vectors

    def _require_api_key(self, usage: str) -> None:
        if not self.config.has_api_key:
            raise MissingApiKey(f"当前提供商 {self.config.provider} 缺少 {usage} API Key。")

    def _openai_compatible_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

    def _chat_base_url(self) -> str:
        return self._normalize_base_url(self.config.base_url, "聊天/问答")

    def _vision_base_url(self) -> str:
        return self._normalize_base_url(self.config.vision_base_url or self.config.base_url, "视觉理解")

    def _embedding_base_url(self) -> str:
        return self._normalize_base_url(self.config.embedding_base_url or self.config.base_url, "RAG/Embedding")

    def _normalize_base_url(self, value: str, usage: str) -> str:
        if not value:
            raise ModelGatewayError(f"当前提供商 {self.config.provider} 缺少 {usage} API Base URL。")
        return value.rstrip("/")

    def _uses_modelscope_inference(self, base_url: str) -> bool:
        return "api-inference.modelscope.cn" in base_url.lower()

    def _uses_dashscope_multimodal_embedding(self, base_url: str) -> bool:
        lowered = base_url.lower()
        return "dashscope.aliyuncs.com" in lowered and "multimodal-embedding" in lowered

    def _openai_compatible_chat(
        self,
        prompt: str,
        image_bytes: bytes | None = None,
        *,
        mime_type: str = "image/jpeg",
        base_url: str,
    ) -> str:
        content: str | list[dict[str, Any]]
        if image_bytes:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            ]
        else:
            content = prompt
        payload = {
            "model": self.config.chat_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
            "max_tokens": 1600,
        }
        if self._uses_modelscope_inference(base_url):
            return self._modelscope_stream_chat(payload, has_image=bool(image_bytes), base_url=base_url)
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=self._openai_compatible_headers(),
                json=payload,
                timeout=120,
            )
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise ModelGatewayError(f"Chat API 返回非 JSON 响应：{response.text[:500]}") from exc
        return _parse_openai_chat(data, has_image=bool(image_bytes))

    def _modelscope_stream_chat(self, payload: dict[str, Any], has_image: bool, *, base_url: str) -> str:
        payload = {**payload, "stream": True}
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=self._openai_compatible_headers(),
                json=payload,
                timeout=120,
                stream=True,
            )
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        return _parse_openai_chat_stream(response, has_image=has_image)

    def _openai_compatible_embeddings(self, texts: list[str]) -> list[list[float]]:
        data = self._post_openai_embeddings(texts)
        try:
            return _parse_openai_embeddings(data, expected_count=len(texts))
        except ModelGatewayError as exc:
            if len(texts) <= 1 or not _should_retry_embeddings_one_by_one(str(exc)):
                raise
            vectors: list[list[float]] = []
            for text in texts:
                vectors.extend(_parse_openai_embeddings(self._post_openai_embeddings(text), 1))
            return vectors

    def _openai_compatible_embedding(self, text: str) -> list[float]:
        return _parse_openai_embeddings(self._post_openai_embeddings(text), 1)[0]

    def _dashscope_multimodal_embedding(self, item: dict[str, str]) -> list[float]:
        base_url = self._embedding_base_url()
        content: dict[str, str] = {}
        text = str(item.get("text") or "").strip()
        if text:
            content["text"] = text[:8000]
        image_bytes, mime_type = self._embedding_image_bytes(item)
        if image_bytes:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            content["image"] = f"data:{mime_type};base64,{encoded}"
        if not content:
            content["text"] = "empty"
        payload = {
            "model": self.config.embedding_model,
            "input": {"contents": [content]},
        }
        try:
            response = requests.post(
                base_url,
                headers=self._openai_compatible_headers(),
                json=payload,
                timeout=120,
            )
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise ModelGatewayError(f"DashScope Embedding API 返回非 JSON 响应：{response.text[:500]}") from exc
        return _parse_dashscope_multimodal_embedding(data)

    def _embedding_image_bytes(self, item: dict[str, str]) -> tuple[bytes, str]:
        image_path = str(item.get("image_path") or "").strip()
        if not image_path:
            return b"", ""
        path = Path(image_path)
        if not path.exists():
            return b"", ""
        return _read_vision_image(path)

    def _post_openai_embeddings(self, input_value: str | list[str]) -> Any:
        payload = {
            "model": self.config.embedding_model,
            "input": input_value,
            "encoding_format": "float",
        }
        base_url = self._embedding_base_url()
        try:
            response = requests.post(
                f"{base_url}/embeddings",
                headers=self._openai_compatible_headers(),
                json=payload,
                timeout=120,
            )
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        try:
            return response.json()
        except ValueError as exc:
            raise ModelGatewayError(f"Embedding API 返回非 JSON 响应：{response.text[:500]}") from exc

    def _gemini_generate(
        self,
        prompt: str,
        image_bytes: bytes | None = None,
        *,
        mime_type: str = "image/jpeg",
        base_url: str,
        usage: str,
    ) -> str:
        base_url = self._normalize_base_url(base_url, usage)
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if image_bytes:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            parts.append({"inline_data": {"mime_type": mime_type, "data": encoded}})
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1600},
        }
        url = (
            f"{base_url}/models/"
            f"{self.config.chat_model}:generateContent?key={self.config.api_key}"
        )
        try:
            response = requests.post(url, json=payload, timeout=120)
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        data = response.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelGatewayError(f"Gemini API 响应缺少候选文本：{_compact_json(data)}") from exc
        return "\n".join(part.get("text", "") for part in parts).strip()

    def _gemini_embedding(self, text: str) -> list[float]:
        base_url = self._embedding_base_url()
        payload = {"content": {"parts": [{"text": text[:8000]}]}}
        url = (
            f"{base_url}/models/"
            f"{self.config.embedding_model}:embedContent?key={self.config.api_key}"
        )
        try:
            response = requests.post(url, json=payload, timeout=120)
        except requests.RequestException as exc:
            raise ModelGatewayError(f"API 请求失败：{_safe_request_error(exc)}") from exc
        self._raise_for_response(response)
        data = response.json()
        try:
            return data["embedding"]["values"]
        except (KeyError, TypeError) as exc:
            raise ModelGatewayError(f"Gemini Embedding 响应格式不正确：{_compact_json(data)}") from exc

    def _raise_for_response(self, response: requests.Response) -> None:
        if response.ok:
            return
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        raise ModelGatewayError(f"API 调用失败：HTTP {response.status_code}，{_compact_json(detail)}")

    def _cache_key(self, kind: str, model: str, *parts: str | bytes) -> str:
        digest = hashlib.sha256()
        digest.update(kind.encode("utf-8"))
        digest.update(model.encode("utf-8"))
        for part in parts:
            digest.update(part.encode("utf-8") if isinstance(part, str) else part)
        return f"{kind}_{digest.hexdigest()[:24]}.json"

    def _read_cache(self, cache_key: str) -> dict[str, Any] | None:
        path = self.cache_dir / cache_key
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # 损坏或写一半的缓存当作未命中处理，删除后下次重新生成。
            with suppress(OSError):
                path.unlink()
            return None
        return data if isinstance(data, dict) else None

    def _write_cache(self, cache_key: str, data: dict[str, Any]) -> None:
        write_json_atomic(self.cache_dir / cache_key, data)


def _hash_embedding(text: str, dims: int = 256) -> list[float]:
    vector = [0.0] * dims
    tokens = re.findall(r"[\u4e00-\u9fff]{1,2}|[A-Za-z0-9_.-]+", text.lower())
    if not tokens:
        tokens = [text[:64] or "empty"]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def local_hash_embedding(text: str) -> list[float]:
    return _hash_embedding(text)


def _read_vision_image(image_path: Path, max_side: int = 1568) -> tuple[bytes, str]:
    try:
        with Image.open(image_path) as image:
            converted = ImageOps.exif_transpose(image).convert("RGB")
            converted.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            converted.save(buffer, format="JPEG", quality=86, optimize=True)
            return buffer.getvalue(), "image/jpeg"
    except OSError as exc:
        raise ModelGatewayError(f"视觉图片读取失败：{exc}") from exc


def _safe_request_error(exc: requests.RequestException) -> str:
    message = str(exc)
    message = re.sub(r"([?&]key=)[^&\s]+", r"\1***", message)
    message = re.sub(r"(Authorization:\s*Bearer\s+)[^\s,]+", r"\1***", message, flags=re.IGNORECASE)
    return message


def _should_retry_embeddings_one_by_one(message: str) -> bool:
    lowered = message.lower()
    return "响应缺少 data" in lowered or "data 字段不是列表" in lowered


def _parse_openai_chat(data: Any, has_image: bool) -> str:
    if not isinstance(data, dict):
        raise ModelGatewayError(f"Chat API 响应格式不正确：{_compact_json(data)}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        detail = data.get("errors") or data.get("error") or data.get("message") or data
        hint = "当前模型可能不支持图片输入。" if has_image else "当前接口没有返回 choices。"
        raise ModelGatewayError(f"Chat API 响应缺少 choices：{_compact_json(detail)}。{hint}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise ModelGatewayError(f"Chat API 未返回有效文本内容：{_compact_json(choices[0])}")
    return content.strip()


def _parse_openai_chat_stream(response: requests.Response, has_image: bool) -> str:
    chunks: list[str] = []
    last_payload: Any = None
    for raw_line in response.iter_lines(decode_unicode=False):
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        last_payload = payload
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not choices:
            continue
        delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
        content = delta.get("content") if isinstance(delta, dict) else None
        if content:
            chunks.append(str(content))
    text = "".join(chunks).strip()
    if text:
        return text
    hint = "当前模型可能不支持图片输入。" if has_image else "当前接口没有返回流式文本内容。"
    raise ModelGatewayError(f"Chat API 流式响应没有文本内容：{_compact_json(last_payload)}。{hint}")


def _parse_openai_embeddings(data: Any, expected_count: int) -> list[list[float]]:
    if not isinstance(data, dict):
        raise ModelGatewayError(f"Embedding API 响应格式不正确：{_compact_json(data)}")
    rows_data = data.get("data")
    if rows_data is None and "embeddings" in data:
        rows_data = data.get("embeddings")
    if not isinstance(rows_data, list):
        detail = data.get("errors") or data.get("error") or data.get("message") or data
        raise ModelGatewayError(f"Embedding API 响应缺少 data 列表：{_compact_json(detail)}")
    parsed: list[tuple[int, list[float]]] = []
    for default_index, row in enumerate(rows_data):
        if isinstance(row, dict):
            embedding = row.get("embedding")
            index = int(row.get("index", default_index))
        else:
            embedding = row
            index = default_index
        if not isinstance(embedding, list) or not embedding:
            raise ModelGatewayError(f"Embedding API 返回了无效向量：{_compact_json(row)}")
        parsed.append((index, embedding))
    parsed.sort(key=lambda item: item[0])
    vectors = [embedding for _, embedding in parsed]
    if len(vectors) != expected_count:
        raise ModelGatewayError(f"Embedding API 返回向量数量不匹配：请求 {expected_count} 条，返回 {len(vectors)} 条。")
    return vectors


def _parse_dashscope_multimodal_embedding(data: Any) -> list[float]:
    if not isinstance(data, dict):
        raise ModelGatewayError(f"DashScope Embedding API 响应格式不正确：{_compact_json(data)}")
    output = data.get("output")
    embeddings = output.get("embeddings") if isinstance(output, dict) else None
    if not isinstance(embeddings, list) or not embeddings:
        detail = data.get("message") or data.get("error") or data
        raise ModelGatewayError(f"DashScope Embedding API 响应缺少 embeddings：{_compact_json(detail)}")
    first = embeddings[0]
    vector = first.get("embedding") if isinstance(first, dict) else first
    if not isinstance(vector, list) or not vector:
        raise ModelGatewayError(f"DashScope Embedding API 返回了无效向量：{_compact_json(first)}")
    return [float(value) for value in vector]


def _compact_json(value: Any, limit: int = 800) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False)
    except TypeError:
        text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."
