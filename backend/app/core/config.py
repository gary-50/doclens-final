from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "backend"
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
STORAGE_ROOT = PROJECT_ROOT / "storage"
ORIGINALS_DIR = STORAGE_ROOT / "originals"
PAGES_DIR = STORAGE_ROOT / "pages"
CACHE_DIR = STORAGE_ROOT / "cache"
LOG_DIR = STORAGE_ROOT / "logs"
DB_PATH = STORAGE_ROOT / "doclens.sqlite3"
SAMPLES_DIR = PROJECT_ROOT / "samples"
DEFAULT_MAX_UPLOAD_MB = 50
DEFAULT_MAX_RENDER_PIXELS = 20_000_000
DEFAULT_QWEN_EMBEDDING_BASE_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "multimodal-embedding/multimodal-embedding"
)
DEFAULT_QWEN_OPENAI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def load_env_file(path: Path | None = None) -> None:
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def env_int(name: str, default: int) -> int:
    value = env(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    value = env(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def max_upload_bytes() -> int:
    load_env_file()
    megabytes = max(1, env_int("DOCLENS_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
    return megabytes * 1024 * 1024


def max_render_pixels() -> int:
    load_env_file()
    return max(1_000_000, env_int("DOCLENS_MAX_RENDER_PIXELS", DEFAULT_MAX_RENDER_PIXELS))


@dataclass(frozen=True)
class RuntimeConfig:
    provider: str = "qwen"
    api_key: str = ""
    base_url: str = DEFAULT_QWEN_OPENAI_BASE_URL
    vision_base_url: str = ""
    embedding_base_url: str = ""
    chat_model: str = "qwen3.7-plus"
    embedding_model: str = "qwen3-vl-embedding"
    max_pages: int = 200
    render_zoom: float = 1.8
    top_k: int = 6
    use_visual_api: bool = True
    use_api_embeddings: bool = True

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def normalized_provider(self) -> str:
        return self.provider.lower().strip()


def default_config() -> RuntimeConfig:
    load_env_file()
    provider = env("DOCLENS_PROVIDER", env("DOCQA_PROVIDER", "qwen")).lower()
    if provider == "openai":
        api_key = env("OPENAI_API_KEY")
        base_url = env("OPENAI_RAG_BASE_URL", env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        vision_base_url = env("OPENAI_VISION_BASE_URL", base_url)
        embedding_base_url = env("OPENAI_EMBEDDING_BASE_URL", base_url)
        chat_model = env("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
        embedding_model = env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    elif provider == "gemini":
        api_key = env("GEMINI_API_KEY")
        base_url = env("GEMINI_RAG_BASE_URL", env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"))
        vision_base_url = env("GEMINI_VISION_BASE_URL", base_url)
        embedding_base_url = env("GEMINI_EMBEDDING_BASE_URL", base_url)
        chat_model = env("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
        embedding_model = env("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
    else:
        provider = "qwen"
        api_key = env("QWEN_API_KEY", env("DASHSCOPE_API_KEY"))
        base_url = env("QWEN_RAG_BASE_URL", env("QWEN_BASE_URL", DEFAULT_QWEN_OPENAI_BASE_URL))
        vision_base_url = env("QWEN_VISION_BASE_URL", base_url)
        embedding_base_url = env("QWEN_EMBEDDING_BASE_URL", DEFAULT_QWEN_EMBEDDING_BASE_URL)
        chat_model = env("QWEN_CHAT_MODEL", "qwen3.7-plus")
        embedding_model = env("QWEN_EMBEDDING_MODEL", "qwen3-vl-embedding")
    return RuntimeConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        vision_base_url=vision_base_url,
        embedding_base_url=embedding_base_url,
        chat_model=chat_model,
        embedding_model=embedding_model,
        max_pages=env_int("DOCLENS_MAX_PAGES", 200),
        render_zoom=env_float("DOCLENS_RENDER_ZOOM", 1.8),
        top_k=env_int("DOCLENS_TOP_K", 6),
        use_visual_api=env("DOCLENS_USE_VISUAL_API", "1") not in {"0", "false", "False"},
        use_api_embeddings=env("DOCLENS_USE_API_EMBEDDINGS", "1") not in {"0", "false", "False"},
    )


def config_with_overrides(
    base: RuntimeConfig | None = None,
    *,
    provider: str = "",
    api_key: str = "",
    base_url: str = "",
    vision_base_url: str = "",
    embedding_base_url: str = "",
    chat_model: str = "",
    embedding_model: str = "",
    max_pages: int | None = None,
    top_k: int | None = None,
    use_visual_api: bool | None = None,
    use_api_embeddings: bool | None = None,
) -> RuntimeConfig:
    """Merge request/job-level overrides onto a base config.

    Empty strings and None mean "keep the base value", so callers can pass
    user input through without pre-filtering.
    """
    base = base or default_config()
    return replace(
        base,
        provider=str(provider or base.provider).lower().strip(),
        api_key=str(api_key or base.api_key).strip(),
        base_url=str(base_url or base.base_url).strip(),
        vision_base_url=str(vision_base_url or base.vision_base_url or base.base_url).strip(),
        embedding_base_url=str(embedding_base_url or base.embedding_base_url or base.base_url).strip(),
        chat_model=str(chat_model or base.chat_model).strip(),
        embedding_model=str(embedding_model or base.embedding_model).strip(),
        max_pages=int(max_pages or base.max_pages),
        top_k=int(top_k or base.top_k),
        use_visual_api=base.use_visual_api if use_visual_api is None else bool(use_visual_api),
        use_api_embeddings=base.use_api_embeddings if use_api_embeddings is None else bool(use_api_embeddings),
    )


def ensure_directories() -> None:
    for path in (STORAGE_ROOT, ORIGINALS_DIR, PAGES_DIR, CACHE_DIR, LOG_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
