"""Crash-safe JSON file helpers for on-disk caches."""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any


def write_json_atomic(path: Path, data: Any, *, indent: int | None = None) -> None:
    """Write JSON via a temp file + rename so readers never see partial files.

    Cache writes are best-effort: an OSError (disk full, permission) is
    swallowed so a failed cache write never breaks the request that produced
    the data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    except OSError:
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=indent)
        os.replace(tmp_name, path)
    except OSError:
        with suppress(OSError):
            os.unlink(tmp_name)
