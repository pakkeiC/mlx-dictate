"""Configuration, custom dictionary, and history persistence for MLXDictate."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_APP_DIR = Path.home() / ".mlx-dictate"
DEFAULT_OMLX_SETTINGS_PATH = Path.home() / ".omlx" / "settings.json"
SUPPORTED_LANGUAGES = ("auto", "Cantonese", "English")
SUPPORTED_ASR_MODELS = (
    "mlx-community/Qwen3-ASR-1.7B-8bit",
    "mlx-community/Qwen3-ASR-0.6B-8bit",
)

DEFAULT_DICTIONARY_HEADER = """# MLXDictate Custom Dictionary
# Add one canonical term, name, file path, or code symbol per line (max 100 entries).
# Lines starting with # are ignored. Example:
# MLXDictate
# Qwen3-ASR
# FastAPI
"""


class DaemonConfig(BaseModel):
    """Runtime and persisted configuration for the local dictation daemon."""

    host: str = "127.0.0.1"
    port: int = Field(default=18421, ge=1024, le=65535)
    asr_model: str = "mlx-community/Qwen3-ASR-1.7B-8bit"
    cleanup_model: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    cleanup_provider: Literal["local", "omlx"] = "local"
    omlx_base_url: str = "http://127.0.0.1:8000"
    omlx_model: str = "Qwen3.5-9B-mlx-lm-mxfp4"
    omlx_api_key: str | None = None
    omlx_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    cleanup_enabled: bool = True
    language: Literal["auto", "Cantonese", "English"] = "auto"

    # Voice Activity Detection & utterance segmentation
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    vad_prefix_padding_ms: int = Field(default=300, ge=0, le=2000)
    vad_silence_duration_ms: int = Field(default=500, ge=100, le=3000)
    max_utterance_duration_ms: int = Field(default=25000, ge=2000, le=120000)
    trailing_silence_pad_ms: int = Field(default=250, ge=0, le=2000)
    rms_silence_floor: float = Field(default=0.003, ge=0.0, le=0.5)

    # Local history & audio persistence
    save_recordings: bool = True
    max_history_items: int = Field(default=50, ge=1, le=500)


class ConfigUpdate(BaseModel):
    """Partial update payload for PUT /config."""

    asr_model: str | None = None
    cleanup_model: str | None = None
    cleanup_provider: Literal["local", "omlx"] | None = None
    omlx_base_url: str | None = None
    omlx_model: str | None = None
    omlx_api_key: str | None = None
    omlx_timeout_seconds: float | None = Field(default=None, ge=1.0, le=120.0)
    cleanup_enabled: bool | None = None
    language: Literal["auto", "Cantonese", "English"] | None = None
    vad_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    vad_prefix_padding_ms: int | None = Field(default=None, ge=0, le=2000)
    vad_silence_duration_ms: int | None = Field(default=None, ge=100, le=3000)
    max_utterance_duration_ms: int | None = Field(default=None, ge=2000, le=120000)
    trailing_silence_pad_ms: int | None = Field(default=None, ge=0, le=2000)
    rms_silence_floor: float | None = Field(default=None, ge=0.0, le=0.5)
    save_recordings: bool | None = None


def resolve_omlx_api_key(
    config: DaemonConfig,
    *,
    settings_path: Path = DEFAULT_OMLX_SETTINGS_PATH,
) -> str | None:
    """Resolve oMLX API key from config, OMLX_API_KEY env var, or ~/.omlx/settings.json."""
    if config.omlx_api_key and config.omlx_api_key.strip():
        return config.omlx_api_key.strip()

    env_key = os.environ.get("OMLX_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        if settings_path.exists():
            data = json.loads(settings_path.read_text(encoding="utf-8"))
            auth = data.get("auth")
            if isinstance(auth, dict):
                key = str(auth.get("api_key") or "").strip()
                if key:
                    return key
    except Exception:
        return None
    return None


class StoragePaths:
    """Filesystem paths under the MLXDictate data directory."""

    def __init__(self, base_dir: Path | None = None) -> None:
        env_dir = os.environ.get("MLX_DICTATE_DATA_DIR")
        self.base_dir = (base_dir or (Path(env_dir) if env_dir else DEFAULT_APP_DIR)).expanduser()
        self.config_path = self.base_dir / "config.json"
        self.dictionary_path = self.base_dir / "dictionary.txt"
        self.history_path = self.base_dir / "history.jsonl"
        self.recordings_dir = self.base_dir / "recordings"
        self.models_dir = self.base_dir / "models"
        self.vad_model_path = self.models_dir / "silero_vad.onnx"

    def ensure_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to *path* via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write binary bytes to *path* via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_config(paths: StoragePaths) -> DaemonConfig:
    """Load config from disk or persist defaults on first run."""
    paths.ensure_dirs()
    if not paths.config_path.exists():
        cfg = DaemonConfig()
        save_config(paths, cfg)
        return cfg
    try:
        raw = json.loads(paths.config_path.read_text(encoding="utf-8"))
        return DaemonConfig.model_validate(raw)
    except Exception:
        cfg = DaemonConfig()
        save_config(paths, cfg)
        return cfg


def save_config(paths: StoragePaths, config: DaemonConfig) -> None:
    """Persist config atomically to disk."""
    atomic_write_text(paths.config_path, config.model_dump_json(indent=2) + "\n")


def load_dictionary(paths: StoragePaths, limit: int = 100) -> list[str]:
    """Read custom dictionary entries (up to *limit*), creating a template if missing."""
    paths.ensure_dirs()
    if not paths.dictionary_path.exists():
        atomic_write_text(paths.dictionary_path, DEFAULT_DICTIONARY_HEADER)
        return []
    entries: list[str] = []
    seen: set[str] = set()
    for line in paths.dictionary_path.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if not term or term.startswith("#") or term in seen:
            continue
        seen.add(term)
        entries.append(term)
        if len(entries) >= limit:
            break
    return entries


def save_dictionary(paths: StoragePaths, entries: list[str], limit: int = 100) -> list[str]:
    """Sanitize and persist custom dictionary entries, preserving a comment header."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in entries:
        term = raw.strip()
        if not term or term.startswith("#") or term in seen:
            continue
        seen.add(term)
        cleaned.append(term)
        if len(cleaned) >= limit:
            break
    body = DEFAULT_DICTIONARY_HEADER + ("\n".join(cleaned) + "\n" if cleaned else "")
    atomic_write_text(paths.dictionary_path, body)
    return cleaned


def append_history_item(paths: StoragePaths, item: dict[str, Any], max_items: int) -> None:
    """Append a dictation history entry and trim history.jsonl to *max_items*."""
    paths.ensure_dirs()
    existing: list[dict[str, Any]] = []
    if paths.history_path.exists():
        for line in paths.history_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                existing.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    existing.append(item)
    kept = existing[-max_items:]
    payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in kept)
    atomic_write_text(paths.history_path, payload)


def load_history(paths: StoragePaths, limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent *limit* history entries newest-first."""
    if not paths.history_path.exists():
        return []
    items: list[dict[str, Any]] = []
    for line in paths.history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(items[-limit:]))
