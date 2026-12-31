"""Local MLX ASR engine powered by Qwen3-ASR via mlx-audio."""

from __future__ import annotations

import inspect
import re
from typing import Any

import numpy as np

from .mlx_executor import MLXExecutor

_LANGUAGE_TAG_RE = re.compile(r"^language\s+([^<]+)<asr_text>(.*)$", re.DOTALL | re.IGNORECASE)
_NO_SPACE_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def map_language(language: str | None) -> str | None:
    """Map UI language selection to mlx-audio Qwen3-ASR language parameter."""
    if language is None:
        return None
    norm = language.strip().lower()
    if not norm or norm == "auto":
        return None
    if norm in ("cantonese", "yue", "zh-hk", "zh_hk"):
        return "Cantonese"
    if norm in ("english", "en"):
        return "English"
    return language.strip()


def clean_asr_output(raw_text: str, detected_language: str | None = None) -> tuple[str, str | None]:
    """Strip any Qwen3-ASR language tag prefix and normalize empty/no-speech output."""
    text = (raw_text or "").strip()
    lang = detected_language
    match = _LANGUAGE_TAG_RE.match(text)
    if match:
        tag_lang = match.group(1).strip()
        text = match.group(2).strip()
        if tag_lang.lower() == "none":
            return "", None
        lang = lang or tag_lang
    elif text.lower() in ("language none", "<asr_text>"):
        return "", None
    return text, lang


def _is_cjk_char(ch: str) -> bool:
    return bool(ch and _NO_SPACE_CHAR_RE.match(ch))


def join_segments(segments: list[str]) -> str:
    """Join transcribed segments without adding spaces between CJK characters."""
    out = ""
    for seg in segments:
        piece = seg.strip()
        if not piece:
            continue
        if not out:
            out = piece
            continue
        if _is_cjk_char(out[-1]) and _is_cjk_char(piece[0]):
            out += piece
        else:
            out += " " + piece
    return out


class MLXASREngine:
    """Thread-safe wrapper around mlx-audio STT models running on MLXExecutor."""

    def __init__(self, executor: MLXExecutor) -> None:
        self._executor = executor
        self._model_id: str | None = None
        self._model: Any = None
        self._supports_hotwords = False
        self._supports_system_prompt = False

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self, model_id: str) -> None:
        if self._model is not None and self._model_id == model_id:
            return
        try:
            from mlx_audio.stt import load as stt_load
        except ImportError:
            from mlx_audio.stt.utils import load_model as stt_load

        model = stt_load(model_id)
        sig = inspect.signature(model.generate)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        self._supports_hotwords = "hotwords" in params or has_varkw
        self._supports_system_prompt = "system_prompt" in params or has_varkw
        self._model = model
        self._model_id = model_id

        # Warm up Metal kernels with 0.5 s of silence
        silence = np.zeros(8000, dtype=np.float32)
        self._transcribe_sync(silence, language=None, dictionary=[])

    def _transcribe_sync(
        self,
        audio: np.ndarray,
        language: str | None,
        dictionary: list[str],
    ) -> tuple[str, str | None]:
        if self._model is None:
            raise RuntimeError("ASR model is not loaded")
        if audio.size == 0:
            return "", None

        audio_f32 = np.asarray(audio, dtype=np.float32).reshape(-1)
        kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": 1024,
            "verbose": False,
        }
        mapped_lang = map_language(language)
        if mapped_lang is not None:
            kwargs["language"] = mapped_lang
        if dictionary:
            terms = [t.strip() for t in dictionary if t.strip()][:100]
            if terms:
                if self._supports_hotwords:
                    kwargs["hotwords"] = terms
                elif self._supports_system_prompt:
                    kwargs["system_prompt"] = "Vocabulary: " + ", ".join(terms)

        result = self._model.generate(audio_f32, **kwargs)
        raw_text = getattr(result, "text", str(result))
        detected_lang = getattr(result, "language", None)
        return clean_asr_output(raw_text, detected_lang)

    async def load(self, model_id: str) -> None:
        """Load (or switch) the active MLX ASR model and compile Metal shaders."""
        await self._executor.run(self._load_sync, model_id)

    async def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        dictionary: list[str] | None = None,
    ) -> tuple[str, str | None]:
        """Transcribe a 16 kHz mono float32 array using the loaded MLX ASR model."""
        return await self._executor.run(
            self._transcribe_sync,
            audio,
            language,
            dictionary or [],
        )
