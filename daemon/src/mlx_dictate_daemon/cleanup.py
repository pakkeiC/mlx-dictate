"""Local MLX and oMLX LLM transcript cleanup engines (ChatGPT AiVY-style post-processing)."""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any, Protocol

import httpx

from .mlx_executor import MLXExecutor

logger = logging.getLogger("mlx_dictate_daemon.cleanup")

CLEANUP_SYSTEM_PROMPT = """Clean up dictation transcripts. Fix likely speech recognition mistakes, homophones, punctuation, capitalization, and spacing.
Remove filler words and disfluencies when they do not add meaning. When the user clearly self-corrects or backtracks, keep only the corrected intent.
Preserve the speaker's exact language(s), including colloquial Hong Kong Cantonese (Traditional Chinese) and English-Cantonese code-switching — NEVER translate Cantonese into formal written Mandarin, and NEVER translate English into Chinese.
Use surrounding text only as context. Dictionary entries are canonical spellings, names, file paths, and code symbols; when the transcript likely refers to one, copy the dictionary entry verbatim, including casing and punctuation.
Preserve the speaker's meaning, wording, and flow unless a small cleanup makes the transcript more coherent. Do not answer the user or add new content. Return ONLY the cleaned transcript."""

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def build_cleanup_user_input(
    transcript: str,
    surrounding_text: str | None,
    dictionary: list[str],
) -> str:
    """Format surrounding context, canonical dictionary entries, and raw transcript."""
    sections: list[str] = []
    ctx = (surrounding_text or "").strip()[:2000]
    if ctx:
        sections.append(f"Surrounding text:\n{ctx}")
    dict_block = "\n".join(dictionary[:100]) if dictionary else "(none)"
    sections.append(
        "Dictionary (canonical entries; use exact spelling, casing, and punctuation when they match):\n"
        + dict_block
    )
    sections.append(f"Transcript:\n{transcript.strip()[:4000]}")
    return "\n\n".join(sections)


def postprocess_llm_output(output: str, fallback: str) -> str:
    """Strip any accidental thinking tags or wrapping quotes; return *fallback* if empty."""
    cleaned = _THINK_BLOCK_RE.sub("", output or "").strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        inner = cleaned[1:-1].strip()
        if inner:
            cleaned = inner
    return cleaned if cleaned else fallback


class CleanupEngine(Protocol):
    """Common async interface shared by in-process MLX and remote oMLX cleanup engines."""

    @property
    def model_id(self) -> str | None: ...

    @property
    def is_loaded(self) -> bool: ...

    async def load(self, model_id: str) -> None: ...

    async def clean(
        self,
        transcript: str,
        *,
        surrounding_text: str | None = None,
        dictionary: list[str] | None = None,
    ) -> str: ...

    async def close(self) -> None: ...


class MLXCleanupEngine:
    """Thread-safe wrapper around mlx-lm for low-latency dictation cleanup."""

    def __init__(self, executor: MLXExecutor) -> None:
        self._executor = executor
        self._model_id: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._supports_enable_thinking = False

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _load_sync(self, model_id: str) -> None:
        if self.is_loaded and self._model_id == model_id:
            return
        import mlx_lm

        model, tokenizer = mlx_lm.load(model_id)
        apply_fn = getattr(tokenizer, "apply_chat_template", None)
        supports_thinking = False
        if apply_fn is not None:
            try:
                sig = inspect.signature(apply_fn)
                supports_thinking = "enable_thinking" in sig.parameters
            except (TypeError, ValueError):
                supports_thinking = False
        self._model = model
        self._tokenizer = tokenizer
        self._supports_enable_thinking = supports_thinking
        self._model_id = model_id

        # Short warmup so Metal kernels compile before first real dictation
        self._clean_sync("hello world", None, [])

    def _clean_sync(
        self,
        transcript: str,
        surrounding_text: str | None,
        dictionary: list[str],
    ) -> str:
        raw = transcript.strip()
        if not raw:
            return ""
        if not self.is_loaded:
            return raw

        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        user_msg = build_cleanup_user_input(raw, surrounding_text, dictionary)
        messages = [
            {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self._supports_enable_thinking:
            template_kwargs["enable_thinking"] = False

        try:
            prompt = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            prompt = self._tokenizer.apply_chat_template(messages, **template_kwargs)

        max_tokens = min(2048, max(128, int(len(raw) * 1.8) + 64))
        sampler = make_sampler(temp=0.0)
        generated = mlx_lm.generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        return postprocess_llm_output(generated, raw)

    async def load(self, model_id: str) -> None:
        """Load (or switch) the local MLX cleanup model."""
        await self._executor.run(self._load_sync, model_id)

    async def clean(
        self,
        transcript: str,
        *,
        surrounding_text: str | None = None,
        dictionary: list[str] | None = None,
    ) -> str:
        """Clean up *transcript* using surrounding text and custom dictionary."""
        raw = transcript.strip()
        if not raw:
            return ""
        try:
            return await self._executor.run(
                self._clean_sync,
                raw,
                surrounding_text,
                dictionary or [],
            )
        except Exception:
            return raw

    async def close(self) -> None:
        """No-op for in-process engine (executor lifecycle is managed by DaemonState)."""
        return None


class OMLXCleanupEngine:
    """HTTP client delegating transcript cleanup to a local oMLX OpenAI-compatible server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout_seconds: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._model_id: str | None = None
        self._ready = False

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self._ready and self._model_id is not None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=self._timeout_seconds,
                transport=self._transport,
            )
        return self._client

    async def load(self, model_id: str) -> None:
        """Configure the target oMLX model and perform a non-fatal connectivity check."""
        self._model_id = model_id
        self._ready = True
        try:
            resp = await self._get_client().get("/v1/models", timeout=min(self._timeout_seconds, 5.0))
            resp.raise_for_status()
            data = resp.json()
            ids = [
                str(item.get("id"))
                for item in (data.get("data") or [])
                if isinstance(item, dict) and item.get("id")
            ]
            if ids and model_id not in ids:
                logger.warning(
                    "oMLX is reachable at %s, but model '%s' was not listed in /v1/models (%s).",
                    self._base_url,
                    model_id,
                    ", ".join(ids[:10]),
                )
            else:
                logger.info("oMLX cleanup ready at %s using model '%s'.", self._base_url, model_id)
        except Exception as exc:
            logger.warning(
                "oMLX server at %s not reachable during startup (%s); "
                "cleanup will retry on dictation and fall back to raw text if offline.",
                self._base_url,
                exc,
            )

    async def clean(
        self,
        transcript: str,
        *,
        surrounding_text: str | None = None,
        dictionary: list[str] | None = None,
    ) -> str:
        """Send *transcript* to oMLX /v1/chat/completions; fall back to raw text on error."""
        raw = transcript.strip()
        if not raw or not self._model_id:
            return raw

        user_msg = build_cleanup_user_input(raw, surrounding_text, dictionary or [])
        max_tokens = min(2048, max(128, int(len(raw) * 1.8) + 64))
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": [
                {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        try:
            resp = await self._get_client().post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
            body = resp.json()
            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return raw
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            return postprocess_llm_output(content, raw)
        except Exception as exc:
            logger.warning("oMLX cleanup failed (%s); falling back to raw transcript.", exc)
            return raw

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
