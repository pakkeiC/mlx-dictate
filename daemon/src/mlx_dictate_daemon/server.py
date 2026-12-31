"""FastAPI + WebSocket local server for MLXDictate."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import uuid
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from scipy.signal import resample_poly

from .asr import MLXASREngine, join_segments
from .cleanup import CleanupEngine, MLXCleanupEngine, OMLXCleanupEngine
from .config import (
    ConfigUpdate,
    DaemonConfig,
    StoragePaths,
    append_history_item,
    load_config,
    load_dictionary,
    load_history,
    resolve_omlx_api_key,
    save_config,
    save_dictionary,
)
from .mlx_executor import MLXExecutor
from .session import DictationSession
from .vad import SileroVAD, VAD_SAMPLE_RATE, split_long_audio_at_silence

logger = logging.getLogger("mlx_dictate_daemon")


class DictionaryUpdate(BaseModel):
    entries: list[str]


class DaemonState:
    """Holds shared models, config, and lifecycle readiness state."""

    def __init__(self, paths: StoragePaths | None = None, *, preload_models: bool = True) -> None:
        self.paths = paths or StoragePaths()
        self.config: DaemonConfig = load_config(self.paths)
        self.executor = MLXExecutor()
        self.asr = MLXASREngine(self.executor)
        self.cleanup: CleanupEngine = self._build_cleanup_engine()
        self.vad: SileroVAD | None = None
        self.preload_models = preload_models

        self.status: str = "loading"  # "loading" | "ready" | "error"
        self.detail: str = "Starting MLXDictate daemon..."
        self._preload_task: asyncio.Task[None] | None = None
        self._model_reload_lock = asyncio.Lock()

    @property
    def active_cleanup_model(self) -> str:
        if self.config.cleanup_provider == "omlx":
            return self.config.omlx_model
        return self.config.cleanup_model

    def _build_cleanup_engine(self) -> CleanupEngine:
        if self.config.cleanup_provider == "omlx":
            return OMLXCleanupEngine(
                base_url=self.config.omlx_base_url,
                api_key=resolve_omlx_api_key(self.config),
                timeout_seconds=self.config.omlx_timeout_seconds,
            )
        return MLXCleanupEngine(self.executor)

    async def rebuild_cleanup_engine(self) -> None:
        old = self.cleanup
        self.cleanup = self._build_cleanup_engine()
        await old.close()

    async def start_preload(self) -> None:
        if not self.preload_models:
            return
        self._preload_task = asyncio.create_task(self._load_all_models())

    async def _load_all_models(self) -> None:
        try:
            self.status = "loading"
            self.detail = "Loading Silero VAD..."
            self.vad = await asyncio.to_thread(SileroVAD, self.paths.vad_model_path)

            self.detail = f"Loading ASR ({self.config.asr_model})..."
            await self.asr.load(self.config.asr_model)

            if self.config.cleanup_enabled:
                provider = self.config.cleanup_provider
                model_id = self.active_cleanup_model
                self.detail = (
                    f"Connecting to oMLX ({model_id})..."
                    if provider == "omlx"
                    else f"Loading cleanup LLM ({model_id})..."
                )
                await self.cleanup.load(model_id)

            self.status = "ready"
            self.detail = "Ready"
            logger.info("All MLX models loaded and ready (cleanup_provider=%s).", self.config.cleanup_provider)
        except Exception as exc:
            self.status = "error"
            self.detail = f"Model load failed: {exc}"
            logger.exception("Failed to load models")

    async def ensure_ready(self) -> None:
        """Ensure VAD, ASR, and (if enabled) cleanup models are loaded before inference."""
        async with self._model_reload_lock:
            if self.vad is None:
                self.vad = await asyncio.to_thread(SileroVAD, self.paths.vad_model_path)
            if not self.asr.is_loaded or self.asr.model_id != self.config.asr_model:
                self.status = "loading"
                self.detail = f"Loading ASR ({self.config.asr_model})..."
                await self.asr.load(self.config.asr_model)
            cleanup_model = self.active_cleanup_model
            if self.config.cleanup_enabled and (
                not self.cleanup.is_loaded or self.cleanup.model_id != cleanup_model
            ):
                self.status = "loading"
                self.detail = (
                    f"Connecting to oMLX ({cleanup_model})..."
                    if self.config.cleanup_provider == "omlx"
                    else f"Loading cleanup LLM ({cleanup_model})..."
                )
                await self.cleanup.load(cleanup_model)
            self.status = "ready"
            self.detail = "Ready"

    async def shutdown(self) -> None:
        if self._preload_task is not None and not self._preload_task.done():
            self._preload_task.cancel()
        await self.cleanup.close()
        self.executor.shutdown()


def decode_wav_to_16k_mono(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes into 16 kHz mono float32 samples."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != VAD_SAMPLE_RATE and audio.size > 0:
        from math import gcd

        g = gcd(VAD_SAMPLE_RATE, sample_rate)
        audio = resample_poly(audio, VAD_SAMPLE_RATE // g, sample_rate // g).astype(np.float32)

    return audio.astype(np.float32, copy=False)


def create_app(state: DaemonState | None = None) -> FastAPI:
    """Create the FastAPI application with injected or default DaemonState."""
    shared = state or DaemonState()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await shared.start_preload()
        try:
            yield
        finally:
            await shared.shutdown()

    app = FastAPI(title="MLXDictate Daemon", version="0.1.0", lifespan=lifespan)
    app.state.daemon = shared

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        return {
            "status": shared.status,
            "detail": shared.detail,
            "asr_model": shared.config.asr_model,
            "cleanup_model": shared.active_cleanup_model,
            "cleanup_provider": shared.config.cleanup_provider,
            "asr_loaded": shared.asr.is_loaded,
            "cleanup_loaded": shared.cleanup.is_loaded,
            "vad_loaded": shared.vad is not None,
        }

    @app.get("/config")
    async def get_config() -> dict[str, Any]:
        return shared.config.model_dump()

    @app.put("/config")
    async def update_config(patch: ConfigUpdate) -> dict[str, Any]:
        updates = patch.model_dump(exclude_none=True)
        prev_cfg = shared.config
        prev_cleanup_model = shared.active_cleanup_model

        shared.config = shared.config.model_copy(update=updates)
        save_config(shared.paths, shared.config)

        cleanup_engine_changed = (
            shared.config.cleanup_provider != prev_cfg.cleanup_provider
            or (
                shared.config.cleanup_provider == "omlx"
                and (
                    shared.config.omlx_base_url != prev_cfg.omlx_base_url
                    or shared.config.omlx_api_key != prev_cfg.omlx_api_key
                    or shared.config.omlx_timeout_seconds != prev_cfg.omlx_timeout_seconds
                )
            )
        )
        if cleanup_engine_changed:
            await shared.rebuild_cleanup_engine()

        needs_reload = (
            shared.config.asr_model != prev_cfg.asr_model
            or (
                shared.config.cleanup_enabled
                and (
                    cleanup_engine_changed
                    or (not prev_cfg.cleanup_enabled and not shared.cleanup.is_loaded)
                    or shared.active_cleanup_model != prev_cleanup_model
                )
            )
        )
        if needs_reload and shared.preload_models:
            asyncio.create_task(shared.ensure_ready())

        return shared.config.model_dump()

    @app.get("/dictionary")
    async def get_dictionary() -> dict[str, Any]:
        entries = load_dictionary(shared.paths)
        return {"path": str(shared.paths.dictionary_path), "entries": entries}

    @app.put("/dictionary")
    async def put_dictionary(body: DictionaryUpdate) -> dict[str, Any]:
        entries = save_dictionary(shared.paths, body.entries)
        return {"path": str(shared.paths.dictionary_path), "entries": entries}

    @app.get("/history")
    async def get_history(limit: int = 20) -> dict[str, Any]:
        bounded = max(1, min(100, limit))
        return {"items": load_history(shared.paths, limit=bounded)}

    @app.post("/transcribe")
    async def transcribe_file(
        file: UploadFile = File(...),
        language: str | None = Form(default=None),
        cleanup_enabled: bool | None = Form(default=None),
        surrounding_text: str | None = Form(default=None),
    ) -> dict[str, Any]:
        await shared.ensure_ready()
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        try:
            audio = decode_wav_to_16k_mono(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAV audio: {exc}") from exc

        use_lang = language if language is not None else shared.config.language
        use_cleanup = cleanup_enabled if cleanup_enabled is not None else shared.config.cleanup_enabled
        dictionary = load_dictionary(shared.paths)

        t0 = time.perf_counter()
        chunks = split_long_audio_at_silence(audio, sample_rate=VAD_SAMPLE_RATE)
        texts: list[str] = []
        for chunk in chunks:
            txt, _ = await shared.asr.transcribe(chunk, language=use_lang, dictionary=dictionary)
            if txt:
                texts.append(txt)
        raw_text = join_segments(texts)
        asr_ms = (time.perf_counter() - t0) * 1000.0

        final_text = raw_text
        cleanup_ms = 0.0
        if use_cleanup and raw_text:
            t_clean = time.perf_counter()
            final_text = await shared.cleanup.clean(
                raw_text,
                surrounding_text=surrounding_text,
                dictionary=dictionary,
            )
            cleanup_ms = (time.perf_counter() - t_clean) * 1000.0

        duration_ms = (len(audio) * 1000.0) / VAD_SAMPLE_RATE
        entry_id = uuid.uuid4().hex[:12]
        if final_text:
            append_history_item(
                shared.paths,
                {
                    "id": entry_id,
                    "created_at_ms": int(time.time() * 1000),
                    "duration_ms": round(duration_ms, 1),
                    "raw_text": raw_text,
                    "text": final_text,
                    "asr_ms": round(asr_ms, 1),
                    "cleanup_ms": round(cleanup_ms, 1),
                    "language": use_lang or "auto",
                    "wav_path": None,
                },
                max_items=shared.config.max_history_items,
            )

        return {
            "raw_text": raw_text,
            "text": final_text,
            "timings": {
                "duration_ms": round(duration_ms, 1),
                "asr_ms": round(asr_ms, 1),
                "cleanup_ms": round(cleanup_ms, 1),
            },
        }

    @app.websocket("/ws/dictate")
    async def ws_dictate(websocket: WebSocket) -> None:
        await websocket.accept()
        session: DictationSession | None = None
        send_lock = asyncio.Lock()

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    if session is not None:
                        await session.append_pcm16(message["bytes"])
                    continue

                text_data = message.get("text")
                if text_data is None:
                    continue

                try:
                    event = json.loads(text_data)
                except json.JSONDecodeError:
                    await send_json({"type": "session.error", "message": "Invalid JSON message"})
                    continue

                msg_type = event.get("type")
                if msg_type == "session.start":
                    if session is not None:
                        await session.cancel()
                    await shared.ensure_ready()
                    assert shared.vad is not None

                    session_id = str(event.get("session_id") or uuid.uuid4().hex)
                    language = event.get("language", shared.config.language)
                    cleanup_enabled = bool(event.get("cleanup_enabled", shared.config.cleanup_enabled))
                    surrounding_text = event.get("surrounding_text")
                    dictionary = load_dictionary(shared.paths)

                    async def _on_speech(kind: str) -> None:
                        await send_json({"type": kind})

                    async def _on_segment(utt_id: int, partial_text: str) -> None:
                        await send_json(
                            {
                                "type": "transcript.segment",
                                "utterance_id": utt_id,
                                "text": partial_text,
                            }
                        )

                    async def _on_cleaning(raw_text: str) -> None:
                        await send_json({"type": "transcript.cleaning", "raw_text": raw_text})

                    session = DictationSession(
                        session_id=session_id,
                        config=shared.config,
                        paths=shared.paths,
                        vad=shared.vad,
                        asr=shared.asr,
                        cleanup=shared.cleanup,
                        language=language,
                        cleanup_enabled=cleanup_enabled,
                        surrounding_text=surrounding_text,
                        dictionary=dictionary,
                        on_speech_state=_on_speech,
                        on_segment=_on_segment,
                        on_cleaning=_on_cleaning,
                    )
                    await send_json({"type": "session.started", "session_id": session_id})

                elif msg_type == "session.stop":
                    if session is None:
                        await send_json({"type": "session.error", "message": "No active session"})
                        continue
                    active = session
                    session = None
                    result = await active.finish()
                    await send_json(
                        {
                            "type": "transcript.final",
                            "raw_text": result.raw_text,
                            "text": result.text,
                            "timings": {
                                "duration_ms": round(result.duration_ms, 1),
                                "asr_ms": round(result.asr_ms, 1),
                                "cleanup_ms": round(result.cleanup_ms, 1),
                                "total_finish_ms": round(result.total_finish_ms, 1),
                            },
                            "recording_id": result.recording_id,
                        }
                    )
                    break

                elif msg_type == "session.cancel":
                    if session is not None:
                        await session.cancel()
                        session = None
                    break

                else:
                    await send_json({"type": "session.error", "message": f"Unknown type: {msg_type}"})

        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.exception("WebSocket error")
            try:
                await send_json({"type": "session.error", "message": str(exc)})
            except Exception:
                pass
        finally:
            if session is not None:
                await session.cancel()

    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    paths = StoragePaths()
    cfg = load_config(paths)
    app = create_app(DaemonState(paths=paths, preload_models=True))
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
