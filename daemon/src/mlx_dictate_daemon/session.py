"""Streaming dictation session coordinator (VAD + incremental ASR + LLM cleanup + history)."""

from __future__ import annotations

import asyncio
import io
import time
import uuid
import wave
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from .asr import MLXASREngine, join_segments
from .cleanup import CleanupEngine
from .config import DaemonConfig, StoragePaths, append_history_item, atomic_write_bytes
from .vad import SileroVAD, StreamingUtteranceSegmenter, VAD_SAMPLE_RATE

MIN_DICTATION_DURATION_MS = 250.0


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit mono PCM bytes to float32 in [-1.0, 1.0]."""
    if not data:
        return np.zeros(0, dtype=np.float32)
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32)
    return samples / 32768.0


def float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = VAD_SAMPLE_RATE) -> bytes:
    """Encode 1D float32 audio as a 16-bit mono WAV byte string."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@dataclass
class SessionFinalResult:
    """Final output and latency breakdown produced by DictationSession.finish()."""

    raw_text: str
    text: str
    duration_ms: float
    asr_ms: float
    cleanup_ms: float
    total_finish_ms: float
    recording_id: str | None


class DictationSession:
    """Manages one streaming dictation lifecycle from audio frames through cleanup."""

    def __init__(
        self,
        *,
        session_id: str,
        config: DaemonConfig,
        paths: StoragePaths,
        vad: SileroVAD,
        asr: MLXASREngine,
        cleanup: CleanupEngine,
        language: str | None,
        cleanup_enabled: bool,
        surrounding_text: str | None,
        dictionary: list[str],
        on_speech_state: Callable[[str], Awaitable[None]] | None = None,
        on_segment: Callable[[int, str], Awaitable[None]] | None = None,
        on_cleaning: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.session_id = session_id
        self._config = config
        self._paths = paths
        self._asr = asr
        self._cleanup = cleanup
        self._language = language
        self._cleanup_enabled = cleanup_enabled
        self._surrounding_text = surrounding_text
        self._dictionary = dictionary
        self._on_speech_state = on_speech_state
        self._on_segment = on_segment
        self._on_cleaning = on_cleaning

        self._segmenter = StreamingUtteranceSegmenter(
            vad,
            threshold=config.vad_threshold,
            prefix_padding_ms=config.vad_prefix_padding_ms,
            silence_duration_ms=config.vad_silence_duration_ms,
            max_utterance_duration_ms=config.max_utterance_duration_ms,
        )
        self._raw_chunks: list[np.ndarray] = []
        self._total_samples = 0
        self._has_signal = False
        self._cancelled = False

        self._next_utterance_id = 0
        self._utterances: dict[int, str] = {}
        self._utterance_tasks: list[tuple[int, asyncio.Task[tuple[str, float]]]] = []

    def _schedule_utterance(self, audio: np.ndarray) -> None:
        if self._cancelled or audio.size == 0:
            return
        utt_id = self._next_utterance_id
        self._next_utterance_id += 1

        async def _run() -> tuple[str, float]:
            t0 = time.perf_counter()
            text, _ = await self._asr.transcribe(
                audio,
                language=self._language,
                dictionary=self._dictionary,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if text and not self._cancelled:
                self._utterances[utt_id] = text
                if self._on_segment is not None:
                    partial = join_segments(
                        [self._utterances[k] for k in sorted(self._utterances)]
                    )
                    await self._on_segment(utt_id, partial)
            return text, elapsed_ms

        task = asyncio.create_task(_run())
        self._utterance_tasks.append((utt_id, task))

    async def append_pcm16(self, data: bytes) -> None:
        """Ingest raw 16 kHz mono Int16 PCM bytes and emit VAD/ASR updates."""
        if self._cancelled:
            return
        samples = pcm16_bytes_to_float32(data)
        if samples.size == 0:
            return

        self._raw_chunks.append(samples)
        self._total_samples += samples.size
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms >= self._config.rms_silence_floor:
            self._has_signal = True

        for event in self._segmenter.process_chunk(samples):
            if event.kind in ("speech_started", "speech_stopped"):
                if self._on_speech_state is not None:
                    await self._on_speech_state(
                        "speech.started" if event.kind == "speech_started" else "speech.stopped"
                    )
            elif event.kind == "utterance" and event.audio is not None:
                self._schedule_utterance(event.audio)

    async def cancel(self) -> None:
        """Abort the active session and cancel pending ASR tasks."""
        self._cancelled = True
        for _, task in self._utterance_tasks:
            task.cancel()
        if self._utterance_tasks:
            await asyncio.gather(*(t for _, t in self._utterance_tasks), return_exceptions=True)

    async def finish(self) -> SessionFinalResult:
        """Pad trailing silence, flush final utterance, await ASR, and run LLM cleanup."""
        t_finish_start = time.perf_counter()
        duration_ms = (self._total_samples * 1000.0) / VAD_SAMPLE_RATE

        if self._cancelled or duration_ms < MIN_DICTATION_DURATION_MS or not self._has_signal:
            return SessionFinalResult(
                raw_text="",
                text="",
                duration_ms=duration_ms,
                asr_ms=0.0,
                cleanup_ms=0.0,
                total_finish_ms=(time.perf_counter() - t_finish_start) * 1000.0,
                recording_id=None,
            )

        # Append trailing silence pad (mirrors ChatGPT 250ms zero-PCM flush) so last syllable isn't clipped
        pad_samples = round(self._config.trailing_silence_pad_ms * VAD_SAMPLE_RATE / 1000.0)
        if pad_samples > 0:
            pad = np.zeros(pad_samples, dtype=np.float32)
            for event in self._segmenter.process_chunk(pad):
                if event.kind == "utterance" and event.audio is not None:
                    self._schedule_utterance(event.audio)

        tail = self._segmenter.flush()
        if tail is not None and tail.size > 0:
            if pad_samples > 0:
                tail = np.concatenate([tail, np.zeros(pad_samples, dtype=np.float32)])
            self._schedule_utterance(tail)

        # Fallback: if signal was detected but VAD didn't trigger any segment (e.g. soft/short command),
        # transcribe the full buffered recording rather than dropping user speech.
        if not self._utterance_tasks and self._raw_chunks:
            full_audio = np.concatenate(self._raw_chunks)
            if pad_samples > 0:
                full_audio = np.concatenate([full_audio, np.zeros(pad_samples, dtype=np.float32)])
            self._schedule_utterance(full_audio)

        asr_ms = 0.0
        for utt_id, task in self._utterance_tasks:
            text, elapsed_ms = await task
            asr_ms += elapsed_ms
            if text:
                self._utterances[utt_id] = text

        raw_text = join_segments([self._utterances[k] for k in sorted(self._utterances)])
        if not raw_text:
            return SessionFinalResult(
                raw_text="",
                text="",
                duration_ms=duration_ms,
                asr_ms=asr_ms,
                cleanup_ms=0.0,
                total_finish_ms=(time.perf_counter() - t_finish_start) * 1000.0,
                recording_id=None,
            )

        cleanup_ms = 0.0
        final_text = raw_text
        if self._cleanup_enabled:
            if self._on_cleaning is not None:
                await self._on_cleaning(raw_text)
            t_clean = time.perf_counter()
            final_text = await self._cleanup.clean(
                raw_text,
                surrounding_text=self._surrounding_text,
                dictionary=self._dictionary,
            )
            cleanup_ms = (time.perf_counter() - t_clean) * 1000.0

        recording_id: str | None = None
        wav_path_str: str | None = None
        if self._config.save_recordings and self._raw_chunks:
            recording_id = uuid.uuid4().hex[:12]
            wav_bytes = float32_to_wav_bytes(np.concatenate(self._raw_chunks))
            wav_file = self._paths.recordings_dir / f"{int(time.time())}-{recording_id}.wav"
            atomic_write_bytes(wav_file, wav_bytes)
            wav_path_str = str(wav_file)

        entry_id = recording_id or uuid.uuid4().hex[:12]
        append_history_item(
            self._paths,
            {
                "id": entry_id,
                "created_at_ms": int(time.time() * 1000),
                "duration_ms": round(duration_ms, 1),
                "raw_text": raw_text,
                "text": final_text,
                "asr_ms": round(asr_ms, 1),
                "cleanup_ms": round(cleanup_ms, 1),
                "language": self._language or "auto",
                "wav_path": wav_path_str,
            },
            max_items=self._config.max_history_items,
        )

        return SessionFinalResult(
            raw_text=raw_text,
            text=final_text,
            duration_ms=duration_ms,
            asr_ms=asr_ms,
            cleanup_ms=cleanup_ms,
            total_finish_ms=(time.perf_counter() - t_finish_start) * 1000.0,
            recording_id=recording_id,
        )
