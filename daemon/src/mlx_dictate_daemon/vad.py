"""Silero VAD (ONNX Runtime) and streaming utterance segmentation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort

from .config import atomic_write_bytes

SILERO_VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
)
VAD_SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64


def ensure_silero_model(model_path: Path) -> Path:
    """Download silero_vad.onnx atomically if missing from *model_path*."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(SILERO_VAD_URL)
        resp.raise_for_status()
        if len(resp.content) < 100_000:
            raise RuntimeError(f"Downloaded Silero VAD model unexpectedly small ({len(resp.content)} bytes)")
        atomic_write_bytes(model_path, resp.content)
    return model_path


class SileroVAD:
    """Lightweight ONNX wrapper around Silero VAD v5/v6 (16 kHz, 512-sample frames)."""

    def __init__(self, model_path: Path) -> None:
        resolved = ensure_silero_model(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inputs = {inp.name: inp for inp in self._session.get_inputs()}
        self._input_name = self._pick_name(inputs, ("input",))
        self._state_name = self._pick_name(inputs, ("state", "h"))
        self._sr_name = self._pick_name(inputs, ("sr",), optional=True)

        sr_shape = inputs[self._sr_name].shape if self._sr_name else None
        if sr_shape is not None and len(sr_shape) == 0:
            self._sr_tensor = np.array(VAD_SAMPLE_RATE, dtype=np.int64)
        else:
            self._sr_tensor = np.array([VAD_SAMPLE_RATE], dtype=np.int64)

        outputs = [out.name for out in self._session.get_outputs()]
        self._output_name = outputs[0]
        self._state_out_name = outputs[1] if len(outputs) > 1 else None

        self.reset()

    @staticmethod
    def _pick_name(
        inputs: dict[str, ort.NodeArg], candidates: tuple[str, ...], *, optional: bool = False
    ) -> str | None:
        for cand in candidates:
            if cand in inputs:
                return cand
        for cand in candidates:
            for key in inputs:
                if cand in key.lower():
                    return key
        if optional:
            return None
        raise RuntimeError(f"Unexpected Silero ONNX input names: {list(inputs.keys())}")

    def reset(self) -> None:
        """Reset LSTM hidden state and rolling 64-sample lookback context."""
        self._context = np.zeros(VAD_CONTEXT_SAMPLES, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def speech_probability(self, frame_512: np.ndarray) -> float:
        """Return speech probability in [0, 1] for one 512-sample 16 kHz float32 frame."""
        if frame_512.shape != (VAD_WINDOW_SAMPLES,):
            raise ValueError(f"Expected frame shape ({VAD_WINDOW_SAMPLES},), got {frame_512.shape}")
        x = np.concatenate([self._context, frame_512]).astype(np.float32, copy=False)[None, :]
        feeds: dict[str, np.ndarray] = {
            self._input_name: x,
            self._state_name: self._state,
        }
        if self._sr_name is not None:
            feeds[self._sr_name] = self._sr_tensor

        results = self._session.run(None, feeds)
        prob = float(np.asarray(results[0]).reshape(-1)[0])
        if self._state_out_name is not None and len(results) > 1:
            self._state = np.asarray(results[1], dtype=np.float32)
        self._context = frame_512[-VAD_CONTEXT_SAMPLES:].copy()
        return prob


@dataclass
class VADEvent:
    """Events emitted by StreamingUtteranceSegmenter."""

    kind: str  # "speech_started" | "speech_stopped" | "utterance"
    audio: np.ndarray | None = None


class StreamingUtteranceSegmenter:
    """Segments continuous 16 kHz mono float32 audio into utterances using Silero VAD."""

    def __init__(
        self,
        vad: SileroVAD,
        *,
        threshold: float = 0.5,
        prefix_padding_ms: int = 300,
        silence_duration_ms: int = 500,
        max_utterance_duration_ms: int = 25000,
    ) -> None:
        self._vad = vad
        self._vad.reset()
        self._threshold = threshold
        self._frame_ms = VAD_WINDOW_SAMPLES * 1000.0 / VAD_SAMPLE_RATE  # 32.0 ms
        self._pre_frames_limit = max(1, round(prefix_padding_ms / self._frame_ms))
        self._silence_frames_limit = max(1, round(silence_duration_ms / self._frame_ms))
        self._max_speech_frames = max(10, round(max_utterance_duration_ms / self._frame_ms))

        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=self._pre_frames_limit)
        self._speech_frames: list[np.ndarray] = []
        self._in_speech = False
        self._trailing_silence_frames = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process_chunk(self, samples: np.ndarray) -> list[VADEvent]:
        """Consume arbitrary-length 16 kHz mono float32 audio and emit VAD events."""
        if samples.size == 0:
            return []
        buf = (
            samples.astype(np.float32, copy=False)
            if self._pending.size == 0
            else np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        )

        events: list[VADEvent] = []
        offset = 0
        total = len(buf)
        while total - offset >= VAD_WINDOW_SAMPLES:
            frame = buf[offset : offset + VAD_WINDOW_SAMPLES]
            offset += VAD_WINDOW_SAMPLES
            prob = self._vad.speech_probability(frame)
            is_speech = prob >= self._threshold

            if not self._in_speech:
                if is_speech:
                    self._in_speech = True
                    self._trailing_silence_frames = 0
                    self._speech_frames = [*self._pre_buffer, frame]
                    self._pre_buffer.clear()
                    events.append(VADEvent(kind="speech_started"))
                else:
                    self._pre_buffer.append(frame)
            else:
                self._speech_frames.append(frame)
                if is_speech:
                    self._trailing_silence_frames = 0
                else:
                    self._trailing_silence_frames += 1

                if (
                    self._trailing_silence_frames >= self._silence_frames_limit
                    or len(self._speech_frames) >= self._max_speech_frames
                ):
                    utterance = np.concatenate(self._speech_frames)
                    self._speech_frames = []
                    self._trailing_silence_frames = 0
                    self._in_speech = False
                    events.append(VADEvent(kind="speech_stopped"))
                    events.append(VADEvent(kind="utterance", audio=utterance))

        self._pending = buf[offset:].copy() if offset < total else np.zeros(0, dtype=np.float32)
        return events

    def flush(self) -> np.ndarray | None:
        """Flush any active in-progress speech segment (including sub-frame tail) on stop."""
        if not self._in_speech and not self._speech_frames:
            self._pending = np.zeros(0, dtype=np.float32)
            return None

        parts = list(self._speech_frames)
        if self._pending.size > 0:
            parts.append(self._pending)
        self._speech_frames = []
        self._pending = np.zeros(0, dtype=np.float32)
        self._trailing_silence_frames = 0
        self._in_speech = False
        if not parts:
            return None
        return np.concatenate(parts)


def split_long_audio_at_silence(
    audio: np.ndarray,
    sample_rate: int = VAD_SAMPLE_RATE,
    max_chunk_sec: float = 300.0,
) -> list[np.ndarray]:
    """Split long audio into <= max_chunk_sec pieces by cutting at the quietest 20ms pause.

    Mirrors ChatGPT's client-side `Slyv` silence-aware splitter: scans backward up to 1s
    from the target cut boundary in 20ms windows and splits at minimum energy.
    """
    if audio.size == 0:
        return []
    max_samples = max(sample_rate, int(round(max_chunk_sec * sample_rate)))
    total = len(audio)
    if total <= max_samples:
        return [audio]

    window = max(1, round(0.02 * sample_rate))
    chunks: list[np.ndarray] = []
    start = 0
    while start < total:
        remaining = total - start
        if remaining <= max_samples:
            chunks.append(audio[start:])
            break
        num_parts = (remaining + max_samples - 1) // max_samples
        target = start + (remaining + num_parts - 1) // num_parts
        low_bound = max(start + sample_rate, target - sample_rate)

        best_cut = target
        best_energy = float("inf")
        pos = target
        while pos >= low_bound and pos - window >= start:
            seg = audio[pos - window : pos]
            energy = float(np.dot(seg, seg))
            if energy < best_energy:
                best_energy = energy
                best_cut = pos - window // 2
            if energy == 0.0:
                break
            pos -= window

        best_cut = max(best_cut, start + sample_rate)
        chunks.append(audio[start:best_cut])
        start = best_cut

    return chunks
