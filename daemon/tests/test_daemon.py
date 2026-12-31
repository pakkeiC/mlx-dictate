"""Unit and integration tests for mlx-dictate-daemon."""

from __future__ import annotations

import asyncio
import io
import json
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlx_dictate_daemon.asr import clean_asr_output, join_segments, map_language
from mlx_dictate_daemon.cleanup import (
    MLXCleanupEngine,
    OMLXCleanupEngine,
    build_cleanup_user_input,
    postprocess_llm_output,
)
from mlx_dictate_daemon.config import (
    DaemonConfig,
    StoragePaths,
    append_history_item,
    load_config,
    load_dictionary,
    load_history,
    resolve_omlx_api_key,
    save_dictionary,
)
from mlx_dictate_daemon.server import DaemonState, create_app
from mlx_dictate_daemon.session import float32_to_wav_bytes
from mlx_dictate_daemon.vad import (
    SileroVAD,
    StreamingUtteranceSegmenter,
    VAD_SAMPLE_RATE,
    split_long_audio_at_silence,
)


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = VAD_SAMPLE_RATE) -> bytes:
    return float32_to_wav_bytes(samples, sample_rate=sample_rate)


def test_config_dictionary_and_history_persistence(tmp_path: Path) -> None:
    paths = StoragePaths(base_dir=tmp_path)
    cfg = load_config(paths)
    assert isinstance(cfg, DaemonConfig)
    assert cfg.cleanup_enabled is True
    assert cfg.language == "auto"
    assert cfg.asr_model == "mlx-community/Qwen3-ASR-1.7B-8bit"
    assert paths.config_path.exists()

    # Dictionary creates template on first load
    assert load_dictionary(paths) == []
    assert paths.dictionary_path.exists()

    saved = save_dictionary(paths, ["  MLXDictate ", "# comment", "MLXDictate", "Qwen3-ASR", "  "])
    assert saved == ["MLXDictate", "Qwen3-ASR"]
    assert load_dictionary(paths) == ["MLXDictate", "Qwen3-ASR"]

    # History appends and trims to max_items
    for i in range(5):
        append_history_item(paths, {"id": str(i), "text": f"msg {i}"}, max_items=3)
    items = load_history(paths, limit=10)
    assert [it["id"] for it in items] == ["4", "3", "2"]


def test_asr_language_mapping_and_segment_joining() -> None:
    assert map_language("auto") is None
    assert map_language(None) is None
    assert map_language("Cantonese") == "Cantonese"
    assert map_language("yue") == "Cantonese"
    assert map_language("English") == "English"

    assert clean_asr_output("language Cantonese<asr_text>你好呀") == ("你好呀", "Cantonese")
    assert clean_asr_output("language None<asr_text>") == ("", None)
    assert clean_asr_output("  hello world ") == ("hello world", None)

    assert join_segments(["你好呀", "今日天氣好"]) == "你好呀今日天氣好"
    assert join_segments(["Hello", "world"]) == "Hello world"
    assert join_segments(["今日用", "MLXDictate"]) == "今日用 MLXDictate"


def test_cleanup_prompt_and_postprocess() -> None:
    user_input = build_cleanup_user_input(
        "um hello world",
        "Previous paragraph",
        ["MLXDictate", "Qwen3-ASR"],
    )
    assert "Surrounding text:\nPrevious paragraph" in user_input
    assert "MLXDictate\nQwen3-ASR" in user_input
    assert "Transcript:\num hello world" in user_input

    assert postprocess_llm_output("<think>reasoning</think>\nHello world.", "raw") == "Hello world."
    assert postprocess_llm_output('"Hello world."', "raw") == "Hello world."
    assert postprocess_llm_output("   ", "fallback raw") == "fallback raw"


def test_split_long_audio_at_silence() -> None:
    sr = VAD_SAMPLE_RATE
    # 4 seconds total: loud (0..1.8s), dead silence (1.8..2.2s), loud (2.2..4.0s), max_chunk=2.5s
    t = np.linspace(0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * math.pi * 440.0 * t)
    audio[int(1.8 * sr) : int(2.2 * sr)] = 0.0

    chunks = split_long_audio_at_silence(audio, sample_rate=sr, max_chunk_sec=2.5)
    assert len(chunks) == 2
    cut_sec = len(chunks[0]) / sr
    assert 1.75 <= cut_sec <= 2.25


def test_silero_vad_distinguishes_silence_and_speech(tmp_path: Path) -> None:
    # Reuse cached silero model if present to avoid redundant downloads, else download into tmp_path
    default_vad = StoragePaths().vad_model_path
    model_path = default_vad if default_vad.exists() else (tmp_path / "silero_vad.onnx")
    vad = SileroVAD(model_path)

    silence = np.zeros(512, dtype=np.float32)
    silence_probs = [vad.speech_probability(silence) for _ in range(5)]
    assert max(silence_probs) < 0.2

    # If macOS `say` + `ffmpeg` exist, verify real synthesized human speech triggers > 0.5 probability
    if shutil.which("say") and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as td:
            aiff = Path(td) / "speech.aiff"
            wav = Path(td) / "speech.wav"
            subprocess.run(
                ["say", "-o", str(aiff), "Testing local speech detection with Silero VAD."],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-f", "s16le", str(wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pcm = np.frombuffer(wav.read_bytes(), dtype="<i2").astype(np.float32) / 32768.0

        segmenter = StreamingUtteranceSegmenter(vad, threshold=0.5, silence_duration_ms=300)
        events = []
        for idx in range(0, len(pcm), 1600):
            events.extend(segmenter.process_chunk(pcm[idx : idx + 1600]))
        tail = segmenter.flush()
        kinds = [e.kind for e in events]
        assert "speech_started" in kinds
        assert ("utterance" in kinds) or (tail is not None and tail.size > 0)


def test_fastapi_endpoints_and_websocket_mocked_models(tmp_path: Path) -> None:
    paths = StoragePaths(base_dir=tmp_path)
    default_vad = StoragePaths().vad_model_path
    if default_vad.exists():
        paths.ensure_dirs()
        shutil.copy2(default_vad, paths.vad_model_path)

    state = DaemonState(paths=paths, preload_models=False)
    state.vad = SileroVAD(paths.vad_model_path)
    state.asr.is_loaded  # property check
    state.asr._model = object()
    state.asr._model_id = state.config.asr_model
    state.asr.transcribe = AsyncMock(return_value=("um hello MLX dictate", "English"))

    state.cleanup._model_id = state.active_cleanup_model
    if isinstance(state.cleanup, OMLXCleanupEngine):
        state.cleanup._ready = True
    else:
        state.cleanup._model = object()
        state.cleanup._tokenizer = object()
    state.cleanup.clean = AsyncMock(return_value="Hello MLXDictate.")
    state.status = "ready"
    state.detail = "Ready"

    app = create_app(state)
    with TestClient(app) as client:
        # 1. Health
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ready"

        # 2. Config & Dictionary
        r = client.put("/dictionary", json={"entries": ["MLXDictate"]})
        assert r.status_code == 200
        assert r.json()["entries"] == ["MLXDictate"]

        r = client.put("/config", json={"language": "Cantonese", "cleanup_enabled": True})
        assert r.status_code == 200
        assert r.json()["language"] == "Cantonese"

        # 3. HTTP /transcribe fallback
        t = np.linspace(0, 1.0, VAD_SAMPLE_RATE, endpoint=False, dtype=np.float32)
        wav = _make_wav_bytes(0.2 * np.sin(2 * math.pi * 220.0 * t))
        r = client.post(
            "/transcribe",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={"surrounding_text": "Editor context"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["raw_text"] == "um hello MLX dictate"
        assert body["text"] == "Hello MLXDictate."

        # 4. WebSocket /ws/dictate
        pcm = (np.clip(0.2 * np.sin(2 * math.pi * 220.0 * t), -1.0, 1.0) * 32767.0).astype("<i2")
        pcm_bytes = pcm.tobytes()

        with client.websocket_connect("/ws/dictate") as ws:
            ws.send_json(
                {
                    "type": "session.start",
                    "session_id": "test-ws-1",
                    "language": "auto",
                    "cleanup_enabled": True,
                    "surrounding_text": "Notes buffer",
                }
            )
            started = ws.receive_json()
            assert started == {"type": "session.started", "session_id": "test-ws-1"}

            # Stream in 2048-sample chunks
            chunk_bytes = 2048 * 2
            for i in range(0, len(pcm_bytes), chunk_bytes):
                ws.send_bytes(pcm_bytes[i : i + chunk_bytes])

            ws.send_json({"type": "session.stop"})
            received = []
            while True:
                msg = ws.receive_json()
                received.append(msg)
                if msg["type"] == "transcript.final":
                    break

            final_msg = received[-1]
            assert final_msg["type"] == "transcript.final"
            assert final_msg["raw_text"] == "um hello MLX dictate"
            assert final_msg["text"] == "Hello MLXDictate."
            assert final_msg["recording_id"] is not None

        # 5. History includes both transcriptions
        hist = client.get("/history").json()["items"]
        assert len(hist) == 2
        assert hist[0]["text"] == "Hello MLXDictate."


def test_resolve_omlx_api_key_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"auth": {"api_key": "from-file-key"}}), encoding="utf-8")

    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    assert resolve_omlx_api_key(DaemonConfig(), settings_path=settings_file) == "from-file-key"

    monkeypatch.setenv("OMLX_API_KEY", "from-env-key")
    assert resolve_omlx_api_key(DaemonConfig(), settings_path=settings_file) == "from-env-key"

    cfg_explicit = DaemonConfig(omlx_api_key="from-config-key")
    assert resolve_omlx_api_key(cfg_explicit, settings_path=settings_file) == "from-config-key"


def test_omlx_cleanup_engine_success_and_fallback() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen3.5-9B-mlx-lm-mxfp4"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((str(request.url), dict(request.headers), body))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think>internal</think>\nHello MLXDictate!",
                            }
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def _run_success() -> None:
        engine = OMLXCleanupEngine(
            base_url="http://127.0.0.1:8000",
            api_key="secret-token",
            transport=httpx.MockTransport(handler),
        )
        await engine.load("Qwen3.5-9B-mlx-lm-mxfp4")
        assert engine.is_loaded is True
        assert engine.model_id == "Qwen3.5-9B-mlx-lm-mxfp4"

        cleaned = await engine.clean(
            "um hello mlx dictate",
            surrounding_text="Context before cursor",
            dictionary=["MLXDictate"],
        )
        assert cleaned == "Hello MLXDictate!"
        await engine.close()

    asyncio.run(_run_success())

    assert len(captured_requests) == 1
    url, headers, payload = captured_requests[0]
    assert url == "http://127.0.0.1:8000/v1/chat/completions"
    assert headers.get("authorization") == "Bearer secret-token"
    assert payload["model"] == "Qwen3.5-9B-mlx-lm-mxfp4"
    assert payload["temperature"] == 0.0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "MLXDictate" in payload["messages"][1]["content"]

    def failing_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async def _run_fallback() -> None:
        engine = OMLXCleanupEngine(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(failing_handler),
        )
        # Startup load must be non-fatal even when oMLX is offline
        await engine.load("Qwen3.5-9B-mlx-lm-mxfp4")
        assert engine.is_loaded is True
        # Cleanup falls back to raw transcript without raising
        result = await engine.clean("keep my raw transcript")
        assert result == "keep my raw transcript"
        await engine.close()

    asyncio.run(_run_fallback())


def test_daemon_provider_switching_via_config(tmp_path: Path) -> None:
    paths = StoragePaths(base_dir=tmp_path)
    state = DaemonState(paths=paths, preload_models=False)
    assert isinstance(state.cleanup, MLXCleanupEngine)
    assert state.active_cleanup_model == state.config.cleanup_model

    app = create_app(state)
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["cleanup_provider"] == "local"
        assert r.json()["cleanup_model"] == state.config.cleanup_model

        r = client.put(
            "/config",
            json={"cleanup_provider": "omlx", "omlx_model": "Qwen3-14B-4bit"},
        )
        assert r.status_code == 200
        assert isinstance(state.cleanup, OMLXCleanupEngine)
        assert state.active_cleanup_model == "Qwen3-14B-4bit"

        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["cleanup_provider"] == "omlx"
        assert r.json()["cleanup_model"] == "Qwen3-14B-4bit"

        r = client.put("/config", json={"cleanup_provider": "local"})
        assert r.status_code == 200
        assert isinstance(state.cleanup, MLXCleanupEngine)
        assert state.active_cleanup_model == state.config.cleanup_model
