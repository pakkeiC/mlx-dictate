# MLXDictate

100% free, local, offline macOS menu-bar dictation powered by **Apple MLX** (`Qwen3-ASR-1.7B-8bit` for English + Cantonese ASR and `Qwen3-4B-Instruct-2507-4bit` for LLM cleanup), paired with low-latency capture and insertion UX inspired by ChatGPT Desktop dictation.

## Architecture

```text
[Option + ` (CGEventTap)]
        │
        ▼
[Swift Menu-Bar App (MLXDictate.app)]
  ├── CoreAudio Route Guard: preserves AirPods/BT A2DP by preferring Built-In Mic when BT audio is playing
  ├── Pre-warmed AVAudioEngine (16 kHz mono PCM16) + 2-frame Bluetooth warmup gate
  ├── Floating non-activating pill + 20th-percentile adaptive noise-floor waveform
  ├── Reads surrounding editor context via AXUIElement (up to 2,000 chars)
  └── Inserts final text via AX MenuBar Paste (Cmd+V fallback) & restores clipboard after 700ms
        │
        ▼  ws://127.0.0.1:18421/ws/dictate  (+ POST /transcribe WAV fallback)
[Python MLX Daemon (daemon/)]
  ├── Silero VAD (ONNX CPU): segments utterances live (300ms pre-roll, 500ms pause) + 250ms trailing silence pad
  ├── Single-thread Metal GPU Executor (serializes MLX GPU calls safely)
  ├── ASR: mlx-community/Qwen3-ASR-1.7B-8bit (or 0.6B-8bit) via mlx-audio
  └── LLM Cleanup (pluggable, ON by default):
        ├── local: mlx-community/Qwen3-4B-Instruct-2507-4bit via mlx-lm
        └── omlx:  delegates /v1/chat/completions to a local oMLX server (shared RAM + KV cache)
```

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4, 16 GB+ unified memory recommended; ~5 GB RAM with 1.7B ASR + 4B cleanup loaded)
- macOS 14+ (Sonoma or newer)
- Swift toolchain (`xcode-select --install` or Xcode)
- `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

## Build & Run

1. Install daemon dependencies:
   ```bash
   cd daemon
   uv sync
   ```
2. Build `dist/MLXDictate.app`:
   ```bash
   ./scripts/build-app.sh
   ```
3. Launch the app:
   ```bash
   ./scripts/run-dev.sh
   ```
   *(First launch downloads `silero_vad.onnx`, `Qwen3-ASR-1.7B-8bit`, and `Qwen3-4B-Instruct-2507-4bit` from Hugging Face into `~/.cache/huggingface` and `~/.mlx-dictate/models/`.)*

## One-Time macOS Permissions

Grant both permissions under **System Settings → Privacy & Security** so global hotkeys and pasting work everywhere:

1. **Microphone** — capture audio locally.
2. **Accessibility** — detect `Option + \`` globally, read focused surrounding text for better cleanup, and trigger MenuBar Paste at your cursor.

## Usage

- **Press `Option + \`` (`⌥\``)** anywhere (Terminal, Cursor, Chrome, Notes, Slack) to start recording.
- Speak naturally in **English**, **Cantonese (廣東話)**, or **mixed EN/Cantonese**.
- **Press `Option + \`` again** to stop, clean up, and insert the text right at your cursor.
- **Press `Escape`** while recording to cancel without inserting.
- Use the menu bar icon (`waveform.circle`) to:
  - Toggle **LLM Cleanup** on/off (on by default)
  - Switch language (`Auto (English + Cantonese)`, `Cantonese`, `English`)
  - Switch ASR model (`Qwen3-ASR 1.7B 8-bit` vs `Qwen3-ASR 0.6B 8-bit`)
  - Edit your **Custom Dictionary** (`~/.mlx-dictate/dictionary.txt`, up to 100 exact spellings/terms/symbols)
  - Copy any of your **Recent Transcriptions**

## Optional: Offload LLM Cleanup to oMLX

If you already run [oMLX](https://omlx.ai) locally, you can offload transcript cleanup to oMLX while keeping ASR in-process for low-latency streaming. This avoids pinning a duplicate 4B LLM in memory and benefits from oMLX's prefix/KV cache and automatic memory management.

Edit `~/.mlx-dictate/config.json` (or update via `PUT /config`):

```json
{
  "cleanup_provider": "omlx",
  "omlx_base_url": "http://127.0.0.1:8000",
  "omlx_model": "Qwen3.5-9B-mlx-lm-mxfp4"
}
```

API keys are resolved automatically in order: `omlx_api_key` in `config.json` → `OMLX_API_KEY` env var → `auth.api_key` in `~/.omlx/settings.json`. If oMLX is offline or times out, MLXDictate safely falls back to the raw ASR transcript.

## Installing for Daily Use (Stable Release)

To keep macOS Accessibility permissions intact across rebuilds, sign with a persistent Keychain code-signing certificate (or Apple Developer ID) instead of ad-hoc signing:

```bash
MLX_DICTATE_CODESIGN_IDENTITY="Your Signing Cert" ./scripts/build-app.sh
cp -R dist/MLXDictate.app /Applications/MLXDictate.app
```

Then add `/Applications/MLXDictate.app` under **System Settings → General → Login Items**.

## Data Directory (`~/.mlx-dictate/`)

- `config.json` — persisted settings
- `dictionary.txt` — canonical terms, names, paths, and code symbols
- `history.jsonl` — recent transcription metadata
- `recordings/` — local WAV captures (disable via `save_recordings: false` in `config.json`)
- `daemon.log` — backend logs

## Troubleshooting

- **`⌥\`` doesn't trigger:** Ensure `MLXDictate.app` is enabled under *Privacy & Security → Accessibility*. If you rebuilt the `.app`, toggle the Accessibility checkbox off and back on because the ad-hoc signature changed.
- **First startup takes a minute:** Hugging Face downloads ~3.8–4.5 GB of quantized MLX weights on first launch; subsequent launches load from cache in seconds.
- **Check daemon health manually:**
  ```bash
  curl http://127.0.0.1:18421/health
  ```
