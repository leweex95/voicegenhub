# Kaggle GPU generation

VoiceGenHub can run Qwen 3 TTS and Chatterbox on a Kaggle GPU. Kaggle is an
execution backend, not a TTS provider: provider code only adapts the request and
supplies a runner template, while `kaggle-gpu-connector` handles deployment,
kernel selection, queue retries, cancellation, logs, and output download.

## Prerequisites

1. Install the optional backend:

   ```bash
   pip install 'voicegenhub[kaggle]'
   # or, in a source checkout: poetry install -E kaggle
   ```

2. Configure Kaggle credentials at `~/.kaggle/kaggle.json` (Windows:
   `%USERPROFILE%\.kaggle\kaggle.json`) or via Kaggle's supported environment
   variables. Credentials stay on your machine.

3. Enable internet access in your Kaggle account (phone verification) so the
   runner can install its model dependencies.

## Choosing the backend

| Command | Meaning |
|---------|---------|
| `--provider qwen-kaggle` | Qwen 3 TTS on Kaggle |
| `--provider chatterbox-kaggle` | Chatterbox on Kaggle |
| `--provider qwen --gpu t4` | Same Qwen backend; `t4` = `nvidia-t4-x2` |
| `--provider qwen --gpu p100` | Same Qwen backend; `p100` = `nvidia-p100` |
| `--local` (alias `--cpu`) | Force local execution instead of Kaggle |

The default accelerator is `nvidia-t4-x2`; override it with
`VOICEGENHUB_KAGGLE_ACCELERATOR`. Each synthesis request creates one kernel run,
so batching many tiny segments is not recommended.

## Qwen 3 TTS examples

```bash
# CustomVoice with a predefined speaker
voicegenhub synthesize "Hello from a Kaggle GPU" \
  --provider qwen-kaggle --voice Ryan --language en --output hello.wav

# VoiceDesign (requires the VoiceDesign model)
voicegenhub synthesize "A warm, gentle female voice" \
  --provider qwen-kaggle \
  --generation-mode voice_design \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --instruct "Warm, gentle young female, Chinese native" \
  --language zh --output designed.wav

# Voice cloning (a Base model is selected automatically when --model is omitted)
voicegenhub synthesize "This is my cloned voice." \
  --provider qwen-kaggle \
  --generation-mode voice_clone \
  --ref-audio /path/to/voice.wav \
  --ref-text "optional transcript of the reference audio" \
  --instruct "speak calmly and clearly" \
  --output cloned.wav
```

Kaggle caps notebook source at 1 MB, so reference clips should be short
(roughly 3-10 seconds). If the clip is too large, the file is missing, or an
incompatible model is selected for cloning, the command fails locally with the
exact flag or model to use before submitting a kernel.

Other useful Qwen flags: `--model`, `-v/--voice`, `--instruct`, `--ref-text`,
`--seed` (default 42), `--temperature` (default 0.7). `--generation-mode` also
accepts `--mode` as an alias.

## Chatterbox example

```bash
voicegenhub synthesize "Hello from Chatterbox on Kaggle" \
  --provider chatterbox-kaggle --voice chatterbox-default --output hello.wav
```

Chatterbox on Kaggle supports emotion control (`--exaggeration`,
`--cfg-weight`) and multilingual voices (`chatterbox-<lang>`). Voice cloning
via `--audio-prompt` is not available on the Kaggle backend; use the local
provider for that.

## Configuration

| Variable | Purpose |
|----------|---------|
| `VOICEGENHUB_KAGGLE_ACCELERATOR` | Default accelerator (`nvidia-t4-x2`) |
| `VOICEGENHUB_QWEN_KERNEL_ID` | Qwen notebook ID (default `yourname/voicegenhub-qwen`) |
| `VOICEGENHUB_QWEN_KERNEL_IDS` | Extra Qwen notebook IDs, comma separated |
| `VOICEGENHUB_QWEN_KAGGLE_DTYPE` | Remote dtype (`float16` by default) |
| `VOICEGENHUB_CHATTERBOX_BACKEND` / kernel variables | See the README Chatterbox section |

See `README.md` for the complete CLI flag tables and local-provider options.
