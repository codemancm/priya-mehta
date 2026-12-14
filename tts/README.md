# Qwen3-TTS for Priya Mehta Voice

Use **Qwen3-TTS** (Apache 2.0) to clone Priya Mehta’s voice from the sample audio and generate new news scripts locally. Then feed the generated audio into LongCat-Video-Avatar 1.6.

## Official Sources

- GitHub: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- Hugging Face: [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (recommended for voice clone)
- Paper: https://arxiv.org/abs/2601.15621

## Quick Setup

```bash
# Isolated environment recommended
conda create -n qwen3-tts python=3.12 -y
conda activate qwen3-tts

pip install -U qwen-tts
# Optional but recommended for lower VRAM
pip install -U flash-attn --no-build-isolation
```

## Clone Priya’s Voice & Generate Speech

The existing sample (`../priya_assets/priya_intro_sample.mp3`) + transcript can be used as the reference.

See `generate_priya_voice.py` for a ready-to-run example.

### Recommended model
- **1.7B-Base** — best clone quality (~5–6 GB VRAM)
- **0.6B-Base** — faster / lower VRAM if needed

## Workflow

1. Run Qwen3-TTS to generate a new `.wav` / `.mp3` from a news script.
2. Update `examples/priya_single_avatar.json` → `audio_path` to the new file.
3. Run LongCat-Video-Avatar 1.6 as before.

This gives you a fully open-source pipeline: text → Priya voice (Qwen3-TTS) → talking video (LongCat 1.6).
