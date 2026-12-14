# Qwen3-TTS for Priya Mehta Voice

Standalone scripts for cloning Priya Mehta’s voice with **Qwen3-TTS** (Apache 2.0).

> **Recommended**: Use the main Gradio studio (`../gradio_app.py`) instead.  
> It already handles voice generation + automatic video generation in one click.

## Official Sources

- GitHub: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- Hugging Face: [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
- Paper: https://arxiv.org/abs/2601.15621

## Quick Setup (if running standalone)

```bash
conda create -n qwen3-tts python=3.12 -y
conda activate qwen3-tts
pip install -U qwen-tts
pip install -U flash-attn --no-build-isolation   # optional
```

## Generate Speech

```bash
python generate_priya_voice.py --text "Good evening, and welcome to Ogeam News."
# or
python generate_priya_voice.py --text-file path/to/script.txt
```

The script uses the reference audio + transcript already in `../priya_assets/`.

## Recommended model
- **1.7B-Base** — best clone quality (~5–6 GB VRAM)
- **0.6B-Base** — faster / lower VRAM

For the full voice + video pipeline, go back to the root and run `python gradio_app.py`.
