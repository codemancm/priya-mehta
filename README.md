# Priya Mehta — AI News Avatar Studio

**Priya Mehta** is the photorealistic Indian-American news presenter avatar for the Ogeam News YouTube channel.

Fully open-source pipeline: **Text → Voice (Qwen3-TTS) → Talking Video (LongCat-Video-Avatar 1.6)**

## Polished Gradio App (Recommended)

```bash
pip install -r requirements_gradio.txt
python gradio_app.py
```

Open http://localhost:7860

**Features**:
- Beautiful multi-tab interface
- One-click voice cloning of Priya Mehta using the reference sample
- Full pipeline tab that generates voice + prepares LongCat config + run instructions
- Pre-loaded reference image and audio
- Soft modern theme

## Official Sources

- **Avatar**: [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) + [weights](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
- **TTS**: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) + [1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

## Manual Scripts

- Voice only: `tts/generate_priya_voice.py`
- Assets: `priya_assets/`
- Sample config: `examples/priya_single_avatar.json`

## Full Pipeline Steps

1. Use the Gradio app (or `tts/` scripts) to generate voice.
2. Run LongCat-Video-Avatar 1.6 with the generated audio + desk image.

---

Built on Meituan LongCat + Alibaba Qwen open-source models.
