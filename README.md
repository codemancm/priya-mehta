# Priya Mehta — AI News Anchor Studio

**One-step open-source pipeline**: paste a script → voice is generated → video is generated automatically.

## Run the Studio

```bash
pip install -r requirements_gradio.txt
python gradio_app.py
```

Open http://localhost:7860

**What you see**:
- Priya’s photo (already set)
- A text box for your news script
- One **Generate Voice + Video** button

It generates the voice first (Qwen3-TTS, pre-configured with the reference sample), notifies you, then automatically continues into LongCat-Video-Avatar 1.6.

## Requirements

- NVIDIA GPU (8 GB+ for voice; 24 GB+ recommended for video)
- Official [LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) cloned and weights downloaded
- Set `LONGCAT_DIR` environment variable if the clone is not next to this repo

## Official Sources

- Avatar: [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video)
- TTS: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)

---

Built on Meituan LongCat + Alibaba Qwen open-source models.
