# Priya Mehta — AI News Anchor Studio

**One-step open-source pipeline** for the Ogeam News channel:

Paste a script → voice is generated (Qwen3-TTS) → video is generated automatically (LongCat-Video-Avatar 1.6).

## Quick Start (Recommended)

```bash
pip install -r requirements_gradio.txt
python gradio_app.py
```

Open http://localhost:7860

### What you see
- Priya Mehta’s photo (already loaded from `priya_assets/`)
- A single text box for your news script
- One **Generate Voice + Video** button

The app generates the voice first using the pre-configured reference sample, updates the status, then automatically launches LongCat-Video-Avatar 1.6 and returns both the audio and the final video.

## Requirements

- NVIDIA GPU (8 GB+ for voice; 24 GB+ recommended for video)
- Python 3.10–3.12
- Official [LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) cloned and weights downloaded
- Set the `LONGCAT_DIR` environment variable if the clone is not next to this repository:

```bash
export LONGCAT_DIR=/path/to/LongCat-Video
python gradio_app.py
```

## Project Structure

```
priya-mehta/
├── gradio_app.py              # One-step studio (main entry)
├── requirements_gradio.txt
├── priya_assets/              # Reference image + audio + transcript
├── examples/                  # Sample LongCat configs
├── tts/                       # Standalone voice scripts (optional)
└── README.md
```

## Official Sources

- **Avatar**: [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) (MIT)  
  Weights: [LongCat-Video-Avatar-1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
- **TTS**: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0)  
  Recommended: [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

## Optional: Voice-only scripts

If you only want to generate audio:

```bash
cd tts
python generate_priya_voice.py --text "Good evening, here is the latest from Ogeam News."
```

---

Built on the open-source work of the Meituan LongCat and Alibaba Qwen teams.
