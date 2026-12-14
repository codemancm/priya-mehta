# Priya Mehta — AI News Avatar

**Priya Mehta** is the photorealistic Indian-American news presenter avatar for the Ogeam News YouTube channel, powered by the open-source **LongCat-Video-Avatar 1.6** model from Meituan LongCat + **Qwen3-TTS** for voice generation.

This repository is a dedicated workspace / setup guide for running and customizing the full open-source pipeline: text → Priya voice (Qwen3-TTS) → talking video (LongCat 1.6).

## Official Sources

- **Avatar code**: [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) (MIT)
- **Avatar weights**: [LongCat-Video-Avatar-1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
- **TTS**: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0)
- **TTS weights**: [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

## Quick Setup (Avatar)

See the original steps in the history of this file, or follow the official LongCat README.

## Voice Generation with Qwen3-TTS

See the full guide in [`tts/README.md`](tts/README.md) and the ready script [`tts/generate_priya_voice.py`](tts/generate_priya_voice.py).

It clones Priya’s voice from the existing sample audio + transcript, then generates new scripts.

### Minimal example
```bash
conda create -n qwen3-tts python=3.12 -y && conda activate qwen3-tts
pip install -U qwen-tts
cd tts
python generate_priya_voice.py --text "Good evening, here is the latest from Ogeam News."
```

## Full Pipeline

1. Generate audio with Qwen3-TTS (`tts/generate_priya_voice.py`).
2. Point `examples/priya_single_avatar.json` → `audio_path` at the new file.
3. Run LongCat-Video-Avatar 1.6.

## Assets

- Reference image: `priya_assets/priya_mehta_desk.jpg`
- Reference audio + script: `priya_assets/priya_intro_sample.mp3` + `priya_intro_script.txt`
- Sample avatar config: `examples/priya_single_avatar.json`

---

Built on the open-source work of Meituan LongCat and Alibaba Qwen teams.
