#!/usr/bin/env bash
# Priya Mehta Studio — Full Setup
# Clones LongCat-Video + Qwen3-TTS code and downloads the required weights
# into this repository so everything is self-contained.

set -e

echo "=== Priya Mehta Studio Setup ==="

# Create directories
mkdir -p models/longcat
mkdir -p models/qwen3-tts
mkdir -p weights

# ---------- LongCat-Video ----------
echo "\n[1/3] Cloning LongCat-Video..."
if [ ! -d "models/longcat/LongCat-Video" ]; then
  git clone --depth 1 --single-branch --branch main \
    https://github.com/meituan-longcat/LongCat-Video.git \
    models/longcat/LongCat-Video
else
  echo "LongCat-Video already present."
fi

# ---------- Qwen3-TTS ----------
echo "\n[2/3] Cloning Qwen3-TTS..."
if [ ! -d "models/qwen3-tts/Qwen3-TTS" ]; then
  git clone --depth 1 --single-branch --branch main \
    https://github.com/QwenLM/Qwen3-TTS.git \
    models/qwen3-tts/Qwen3-TTS
else
  echo "Qwen3-TTS already present."
fi

# ---------- Download weights ----------
echo "\n[3/3] Downloading model weights (this can take a long time)..."

pip install -U "huggingface_hub[cli]" || true

# LongCat base + Avatar 1.6
huggingface-cli download meituan-longcat/LongCat-Video \
  --local-dir weights/LongCat-Video || echo "LongCat base download failed or already done"

huggingface-cli download meituan-longcat/LongCat-Video-Avatar-1.6 \
  --local-dir weights/LongCat-Video-Avatar-1.6 || echo "Avatar 1.6 download failed or already done"

# Qwen3-TTS Base (for voice cloning)
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --local-dir weights/Qwen3-TTS-12Hz-1.7B-Base || echo "Qwen TTS download failed or already done"

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "  1. Create a conda/venv environment (Python 3.10 for LongCat, 3.12 for Qwen TTS)"
echo "  2. Install LongCat deps inside models/longcat/LongCat-Video"
echo "  3. pip install -r requirements_gradio.txt"
echo "  4. python gradio_app.py"
