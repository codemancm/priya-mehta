# Priya Mehta — AI News Avatar

**Priya Mehta** is the photorealistic Indian-American news presenter avatar for the Ogeam News YouTube channel, powered by the open-source **LongCat-Video-Avatar 1.6** model from Meituan LongCat.

This repository is a dedicated workspace / setup guide for running and customizing LongCat-Video-Avatar 1.6 specifically for the Priya Mehta identity.

## Official Sources (MIT Licensed)

- **Code**: [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video)
- **Weights (Avatar 1.6)**: [meituan-longcat/LongCat-Video-Avatar-1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
- **Base model**: [meituan-longcat/LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video)
- **Project page**: [LongCat-Video-Avatar 1.6](https://meigen-ai.github.io/LongCat-Video-Avatar-1.6-Page/)

## Quick Setup

```bash
# 1. Clone the official LongCat-Video repository
git clone --single-branch --branch main https://github.com/meituan-longcat/LongCat-Video
cd LongCat-Video

# 2. Create environment
conda create -n longcat-video python=3.10 -y
conda activate longcat-video

# 3. Install PyTorch (adjust CUDA version as needed)
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 4. Install dependencies
pip install ninja psutil packaging
pip install flash_attn==2.7.4.post1
pip install -r requirements.txt
conda install -c conda-forge librosa ffmpeg -y
pip install -r requirements_avatar.txt

# 5. Download models
pip install "huggingface_hub[cli]"
huggingface-cli download meituan-longcat/LongCat-Video --local-dir ./weights/LongCat-Video
huggingface-cli download meituan-longcat/LongCat-Video-Avatar-1.6 --local-dir ./weights/LongCat-Video-Avatar-1.6
```

## Running the Avatar (Priya Mehta)

Use the reference image + sample audio already prepared in this repo:

```bash
# Multi-GPU recommended (example with 2 GPUs)
torchrun --nproc_per_node=2 run_demo_avatar_single_audio_to_video.py \
  --context_parallel_size=2 \
  --checkpoint_dir=./weights/LongCat-Video-Avatar-1.6 \
  --stage_1=ai2v \
  --input_json=examples/priya_single_avatar.json \
  --use_distill \
  --model_type avatar-v1.6 \
  --use_int8
```

### Key Features of 1.6
- More natural and stable lip animation
- Stable long-video generation (10+ minutes with reduced error accumulation)
- Faster inference (8-step distillation path)
- Optional INT8 weights for lower VRAM

## Priya Mehta Assets (Steps 1–3 done)

1. **Reference image**: See `priya_assets/` (upload `priya_mehta_desk.jpg` — the news desk shot).
2. **Sample audio & script**: `priya_assets/priya_intro_script.txt` + upload the matching MP3 as `priya_intro_sample.mp3`.
3. **News-style demo JSON**: `examples/priya_single_avatar.json` with prompt tailored for the Ogeam News desk look and delivery.

**Note**: The actual image and MP3 binary files need to be uploaded into `priya_assets/` (drag-and-drop on GitHub or git add). Model weights are large (tens of GB) and must be downloaded separately.

---

Forked/adapted from the excellent open-source work of the Meituan LongCat team.
