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

Use a reference image of Priya Mehta + audio track:

```bash
# Multi-GPU recommended (example with 2 GPUs)
torchrun --nproc_per_node=2 run_demo_avatar_single_audio_to_video.py \
  --context_parallel_size=2 \
  --checkpoint_dir=./weights/LongCat-Video-Avatar-1.6 \
  --stage_1=ai2v \
  --input_json=assets/avatar/single_example_1.json \
  --use_distill \
  --model_type avatar-v1.6 \
  --use_int8
```

### Key Features of 1.6
- More natural and stable lip animation
- Stable long-video generation (10+ minutes with reduced error accumulation)
- Faster inference (8-step distillation path)
- Optional INT8 weights for lower VRAM

## Next Steps for Priya Mehta

1. Place reference images of Priya Mehta in a `priya_assets/` folder.
2. Prepare audio tracks (news scripts, voiceovers).
3. Customize prompts and JSON input files for news-style delivery.
4. Experiment with multi-person mode if needed for co-anchors.

**Note**: Model weights are large (tens of GB). Download them separately; they are not included in this repo.

---

Forked/adapted from the excellent open-source work of the Meituan LongCat team.
