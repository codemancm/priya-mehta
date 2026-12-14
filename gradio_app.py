#!/usr/bin/env python3
"""
Priya Mehta AI News Anchor Studio
Simple one-step flow:
  Text → Voice (Qwen3-TTS, pre-configured) → notify → Video (LongCat-Video-Avatar 1.6)

Everything lives inside this project after running setup.sh.

Run:
  bash setup.sh          # once
  pip install -r requirements_gradio.txt
  python gradio_app.py
"""

import os
import json
import tempfile
import subprocess
import torch
import soundfile as sf
import gradio as gr
from pathlib import Path
from qwen_tts import Qwen3TTSModel

BASE_DIR = Path(__file__).parent.resolve()
REF_IMAGE = BASE_DIR / "priya_assets" / "priya_mehta_desk.jpg"
REF_AUDIO = BASE_DIR / "priya_assets" / "priya_intro_sample.mp3"
REF_SCRIPT = BASE_DIR / "priya_assets" / "priya_intro_script.txt"

# Prefer local models/ and weights/ (created by setup.sh)
LONGCAT_DIR = BASE_DIR / "models" / "longcat" / "LongCat-Video"
LONGCAT_WEIGHTS = BASE_DIR / "weights" / "LongCat-Video-Avatar-1.6"
QWEN_WEIGHTS = BASE_DIR / "weights" / "Qwen3-TTS-12Hz-1.7B-Base"

# Fallback to env var if local clone is missing
if not LONGCAT_DIR.exists():
    LONGCAT_DIR = Path(os.getenv("LONGCAT_DIR", str(BASE_DIR.parent / "LongCat-Video")))

DEFAULT_PROMPT = (
    "Priya Mehta, professional Indian-American news anchor with long dark wavy hair, "
    "wearing a black blazer over a white top, sitting at a modern glass news desk "
    "in a blue-lit Ogeam News studio with world map background, speaking seriously "
    "yet with subtle wit, hands resting on the desk, photorealistic, high detail, natural lighting"
)

tts_model = None

def get_tts_model():
    global tts_model
    if tts_model is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        model_id = str(QWEN_WEIGHTS) if QWEN_WEIGHTS.exists() else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        tts_model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=dtype,
            attn_implementation="flash_attention_2" if device != "cpu" else None,
        )
    return tts_model

def generate_full(text: str, progress=gr.Progress()):
    if not text or not text.strip():
        return None, None, "Please enter a news script."

    progress(0.05, desc="Loading voice model...")
    model = get_tts_model()

    if not REF_AUDIO.exists():
        return None, None, "Reference audio not found in priya_assets/."

    ref_text = REF_SCRIPT.read_text().strip() if REF_SCRIPT.exists() else ""

    progress(0.15, desc="Generating Priya's voice...")
    try:
        wavs, sr = model.generate_voice_clone(
            text=text.strip(),
            language="English",
            ref_audio=str(REF_AUDIO),
            ref_text=ref_text,
        )
        audio_path = tempfile.mktemp(suffix=".wav")
        sf.write(audio_path, wavs[0], sr)
    except Exception as e:
        return None, None, f"Voice generation failed: {e}"

    progress(0.35, desc="Voice ready! Starting video generation...")

    config = {
        "prompt": DEFAULT_PROMPT,
        "negative_prompt": "blurry, distorted face, extra limbs, bad anatomy, cartoon, anime, low quality",
        "image_path": str(REF_IMAGE),
        "audio_path": audio_path,
        "seed": 42,
        "guidance_scale": 5.0,
        "audio_guidance_scale": 4.0,
        "num_inference_steps": 8,
        "width": 1280,
        "height": 720,
    }

    config_path = BASE_DIR / "examples" / "current_run.json"
    config_path.parent.mkdir(exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))

    if not LONGCAT_DIR.exists() or not (LONGCAT_DIR / "run_demo_avatar_single_audio_to_video.py").exists():
        return audio_path, None, (
            "✅ Voice generated successfully.\n\n"
            f"LongCat-Video code not found at: {LONGCAT_DIR}\n\n"
            "Run: bash setup.sh\n"
            "Then click Generate again."
        )

    progress(0.45, desc="Launching LongCat-Video-Avatar 1.6...")

    weights_path = LONGCAT_WEIGHTS if LONGCAT_WEIGHTS.exists() else (LONGCAT_DIR / "weights" / "LongCat-Video-Avatar-1.6")

    cmd = [
        "torchrun", "--nproc_per_node=1",
        "run_demo_avatar_single_audio_to_video.py",
        "--context_parallel_size=1",
        f"--checkpoint_dir={weights_path}",
        "--stage_1=ai2v",
        f"--input_json={config_path}",
        "--use_distill",
        "--model_type", "avatar-v1.6",
        "--use_int8",
    ]

    try:
        result = subprocess.run(
            cmd,
            cwd=str(LONGCAT_DIR),
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if result.returncode != 0:
            return audio_path, None, (
                "✅ Voice ready, but video generation failed.\n\n"
                f"Error:\n{result.stderr[-1500:]}"
            )

        possible = sorted(LONGCAT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
        video_path = str(possible[-1]) if possible else None

        progress(1.0, desc="Done!")
        return audio_path, video_path, "✅ Voice and video generated successfully!"

    except subprocess.TimeoutExpired:
        return audio_path, None, "Video generation timed out (30 min limit)."
    except Exception as e:
        return audio_path, None, f"Video step error: {e}"

def build_ui():
    theme = gr.themes.Soft(
        primary_hue="blue",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )

    with gr.Blocks(theme=theme, title="Priya Mehta Studio") as demo:
        gr.Markdown("""
        # 🎤 Priya Mehta AI News Anchor
        Paste your script and click **Generate**. Voice is generated first, then the video starts automatically.
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Image(
                    value=str(REF_IMAGE) if REF_IMAGE.exists() else None,
                    label="Priya Mehta",
                    interactive=False,
                    height=340,
                )
                text_box = gr.Textbox(
                    label="News Script",
                    lines=8,
                    placeholder="Good evening, and welcome to Ogeam News...",
                    value="Good evening, and welcome to Ogeam News. I'm Priya Mehta, bringing you the latest from around the world."
                )
                generate_btn = gr.Button("Generate Voice + Video", variant="primary", size="lg")

            with gr.Column(scale=1):
                audio_out = gr.Audio(label="Generated Voice", type="filepath")
                video_out = gr.Video(label="Generated Video")
                status = gr.Textbox(label="Status", lines=8, interactive=False)

        generate_btn.click(
            generate_full,
            inputs=[text_box],
            outputs=[audio_out, video_out, status],
        )

        gr.Markdown("""
        ---
        Run `bash setup.sh` once to pull all model code and weights into this project.
        """)

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False)
