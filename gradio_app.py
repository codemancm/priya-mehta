#!/usr/bin/env python3
"""
Priya Mehta AI News Anchor Studio
Polished Gradio interface for:
  1. Voice cloning / generation with Qwen3-TTS (using the reference sample)
  2. Full pipeline preparation for LongCat-Video-Avatar 1.6

Run:
  pip install gradio qwen-tts soundfile torch
  python gradio_app.py
"""

import os
import tempfile
import torch
import soundfile as sf
import gradio as gr
from pathlib import Path
from qwen_tts import Qwen3TTSModel

# Paths relative to this file
BASE_DIR = Path(__file__).parent.resolve()
REF_IMAGE = BASE_DIR / "priya_assets" / "priya_mehta_desk.jpg"
REF_AUDIO = BASE_DIR / "priya_assets" / "priya_intro_sample.mp3"
REF_SCRIPT = BASE_DIR / "priya_assets" / "priya_intro_script.txt"

DEFAULT_PROMPT = (
    "Priya Mehta, professional Indian-American news anchor with long dark wavy hair, "
    "wearing a black blazer over a white top, sitting at a modern glass news desk "
    "in a blue-lit Ogeam News studio with world map background, speaking seriously "
    "yet with subtle wit, hands resting on the desk, photorealistic, high detail, natural lighting"
)

# Lazy load TTS model
tts_model = None

def get_tts_model(model_name: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"):
    global tts_model
    if tts_model is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        tts_model = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map=device,
            dtype=dtype,
            attn_implementation="flash_attention_2" if device != "cpu" else None,
        )
    return tts_model

def generate_voice(text: str, ref_audio_path: str, ref_text: str, progress=gr.Progress()):
    if not text.strip():
        return None, "Please enter text to synthesize."
    
    progress(0.1, desc="Loading Qwen3-TTS model...")
    model = get_tts_model()
    
    # Use uploaded or default reference
    ref_audio = ref_audio_path if ref_audio_path else str(REF_AUDIO)
    ref_text_used = ref_text.strip() if ref_text.strip() else (REF_SCRIPT.read_text().strip() if REF_SCRIPT.exists() else "")
    
    progress(0.4, desc="Cloning voice and generating speech...")
    try:
        wavs, sr = model.generate_voice_clone(
            text=text,
            language="English",
            ref_audio=ref_audio,
            ref_text=ref_text_used,
        )
        out_path = tempfile.mktemp(suffix=".wav")
        sf.write(out_path, wavs[0], sr)
        progress(1.0, desc="Done!")
        return out_path, "Voice generated successfully. Ready for LongCat Avatar."
    except Exception as e:
        return None, f"Error: {str(e)}"

def prepare_avatar_config(image_path, audio_path, prompt, status):
    """Prepare the JSON config and give run instructions."""
    if not audio_path:
        return "Please generate or upload audio first."
    
    config = {
        "prompt": prompt or DEFAULT_PROMPT,
        "negative_prompt": "blurry, distorted face, extra limbs, bad anatomy, cartoon, anime, low quality",
        "image_path": image_path or str(REF_IMAGE),
        "audio_path": audio_path,
        "seed": 42,
        "guidance_scale": 5.0,
        "audio_guidance_scale": 4.0,
        "num_inference_steps": 8,
        "width": 1280,
        "height": 720,
    }
    
    # Save config for the user
    config_path = BASE_DIR / "examples" / "current_priya_run.json"
    import json
    config_path.parent.mkdir(exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    
    instructions = f"""
### Avatar Generation Ready

Config saved to: `{config_path}`

**To generate the video** (run inside the LongCat-Video environment):

```bash
cd /path/to/LongCat-Video
torchrun --nproc_per_node=2 run_demo_avatar_single_audio_to_video.py \\
  --context_parallel_size=2 \\
  --checkpoint_dir=./weights/LongCat-Video-Avatar-1.6 \\
  --stage_1=ai2v \\
  --input_json={config_path} \\
  --use_distill \\
  --model_type avatar-v1.6 \\
  --use_int8
```

**Tips**:
- Use 2 GPUs for best results.
- INT8 mode reduces VRAM significantly.
- First run may take longer due to compilation.
"""
    return instructions

def build_ui():
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )
    
    css = """
    .gradio-container {max-width: 1200px !important; margin: auto;}
    .header {text-align: center; margin-bottom: 1rem;}
    .footer {text-align: center; opacity: 0.7; margin-top: 2rem; font-size: 0.9em;}
    """
    
    with gr.Blocks(theme=theme, css=css, title="Priya Mehta AI News Anchor Studio") as demo:
        gr.Markdown("""
        <div class="header">
        # 🎤 Priya Mehta AI News Anchor Studio
        **Fully open-source pipeline**: Text → Voice (Qwen3-TTS) → Talking Video (LongCat-Video-Avatar 1.6)
        </div>
        """)
        
        with gr.Tabs():
            with gr.Tab("🗣️ Voice Generation (Qwen3-TTS)"):
                gr.Markdown("Clone Priya Mehta’s voice from the reference sample and generate new news scripts.")
                with gr.Row():
                    with gr.Column(scale=2):
                        text_input = gr.Textbox(
                            label="News Script",
                            lines=6,
                            placeholder="Good evening, and welcome to Ogeam News...",
                            value="Good evening, and welcome to Ogeam News. I'm Priya Mehta, bringing you the latest from around the world."
                        )
                        with gr.Accordion("Reference Voice (optional — defaults to Priya sample)", open=False):
                            ref_audio = gr.Audio(label="Reference Audio", type="filepath", value=str(REF_AUDIO) if REF_AUDIO.exists() else None)
                            ref_text = gr.Textbox(
                                label="Reference Transcript",
                                lines=4,
                                value=REF_SCRIPT.read_text().strip() if REF_SCRIPT.exists() else ""
                            )
                        gen_btn = gr.Button("Generate Priya Voice", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        audio_out = gr.Audio(label="Generated Voice", type="filepath")
                        status = gr.Textbox(label="Status", interactive=False)
                
                gen_btn.click(
                    generate_voice,
                    inputs=[text_input, ref_audio, ref_text],
                    outputs=[audio_out, status]
                )
            
            with gr.Tab("🎬 Full Pipeline (Voice + Avatar)"):
                gr.Markdown("Generate voice then prepare everything for LongCat-Video-Avatar 1.6.")
                with gr.Row():
                    with gr.Column():
                        pipe_text = gr.Textbox(
                            label="News Script",
                            lines=5,
                            value="Good evening, and welcome to Ogeam News. I'm Priya Mehta."
                        )
                        pipe_image = gr.Image(
                            label="Reference Image (Priya at desk)",
                            type="filepath",
                            value=str(REF_IMAGE) if REF_IMAGE.exists() else None
                        )
                        pipe_prompt = gr.Textbox(
                            label="Avatar Prompt",
                            lines=4,
                            value=DEFAULT_PROMPT
                        )
                        pipe_btn = gr.Button("Generate Voice + Prepare Avatar Config", variant="primary")
                    with gr.Column():
                        pipe_audio = gr.Audio(label="Generated Voice", type="filepath")
                        pipe_status = gr.Markdown()
                
                def full_pipeline(text, image, prompt):
                    audio_path, status_msg = generate_voice(text, None, "")
                    if audio_path is None:
                        return None, status_msg
                    instructions = prepare_avatar_config(image, audio_path, prompt, status_msg)
                    return audio_path, instructions
                
                pipe_btn.click(
                    full_pipeline,
                    inputs=[pipe_text, pipe_image, pipe_prompt],
                    outputs=[pipe_audio, pipe_status]
                )
            
            with gr.Tab("📋 Setup & Tips"):
                gr.Markdown("""
                ### Requirements
                - NVIDIA GPU (8GB+ for TTS; 24GB+ recommended for Avatar)
                - Python 3.10–3.12
                
                ### Install
                ```bash
pip install gradio qwen-tts soundfile torch torchvision
# Optional for better TTS speed
pip install flash-attn --no-build-isolation
                ```
                
                ### For LongCat Avatar
                Clone the official repo and download weights as described in the main README.
                
                ### Defaults
                - Reference image and audio are pre-loaded from `priya_assets/`
                - Uses Qwen3-TTS-12Hz-1.7B-Base for best voice clone quality
                """)
        
        gr.Markdown("""
        <div class="footer">
        Powered by [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) + [LongCat-Video-Avatar 1.6](https://github.com/meituan-longcat/LongCat-Video)<br>
        Priya Mehta AI News Anchor Studio — Ogeam News
        </div>
        """)
    
    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.queue().launch(share=False, server_name="0.0.0.0", server_port=7860)
