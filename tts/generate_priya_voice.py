#!/usr/bin/env python3
"""
Generate speech in Priya Mehta's voice using Qwen3-TTS voice cloning.
Uses the existing sample audio + transcript as reference.

Requirements:
  pip install -U qwen-tts soundfile
  (optional) pip install -U flash-attn --no-build-isolation

Usage:
  python generate_priya_voice.py --text "Good evening, here is the latest..."
  python generate_priya_voice.py --text-file ../priya_assets/new_script.txt
"""

import argparse
import torch
import soundfile as sf
from pathlib import Path
from qwen_tts import Qwen3TTSModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, help="Text to speak")
    parser.add_argument("--text-file", type=str, help="Path to a .txt file with the script")
    parser.add_argument("--output", type=str, default="priya_generated.wav")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    args = parser.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text().strip()
    elif args.text:
        text = args.text
    else:
        text = (
            "Good evening, and welcome to Ogeam News. "
            "I'm Priya Mehta, bringing you the latest from around the world."
        )

    # Reference from the existing sample
    ref_audio = "../priya_assets/priya_intro_sample.mp3"
    ref_text = Path("../priya_assets/priya_intro_script.txt").read_text().strip()

    print(f"Loading {args.model}...")
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else None,
    )

    print("Generating cloned voice...")
    wavs, sr = model.generate_voice_clone(
        text=text,
        language="English",
        ref_audio=ref_audio,
        ref_text=ref_text,
    )

    sf.write(args.output, wavs[0], sr)
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
