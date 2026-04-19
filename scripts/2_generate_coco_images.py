#!/usr/bin/env python3
"""
COCO Caption Image Generation Script

Generates images from filtered COCO captions using Stable Diffusion.
Organizes images in structured folders with a model-specific naming convention.

Usage:
    python generate_coco_images.py --json-file coco_captions_2_5_16.json --seed 42 --model sd1-4
"""

import json
import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Union
import torch
from diffusers import (
    DiffusionPipeline,
    IFPipeline,
    IFSuperResolutionPipeline, 
    StableDiffusionUpscalePipeline
)

# Import shared constants
from rdaam.core.constants import (
    SUPPORTED_MODELS, 
    IF_STAGE_II_ID, 
    IF_STAGE_III_ID
)


def setup_output_directory(json_filepath: str, seed: int, model_name: str) -> Path:
    """
    Create and return the output directory path.
    Structure: rdaam/data/generated_images/{model_name}/{json_filename}/{seed}/
    """
    json_filename = Path(json_filepath).stem
    output_dir = Path("rdaam") / "data" / "generated_images" / model_name / json_filename / str(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_dir}")
    return output_dir


def load_captions(json_filepath: str) -> list:
    """
    Load captions from JSON file.
    """
    print(f"Loading captions from {json_filepath}...")
    with open(json_filepath, 'r') as f:
        data = json.load(f)
    
    captions = data['captions']
    print(f"Found {len(captions)} captions to generate images for\n")
    return captions


def load_pipeline(model_name: str, device: str) -> Union[DiffusionPipeline, Dict[str, Any]]:
    """
    Load appropriate pipeline(s) for the model based on SUPPORTED_MODELS registry.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model: {model_name}. Supported: {list(SUPPORTED_MODELS.keys())}")

    model_config = SUPPORTED_MODELS[model_name]
    model_id = model_config['id']
    model_type = model_config['type']
    
    print(f"Loading model: {model_name} (ID: {model_id}, Type: {model_type})")
    
    common_kwargs = {
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
        "variant": "fp16" if device == "cuda" else None,
        "use_safetensors": True
    }
    
    # DeepFloyd IF (Multi-Stage)
    if model_type == 'if':
        print("Initializing DeepFloyd IF 3-Stage Pipeline...")
        # Stage 1
        print(f"Loading Stage I: {model_id}")
        pipe_1 = IFPipeline.from_pretrained(model_id, **common_kwargs)
        pipe_1.enable_model_cpu_offload()
        
        # Stage 2
        print(f"Loading Stage II: {IF_STAGE_II_ID}")
        pipe_2 = IFSuperResolutionPipeline.from_pretrained(
            IF_STAGE_II_ID, text_encoder=None, **common_kwargs
        )
        pipe_2.enable_model_cpu_offload()
        
        # Stage 3
        print(f"Loading Stage III: {IF_STAGE_III_ID}")
        pipe_3 = StableDiffusionUpscalePipeline.from_pretrained(
            IF_STAGE_III_ID, torch_dtype=common_kwargs["torch_dtype"]
        )
        pipe_3.enable_model_cpu_offload()
        
        return {"stage1": pipe_1, "stage2": pipe_2, "stage3": pipe_3, "type": "if"}

    # SDXL / SD3 / SD (Generic)
    else:
        # Generic loading for SD, SDXL, SD3
        print(f"Loading Pipeline for {model_id}...")
        try:
             pipe = DiffusionPipeline.from_pretrained(model_id, **common_kwargs)
        except Exception as e:
             # Fallback for models that might not have fp16 variant
             print(f"Initial load failed ({e}), retrying without variant...")
             kwargs_fallback = common_kwargs.copy()
             kwargs_fallback.pop("variant", None)
             pipe = DiffusionPipeline.from_pretrained(model_id, **kwargs_fallback)
             
        pipe.to(device)
        return pipe


def run_generation(
    pipeline: Union[DiffusionPipeline, Dict], 
    prompt: str, 
    seed: int, 
    device: str
) -> Any:
    """
    Run generation for a single prompt.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # DeepFloyd IF Logic
    if isinstance(pipeline, dict) and pipeline.get("type") == "if":
        pipe_1 = pipeline["stage1"]
        pipe_2 = pipeline["stage2"]
        pipe_3 = pipeline["stage3"]
        
        # Stage 1
        prompt_embeds, negative_embeds = pipe_1.encode_prompt(prompt)
        image_1 = pipe_1(
            prompt_embeds=prompt_embeds, 
            negative_prompt_embeds=negative_embeds, 
            output_type="pt", 
            generator=generator
        ).images
        
        # Stage 2
        image_2 = pipe_2(
            image=image_1, 
            prompt_embeds=prompt_embeds, 
            negative_prompt_embeds=negative_embeds, 
            output_type="pt", 
            generator=generator
        ).images
        
        # Stage 3
        image_3 = pipe_3(
            prompt=prompt, 
            image=image_2, 
            generator=generator, 
            noise_level=100
        ).images[0]
        
        return image_3

    # Generic Pipeline
    else:
        # Standard generation
        return pipeline(prompt, generator=generator).images[0]


def generate_images_loop(captions: list, output_dir: Path, seed: int, model_name: str):
    """
    Main generation loop.
    """
    print("Initializing pipeline...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        pipeline = load_pipeline(model_name, device)
    except Exception as e:
        print(f"Failed to load pipeline: {e}")
        return

    print(f"\nGenerating images with seed {seed}...\n")
    print("="*60)
    
    for idx, caption_data in enumerate(captions, 1):
        caption_id = caption_data['caption_id']
        caption_text = caption_data['caption']
        
        output_filename = f"{caption_id}.png"
        output_path = output_dir / output_filename
        
        if output_path.exists():
            print(f"[{idx}/{len(captions)}] Skipping {caption_id} (already exists)")
            continue
        
        print(f"[{idx}/{len(captions)}] Generating image for caption {caption_id}:")
        print(f"  Caption: {caption_text}")
        
        try:
            image = run_generation(pipeline, caption_text, seed, device)
            image.save(output_path)
            print(f"  ✓ Saved to: {output_path}\n")
            
        except Exception as e:
            print(f"  ✗ Error generating image: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("="*60)
    print(f"\nImage generation complete!")
    print(f"All images saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate images from filtered COCO captions')
    parser.add_argument('--json-file', type=str, required=True, help='Path to the COCO captions JSON file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--model', type=str, required=True, 
                        choices=list(SUPPORTED_MODELS.keys()),
                        help=f'Model name: {list(SUPPORTED_MODELS.keys())}')
    
    args = parser.parse_args()
    
    if not Path(args.json_file).exists():
        parser.error(f"JSON file not found: {args.json_file}")
    
    print("="*60)
    print("COCO Caption Image Generation Script")
    print("="*60)
    print(f"JSON file: {args.json_file}")
    print(f"Seed: {args.seed}")
    print(f"Model: {args.model}")
    
    output_dir = setup_output_directory(args.json_file, args.seed, args.model)
    captions = load_captions(args.json_file)
    generate_images_loop(captions, output_dir, args.seed, args.model)


if __name__ == '__main__':
    main()
