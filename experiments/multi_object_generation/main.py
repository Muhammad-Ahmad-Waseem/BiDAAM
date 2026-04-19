"""
Main experiment script for evaluating multi-object generation in diffusion models.

This script:
1. Loads COCO captions and extracts two-object prompts
2. Loads multiple Stable Diffusion models
3. Generates images for each prompt with multiple seeds
4. Detects objects using YOLO
5. Measures object entanglement via IoU
6. Analyzes and visualizes results
"""

import torch
import pandas as pd
from pathlib import Path
from diffusers import DiffusionPipeline

# Import custom modules
from config import (
    MODEL_IDS, COCO_OBJECTS, CAPTIONS_TRAIN_PATH, CAPTIONS_VAL_PATH,
    IMG_DIR, VIS_DIR, RESULTS_CSV, YOLO_MODEL_PATH, NUM_PROMPTS, NUM_SEEDS,
    INFERENCE_STEPS, DETECTION_CONFIDENCE
)
from data_processing import load_coco_captions, extract_two_object_captions, create_prompts
from image_generation import generate_image
from object_detection import load_yolo_model, detect_objects
from utils import bbox_iou, match_object
from visualization import (
    display_sample_results, visualize_entangled_cases, visualize_missing_objects
)


def load_diffusion_models(model_ids, device):
    """
    Load all diffusion models specified in the configuration.
    
    Args:
        model_ids (dict): Dictionary mapping model names to HuggingFace IDs
        device (str): Device to load models on ('cuda' or 'cpu')
        
    Returns:
        dict: Dictionary mapping model names to loaded pipeline objects
    """
    pipelines = {}
    
    for key, model_id in model_ids.items():
        print(f"Loading model: {model_id}")
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        pipe.safety_checker = None  # Disable safety checker for research
        pipelines[key] = pipe
    
    return pipelines


def run_experiment(prompts, pipelines, yolo_model, yolo_names, seeds, img_dir):
    """
    Run the main experiment: generate images and evaluate object presence/entanglement.
    
    Args:
        prompts (list): List of prompt dictionaries
        pipelines (dict): Dictionary of diffusion models
        yolo_model: YOLO detection model
        yolo_names (dict): YOLO class names
        seeds (range): Range of random seeds to use
        img_dir (Path): Directory to save generated images
        
    Returns:
        list: List of result dictionaries for each generation
    """
    results = []
    
    for item in prompts:
        cap = item["caption_prompt"]
        o1, o2 = item["obj1"], item["obj2"]
        
        for model_key, pipe in pipelines.items():
            for seed in seeds:
                # Generate image
                img = generate_image(pipe, cap, seed, INFERENCE_STEPS)
                img_path = img_dir / f"{model_key}_{o1}_{o2}_{seed}.png"
                img.save(img_path)
                
                # Detect objects in generated image
                dets = detect_objects(yolo_model, yolo_names, img, DETECTION_CONFIDENCE)
                d1 = match_object(dets, o1)
                d2 = match_object(dets, o2)
                
                # Calculate IoU if both objects detected
                iou = bbox_iou(d1["bbox"], d2["bbox"]) if (d1 and d2) else None
                
                # Record results
                results.append({
                    "model": model_key,
                    "prompt": cap,
                    "obj1": o1,
                    "obj2": o2,
                    "obj1_present": int(d1 is not None),
                    "obj2_present": int(d2 is not None),
                    "iou": iou,
                    "seed": seed
                })
    
    return results


def analyze_results(df):
    """
    Analyze and print summary statistics from experiment results.
    
    Args:
        df (pd.DataFrame): Results dataframe
    """
    # Add column for both objects present
    df["both_present"] = df["obj1_present"] * df["obj2_present"]
    
    print("\n" + "="*60)
    print("OBJECT PRESENCE ANALYSIS")
    print("="*60)
    print("\nPresence rates per model:")
    print(df.groupby("model")[["obj1_present", "obj2_present", "both_present"]].mean())
    
    print("\n" + "="*60)
    print("ENTANGLEMENT ANALYSIS (IoU)")
    print("="*60)
    print("\nIoU statistics per model (when both objects present):")
    print(df[df["both_present"] == 1].groupby("model")["iou"].describe())
    
    return df


def main():
    """Main execution function."""
    
    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # # Create output directory
    # IMG_DIR.mkdir(exist_ok=True)
    VIS_DIR.mkdir(exist_ok=True)
    
    # # Step 1: Load and process COCO captions
    # print("="*60)
    # print("STEP 1: Loading COCO captions")
    # print("="*60)
    # captions = load_coco_captions(CAPTIONS_TRAIN_PATH, CAPTIONS_VAL_PATH)
    # print(f"Loaded {len(captions)} captions")
    
    # # Step 2: Extract two-object prompts
    # print("\n" + "="*60)
    # print("STEP 2: Extracting two-object captions")
    # print("="*60)
    # pairs = extract_two_object_captions(captions, COCO_OBJECTS)
    # print(f"Found {len(pairs)} two-object caption pairs")
    
    # prompts = create_prompts(pairs, NUM_PROMPTS)
    # print(f"Created {len(prompts)} prompts for experiment")
    
    # # Step 3: Load models
    # print("\n" + "="*60)
    # print("STEP 3: Loading diffusion models")
    # print("="*60)
    pipelines = load_diffusion_models(MODEL_IDS, device)
    print(pipelines['sd15'].unet)
    
    # # Step 4: Load YOLO detector
    # print("\n" + "="*60)
    # print("STEP 4: Loading YOLO detector")
    # print("="*60)
    # yolo_model, yolo_names = load_yolo_model(YOLO_MODEL_PATH)
    # print(f"Loaded YOLO model from {YOLO_MODEL_PATH}")
    
    # # Step 5: Run experiment
    # print("\n" + "="*60)
    # print("STEP 5: Running experiment")
    # print("="*60)
    # print(f"Generating {len(prompts)} prompts × {len(pipelines)} models × {NUM_SEEDS} seeds")
    # print(f"Total images to generate: {len(prompts) * len(pipelines) * NUM_SEEDS}")
    
    # seeds = range(NUM_SEEDS)
    # results = run_experiment(prompts, pipelines, yolo_model, yolo_names, seeds, IMG_DIR)
    
    # # Step 6: Save and analyze results
    # print("\n" + "="*60)
    # print("STEP 6: Saving and analyzing results")
    # print("="*60)
    # df = pd.DataFrame(results)
    # df.to_csv(RESULTS_CSV, index=False)
    # print(f"Results saved to {RESULTS_CSV}")
    # df = pd.read_csv(RESULTS_CSV)
    # df = analyze_results(df)
    
    # # Step 7: Visualizations
    # print("\n" + "="*60)
    # print("STEP 7: Generating visualizations")
    # print("="*60)
    
    # print("\nDisplaying sample successful generations...")
    # display_sample_results(df, IMG_DIR, num_samples=5)
    
    # print("\nAnalyzing most entangled cases...")
    # visualize_entangled_cases(df, pipelines, VIS_DIR, top_n=5)
    
    # print("\nAnalyzing missing object cases...")
    # visualize_missing_objects(df, pipelines, IMG_DIR, num_samples=5)
    
    # print("\n" + "="*60)
    # print("EXPERIMENT COMPLETE")
    # print("="*60)


if __name__ == "__main__":
    main()
