"""
Visualization functions for displaying images, heatmaps, and results.
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def show_daam_overlay(img, word_map, word, vis_dir):
    """
    Display DAAM attention heatmap overlaid on the generated image.
    
    Shows which regions of the image the model attended to when processing
    the specified word in the prompt.
    
    Args:
        img: PIL Image or numpy array
        word_map: DAAM word heatmap object
        word (str): The word being visualized
    """
    plt.figure(figsize=(6, 6))
    word_map.plot_overlay(img)
    plt.title(f"DAAM Overlay for '{word}'")
    plt.axis("off")
    plt.savefig(vis_dir / f"daam_overlay_{word}.png")
    plt.close()


def compare_models_daam(pipelines, prompt, obj, seed=0):
    """
    Compare DAAM attention maps across multiple diffusion models.
    
    Args:
        pipelines (dict): Dictionary mapping model names to pipeline objects
        prompt (str): Text prompt
        obj (str): Object word to visualize attention for
        seed (int): Random seed
    """
    from image_generation import daam_heatmap
    
    for model_key in pipelines:
        print(f"\n--- {model_key} ---")
        pipe = pipelines[model_key]
        
        img, wmap, _ = daam_heatmap(pipe, prompt, obj, seed)
        show_daam_overlay(img, wmap, obj)


def display_sample_results(df, img_dir, num_samples=5):
    """
    Display sample generated images from the results dataframe.
    
    Args:
        df (pd.DataFrame): Results dataframe with 'img_path', 'model', 'iou' columns
        img_dir (Path): Directory containing generated images
        num_samples (int): Number of samples to display
    """
    sample = df[df["both_present"] == 1].sample(num_samples, random_state=0)
    
    for _, row in sample.iterrows():
        img_path = img_dir / f"{row['model']}_{row['obj1']}_{row['obj2']}_{row['seed']}.png"
        img = Image.open(img_path)
        
        plt.figure(figsize=(5, 5))
        plt.imshow(img)
        plt.title(f"{row['model']} | IoU={row['iou']:.2f}")
        plt.axis("off")
        plt.show()


def visualize_entangled_cases(df, pipelines, vis_dir, top_n=5):
    """
    Visualize the most entangled cases (highest IoU) with DAAM analysis.
    
    Shows the generated image and attention maps for both objects to understand
    why they are entangled.
    
    Args:
        df (pd.DataFrame): Results dataframe
        pipelines (dict): Dictionary of diffusion pipelines
        vis_dir (Path): Directory for saving visualizations
        top_n (int): Number of top entangled cases to show
    """
    from image_generation import daam_heatmap
    
    # Select top N most entangled cases (highest IoU)
    entangled = df[df["iou"].notnull()].sort_values("iou", ascending=False).head(top_n)
    
    for _, row in entangled.iterrows():
        prompt = row["prompt"]
        obj1 = row["obj1"]
        obj2 = row["obj2"]
        model_key = row["model"]
        
        print(f"\nMODEL: {model_key}")
        print(f"PROMPT: {prompt}")
        print(f"OBJECTS: {obj1}, {obj2}")
        print(f"IOU: {row['iou']}")
        
        pipe = pipelines[model_key]
        
        # Show DAAM overlay for each object
        try:
            img1, wm1, _ = daam_heatmap(pipe, prompt, obj1, seed=row["seed"])
            show_daam_overlay(img1, wm1, obj1, vis_dir)
        except ValueError:
            print(f"Word '{obj1}' was not found in prompt {prompt}, skipping...")
            continue
        
        try:
            img2, wm2, _ = daam_heatmap(pipe, prompt, obj2, seed=row["seed"])
            show_daam_overlay(img2, wm2, obj2, vis_dir)
        except ValueError:
            print(f"Word '{obj2}' was not found in prompt {prompt}, skipping...")
            continue


def visualize_missing_objects(df, pipelines, img_dir, num_samples=5):
    """
    Visualize cases where one or both objects were not detected.
    
    Helps understand failure modes where the model fails to generate
    one of the requested objects.
    
    Args:
        df (pd.DataFrame): Results dataframe
        pipelines (dict): Dictionary of diffusion pipelines
        img_dir (Path): Directory with generated images
        num_samples (int): Number of missing cases to analyze
    """
    from image_generation import daam_heatmap
    
    missing = df[(df["obj1_present"] == 0) | (df["obj2_present"] == 0)].sample(num_samples)
    
    for _, row in missing.iterrows():
        prompt = row["prompt"]
        obj1 = row["obj1"]
        obj2 = row["obj2"]
        
        print(f"\n=== MISSING CASE ===")
        print(f"Prompt: {prompt}")
        print(f"Detected: {row['obj1_present']} (obj1), {row['obj2_present']} (obj2)")
        
        pipe = pipelines[row["model"]]
        
        # Show DAAM for both objects to see where attention went
        img1, wm1, _ = daam_heatmap(pipe, prompt, obj1, seed=row["seed"])
        show_daam_overlay(img1, wm1, obj1)
        
        img2, wm2, _ = daam_heatmap(pipe, prompt, obj2, seed=row["seed"])
        show_daam_overlay(img2, wm2, obj2)
