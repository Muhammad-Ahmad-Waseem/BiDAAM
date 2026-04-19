"""
Demo script for Forward DAAM.

Generates a multi-panel visualization showing attention heatmaps for
individual words in a text prompt. Run from the BiDAAM root directory:

    conda activate bidaam
    python daam/create_demo.py

Output: daam/assets/demo_daam.png
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from diffusers import DiffusionPipeline
from PIL import Image

from rdaam.core.hooks import AttentionHookManager, remove_hooks
from rdaam.core.processing import process_attention_maps
from rdaam.core.constants import SUPPORTED_MODELS


def run_demo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "sd1-5"
    prompt = "A white cat sitting beside the wheel of a bicycle"
    words_to_visualize = ["cat", "wheel", "bicycle"]
    seed = 42
    steps = 30

    print(f"Device: {device}")
    print(f"Prompt: '{prompt}'")
    print(f"Words:  {words_to_visualize}\n")

    # Load model
    print("Loading model...")
    model_config = SUPPORTED_MODELS[model_name]
    pipe = DiffusionPipeline.from_pretrained(
        model_config["id"], torch_dtype=torch.float16
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Tokenize prompt to find word indices
    tokenizer = pipe.tokenizer
    tokens = tokenizer.encode(prompt)
    decoded = [tokenizer.decode([t]) for t in tokens]
    print(f"Tokens: {decoded}\n")

    word_indices = {}
    for word in words_to_visualize:
        idxs = [i for i, t in enumerate(decoded) if word.lower() in t.lower()]
        if idxs:
            word_indices[word] = idxs
            print(f"  '{word}' → token indices {idxs}")

    # Hook into attention layers and generate image
    print("\nGenerating image and collecting attention maps...")
    hook_manager = AttentionHookManager()
    target_model = getattr(pipe, model_config["target"])
    hook_handles = hook_manager.register_hooks(target_model, layer_pattern=model_config["pattern"])

    try:
        generator = torch.Generator(device).manual_seed(seed)
        with torch.no_grad():
            image = pipe(prompt, generator=generator, num_inference_steps=steps).images[0]
    finally:
        remove_hooks(hook_handles)

    print("Generation complete.\n")

    # Build per-word heatmaps
    heatmaps = {}
    for word, indices in word_indices.items():
        heatmap = process_attention_maps(
            hook_manager.attention_maps,
            image.size,
            token_indices=indices
        )
        heatmap_np = heatmap.cpu().numpy()
        heatmap_np = (heatmap_np - heatmap_np.min()) / (heatmap_np.max() - heatmap_np.min() + 1e-8)
        heatmaps[word] = heatmap_np
        print(f"  Heatmap for '{word}': shape={heatmap_np.shape}, max={heatmap_np.max():.3f}")

    # Plot
    n_words = len(heatmaps)
    fig = plt.figure(figsize=(4 * (n_words + 1), 4.8), facecolor="#0f0f0f")
    gs = gridspec.GridSpec(1, n_words + 1, figure=fig, wspace=0.04)

    # Original image
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(image)
    ax0.set_title("Generated Image", color="white", fontsize=11, pad=6, fontweight="bold")
    ax0.axis("off")

    # Heatmap overlays
    cmap = plt.get_cmap("inferno")
    img_arr = np.array(image).astype(float) / 255.0

    for col, (word, heatmap) in enumerate(heatmaps.items(), start=1):
        ax = fig.add_subplot(gs[0, col])

        # Overlay: blend heatmap with original
        heatmap_rgb = cmap(heatmap)[..., :3]
        alpha = 0.55
        overlay = (1 - alpha) * img_arr + alpha * heatmap_rgb
        overlay = np.clip(overlay, 0, 1)

        ax.imshow(overlay)
        ax.set_title(f'"{word}"', color="white", fontsize=13, pad=6, fontweight="bold")
        ax.axis("off")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, orientation="vertical", fraction=0.015, pad=0.01)
    cbar.set_label("Attention", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    fig.suptitle(
        f'Forward DAAM  ·  "{prompt}"',
        color="white", fontsize=11, y=1.01, fontstyle="italic"
    )

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "demo_daam.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nSaved demo to: {out_path}")


if __name__ == "__main__":
    run_demo()
