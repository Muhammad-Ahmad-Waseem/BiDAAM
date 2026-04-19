"""
Image generation and DAAM (Diffusion Attentive Attribution Maps) functions.
"""

import torch
import numpy as np
from daam import trace, set_seed


def generate_image(pipe, prompt, seed=0, num_inference_steps=30):
    """
    Generate an image from a text prompt using a diffusion pipeline.
    
    Args:
        pipe: Diffusion pipeline (e.g., Stable Diffusion)
        prompt (str): Text prompt describing the image
        seed (int): Random seed for reproducibility
        num_inference_steps (int): Number of denoising steps
        
    Returns:
        PIL.Image: Generated image
    """
    gen = torch.Generator().manual_seed(seed)
    output = pipe(prompt, num_inference_steps=num_inference_steps, generator=gen)
    return output.images[0]


def daam_heatmap(pipe, prompt, word, seed=0, steps=30):
    """
    Generate an image and extract DAAM attention heatmap for a specific word.
    
    DAAM tracks cross-attention between text tokens and image regions during
    diffusion, revealing which image areas correspond to each word.
    
    Args:
        pipe: Diffusion pipeline
        prompt (str): Text prompt
        word (str): Target word to extract attention for
        seed (int): Random seed
        steps (int): Number of inference steps
        
    Returns:
        tuple: (generated_image, word_heatmap_object, numpy_heatmap)
            - generated_image: PIL Image
            - word_heatmap_object: DAAM heatmap object for visualization
            - numpy_heatmap: Raw heatmap as numpy array
    """
    gen = set_seed(seed)
    
    # Generate image with attention tracing
    with torch.no_grad():
        with trace(pipe) as tc:
            output = pipe(prompt, num_inference_steps=steps, generator=gen)
    
            img = output.images[0]
            
            # Compute global attention map and extract word-specific heatmap
            global_map = tc.compute_global_heat_map()
            word_map = global_map.compute_word_heat_map(word)
    
    # Extract underlying heatmap tensor (handle different DAAM versions)
    if hasattr(word_map, "heat_map"):
        tensor = word_map.heat_map
    elif hasattr(word_map, "heat_maps"):
        tensor = word_map.heat_maps
    else:
        tensor = word_map.value  # fallback for older DAAM versions
    
    # Convert to numpy and squeeze extra dimensions
    print(type(tensor))
    try:
        heat_np = tensor.detach().cpu().numpy()
    except AttributeError:
        heat_np = tensor.cpu().numpy()
    if heat_np.ndim > 2:
        heat_np = heat_np.squeeze()
    
    return img, word_map, heat_np
