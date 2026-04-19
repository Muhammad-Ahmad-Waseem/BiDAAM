"""
Forward DAAM App - Interactive Forward Analysis of Diffusion Model Attention

Allows users to:
1. Select a model and prompt
2. Choose a word from the prompt
3. Analyze which regions of the generated image that word influenced
4. Visualize the attention heatmap overlay on the generated image
"""

import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import get_cmap
from PIL import Image
import logging
from scipy.ndimage import zoom

from daam.ui.analyzer import ForwardDAAMAnalyzer
from rdaam.core.constants import SUPPORTED_MODELS

# Setup logging
logger = logging.getLogger(__name__)

# Initialize Analyzer global (lazy loading - no model loaded on startup)
DEVICE = "cuda:1"
analyzer = None  # Will be created on first use
TARGET_MODEL = "sd1-4"  # Default model code

# Helper to map display names to ID
DISPLAY_MAPPING = {
    "sd1-4": "Stable Diffusion 1.4 (sd1-4)",
    "sd1-5": "Stable Diffusion 1.5 (sd1-5)",
    "sdxl": "Stable Diffusion XL (sdxl)",
    "sdl3-5": "Stable Diffusion 3.5 Large (sdl3-5)",
    "dfxl": "DeepFloyd IF XL (dfxl)"
}
NAME_TO_CODE = {v: k for k, v in DISPLAY_MAPPING.items()}
DISPLAY_CHOICES = list(DISPLAY_MAPPING.values())


def get_default_steps(model_code):
    """Return default steps based on model type."""
    if model_code in ["sd1-4", "sd1-5"]:
        return 50
    elif model_code in ["sdxl", "dfxl"]:
        return 35
    elif model_code == "sdl3-5":
        return 25
    return 30


def change_model(model_display_name):
    """Update target model and steps default."""
    global TARGET_MODEL
    model_code = NAME_TO_CODE[model_display_name]
    logger.info(f"Selected model: {model_code}")
    TARGET_MODEL = model_code
    
    new_steps = get_default_steps(model_code)
    return gr.update(value=new_steps)


def update_word_options(prompt):
    """
    Update word selector options based on prompt.
    Extracts words from tokenizer.
    """
    if not prompt or not prompt.strip():
        return gr.update(choices=[], value=None, interactive=False)
    
    try:
        global analyzer, TARGET_MODEL, DEVICE
        
        # Lazy initialize analyzer if needed
        if analyzer is None:
            logger.info("Initializing analyzer for word extraction...")
            analyzer = ForwardDAAMAnalyzer(model_name=TARGET_MODEL, device=DEVICE)
        
        words = analyzer.extract_words_from_prompt(prompt)
        if not words:
            return gr.update(choices=[], value=None, interactive=False)
        
        return gr.update(choices=words, value=words[0], interactive=True)
    except Exception as e:
        logger.error(f"Error extracting words: {str(e)}")
        return gr.update(choices=[], value=None, interactive=False)


def overlay_heatmap_on_image(image: Image.Image, heatmap: np.ndarray, opacity: float = 0.5) -> Image.Image:
    """
    Overlay heatmap on generated image with transparency.
    
    Args:
        image: PIL Image (generated image)
        heatmap: numpy array (H, W) with attention values (0-1 normalized)
        opacity: transparency of heatmap overlay (0-1)
        
    Returns:
        PIL Image with heatmap overlay
    """
    # Resize heatmap to match image size if needed
    if heatmap.shape != (image.size[1], image.size[0]):
        scale_factors = (image.size[1] / heatmap.shape[0], image.size[0] / heatmap.shape[1])
        heatmap = zoom(heatmap, scale_factors, order=1)
    
    # Normalize heatmap to 0-1
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # Create colored heatmap using 'hot' colormap
    cmap = get_cmap('hot')
    heatmap_colored = cmap(heatmap)  # RGBA image
    
    # Convert to PIL Image
    heatmap_img = Image.fromarray((heatmap_colored * 255).astype(np.uint8), mode='RGBA')
    
    # Adjust opacity
    alpha = heatmap_img.split()[3]
    alpha = alpha.point(lambda p: int(p * opacity))
    heatmap_img.putalpha(alpha)
    
    # Blend with original image
    image_rgba = image.convert('RGBA')
    blended = Image.alpha_composite(image_rgba, heatmap_img)
    
    return blended.convert('RGB')


def generate_and_analyze(prompt, word, seed, steps, opacity, progress=gr.Progress()):
    """Generate image and analyze forward DAAM."""
    if not prompt or not word:
        return None, None, "Please provide both prompt and select a word"
    
    global analyzer, TARGET_MODEL, DEVICE
    
    # Initialize or reload model on demand
    if analyzer is None or analyzer.model_name != TARGET_MODEL:
        progress(0, desc=f"Loading model {TARGET_MODEL}...")
        logger.info(f"Loading model: {TARGET_MODEL}")
        analyzer = ForwardDAAMAnalyzer(model_name=TARGET_MODEL, device=DEVICE)
    
    progress(0.4, desc="Generating image and analyzing...")
    logger.info(f"Generating for prompt: '{prompt}', word: '{word}', seed {seed}, steps {steps}")
    
    try:
        image, heatmap = analyzer.generate_and_analyze(
            prompt=prompt,
            word=word,
            seed=int(seed),
            steps=int(steps),
            tau=0.5
        )
        
        if image is None or heatmap is None:
            return None, None, "Word not found in prompt"
        
        # Overlay heatmap on image
        heatmap_overlay = overlay_heatmap_on_image(image, heatmap, opacity=opacity)
        
        progress(1.0, desc="Complete")
        return image, heatmap_overlay, None
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return None, None, f"Error: {str(e)}"


# Build Gradio UI
with gr.Blocks(title="Forward DAAM Analyzer") as demo:
    gr.Markdown("# Forward DAAM Analyzer")
    gr.Markdown(
        "Analyze which regions of a generated image are influenced by specific words.\n\n"
        "1. Select a model and enter a prompt\n"
        "2. Choose a word from your prompt\n"
        "3. Generate the image and see the attention heatmap overlay\n"
        "4. Adjust the heatmap opacity to see the underlying image"
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            # Model Selection
            model_dd = gr.Dropdown(
                choices=DISPLAY_CHOICES,
                value=DISPLAY_MAPPING["sd1-4"],
                label="Model",
                info="Select the generative model architecture."
            )
            
            prompt_input = gr.Textbox(
                label="Prompt",
                value="A cat with blue eyes and wearing a red hat",
                info="Text description for image generation."
            )
            
            # Word selector - initially disabled
            word_selector = gr.Dropdown(
                choices=[],
                label="Target Word",
                info="Select a word from your prompt to analyze",
                interactive=False
            )
            
            with gr.Row():
                seed_input = gr.Number(
                    label="Seed",
                    value=42,
                    precision=0,
                    info="Random seed for reproducibility."
                )
                steps_input = gr.Number(
                    label="Steps",
                    value=50,
                    precision=0,
                    info="Number of denoising steps."
                )
            
            opacity_slider = gr.Slider(
                label="Heatmap Opacity",
                minimum=0.0,
                maximum=1.0,
                value=0.5,
                step=0.1,
                info="Control heatmap transparency (0=invisible, 1=opaque)"
            )
            
            gen_btn = gr.Button("Generate & Analyze", variant="primary")
            
        with gr.Column(scale=2):
            with gr.Row():
                image_output = gr.Image(
                    label="Generated Image",
                    type="pil",
                    interactive=False
                )
                
                heatmap_output = gr.Image(
                    label="Generated Image with Heatmap Overlay",
                    type="pil",
                    interactive=False
                )
            
            error_output = gr.Textbox(
                label="Status",
                interactive=False
            )
    
    # Interactions
    
    # Update model steps when model changes
    model_dd.change(fn=change_model, inputs=model_dd, outputs=steps_input)
    
    # Update word selector when prompt changes
    prompt_input.change(fn=update_word_options, inputs=prompt_input, outputs=word_selector)
    
    # Generate and analyze on button click
    gen_btn.click(
        fn=generate_and_analyze,
        inputs=[prompt_input, word_selector, seed_input, steps_input, opacity_slider],
        outputs=[image_output, heatmap_output, error_output]
    )


if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0", server_port=7861)
