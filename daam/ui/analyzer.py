"""
Forward DAAM Analyzer for Interactive Applications

Provides a stateful analyzer class for interactive Forward DAAM analysis.
Designed for use in web interfaces like Gradio where state needs to be maintained
between image generation and word analysis.

Usage:
    analyzer = ForwardDAAMAnalyzer()
    image, heatmap = analyzer.generate_and_analyze("A cat with a hat", "cat", seed=42)
"""

# Standard library imports
import logging
from typing import Optional, Tuple, List

# Third-party imports
import torch
import numpy as np
from diffusers import DiffusionPipeline
from PIL import Image

# Local imports
from daam.analysis.forward import run_forward_daam
from rdaam.core.constants import DEFAULT_MODEL_NAME, DEFAULT_QUICK_STEPS, DEFAULT_TAU, SUPPORTED_MODELS
from rdaam.utils.logging import get_daam_logger

# Module logger
logger = get_daam_logger(__name__)


class ForwardDAAMAnalyzer:
    """
    Analyzer class for Forward DAAM with state management.
    
    This class maintains state between image generation and word analysis,
    making it suitable for interactive applications.
    
    Attributes:
        device: Computing device (cuda/cpu)
        pipe: Stable Diffusion pipeline
        model_name: Current model identifier
    """
    
    def __init__(
        self, 
        model_name: str = DEFAULT_MODEL_NAME, 
        device: Optional[str] = None
    ):
        """
        Initialize the analyzer with a diffusion model.
        
        Args:
            model_name: Short model identifier (e.g., 'sd1-4')
            device: Computing device (defaults to cuda if available)
        """
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not supported")
            
        model_config = SUPPORTED_MODELS[model_name]
        self.model_name = model_name
        self.model_id = model_config['id']
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing ForwardDAAMAnalyzer on {self.device}")
        logger.info(f"Loading model: {model_name} ({self.model_id})")
        
        self.pipe = DiffusionPipeline.from_pretrained(self.model_id, torch_dtype=torch.float16)
        self.pipe.to(self.device)
        
        logger.info("ForwardDAAMAnalyzer initialized successfully")

    def generate_and_analyze(
        self, 
        prompt: str,
        word: str,
        seed: int = 42, 
        steps: int = DEFAULT_QUICK_STEPS,
        tau: float = DEFAULT_TAU
    ) -> Tuple[Optional[Image.Image], Optional[torch.Tensor]]:
        """
        Generate image and analyze forward DAAM for a specific word.
        
        Args:
            prompt: Text prompt for generation
            word: Target word from the prompt to analyze
            seed: Random seed for reproducibility
            steps: Number of inference steps
            tau: Threshold factor for binary mask (0.0 to 1.0)
            
        Returns:
            Tuple containing:
                - image: Generated PIL Image (or None if word not found)
                - heatmap: Attention heatmap for the word as numpy array (H, W)
        """
        logger.info(f"Generating and analyzing for word: '{word}' in prompt: '{prompt}'")
        logger.debug(f"Parameters: seed={seed}, steps={steps}, tau={tau}")
        
        try:
            # Run forward DAAM using the analysis function
            image, aggregated_heatmap, binary_mask = run_forward_daam(
                self.pipe,
                prompt=prompt,
                word=word,
                seed=int(seed),
                steps=int(steps),
                tau=tau,
                model_name=self.model_name
            )
            
            if image is None:
                logger.warning(f"Word '{word}' not found in prompt")
                return None, None
            
            # Convert heatmap to numpy
            heatmap_np = aggregated_heatmap.cpu().numpy() if isinstance(aggregated_heatmap, torch.Tensor) else aggregated_heatmap
            
            logger.info(f"Forward DAAM analysis complete. Heatmap shape: {heatmap_np.shape}")
            
            return image, heatmap_np
            
        except Exception as e:
            logger.error(f"Error during forward DAAM analysis: {str(e)}")
            raise

    def extract_words_from_prompt(self, prompt: str) -> List[str]:
        """
        Extract words from prompt using tokenizer.
        
        Args:
            prompt: Text prompt
            
        Returns:
            List of words found in the prompt
        """
        if not prompt or not prompt.strip():
            return []
        
        # Tokenize using the model's tokenizer
        tokenizer = self.pipe.tokenizer
        tokens = tokenizer.encode(prompt)
        decoded = [tokenizer.decode([t]) for t in tokens]
        
        # Filter out special tokens and empty strings
        words = []
        for token_str in decoded:
            token_str = token_str.strip()
            # Skip special tokens (start/end tokens, padding, etc.)
            if token_str and token_str not in ['</s>', '<s>', '<pad>', '<unk>']:
                words.append(token_str)
        
        logger.debug(f"Extracted words from prompt: {words}")
        return words
