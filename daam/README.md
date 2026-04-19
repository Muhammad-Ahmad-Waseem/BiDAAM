# daam: Forward Deep Attention Attribution Maps

A package for analyzing Stable Diffusion attention maps to understand **word-to-region** attributions — given a word in a text prompt, it produces a spatial heatmap showing which regions of the generated image that word influenced.

This is the forward direction of BiDAAM. For the reverse direction (region → words), see [rdaam](../rdaam/README.md).

![Forward DAAM Demo](../media/daam_demo.gif)

## Overview

Forward DAAM hooks into the cross-attention layers of a Stable Diffusion UNet (or transformer) during inference. For each text token, it aggregates attention weights across all layers and timesteps to produce a per-pixel importance map.

```
Prompt: "A cat with blue eyes"
Word:    "eyes"
         ↓
  [Heatmap showing which pixels "eyes" attended to]
```

## Package Structure

```
daam/
├── __init__.py
├── analysis/
│   ├── __init__.py
│   └── forward.py          # run_forward_daam()
└── ui/
    ├── __init__.py
    ├── analyzer.py         # ForwardDAAMAnalyzer class
    └── app.py              # Gradio web interface
```

> **Note:** `daam` shares core infrastructure (attention hooks, map processing, model constants) with `rdaam`. Install `rdaam` before using `daam`.

## Installation

```bash
# 1. Install rdaam (shared core dependency)
pip install -e rdaam/

# 2. Install daam
pip install -e daam/

# 3. Optional: Gradio UI
pip install gradio>=3.50.0 scipy
```

## Usage

### Programmatic API

```python
from diffusers import DiffusionPipeline
from daam import run_forward_daam

# Load pipeline once
pipe = DiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4")
pipe.to("cuda")

# Analyze which regions "eyes" influenced
image, heatmap, mask = run_forward_daam(
    pipe=pipe,
    prompt="A cat with blue eyes",
    word="eyes",
    seed=42,
    steps=50,
    tau=0.5,
    model_name="sd1-4"
)

# image   — PIL Image (generated)
# heatmap — (H, W) tensor, attention strength per pixel
# mask    — (H, W) binary tensor after thresholding by tau
```

### Stateful Analyzer (for repeated queries)

```python
from daam import ForwardDAAMAnalyzer

analyzer = ForwardDAAMAnalyzer(model_name="sd1-4", device="cuda")

image, heatmap = analyzer.generate_and_analyze(
    prompt="A cat with blue eyes",
    word="cat",
    seed=42
)
```

### Gradio UI

```bash
cd daam/ui
python app.py
```

The UI lets you select a model, enter a prompt, pick a word from it, and visualize the attention heatmap overlaid on the generated image.

## API Reference

### `run_forward_daam(pipe, prompt, word, seed, steps, tau, model_name)`

Runs forward DAAM for a single word.

| Argument | Type | Default | Description |
|---|---|---|---|
| `pipe` | `DiffusionPipeline` | required | Pre-loaded diffusers pipeline |
| `prompt` | `str` | required | Text prompt |
| `word` | `str` | required | Target word to analyze |
| `seed` | `int` | `42` | Random seed |
| `steps` | `int` | `25` | Inference steps |
| `tau` | `float` | `0.5` | Binary mask threshold (fraction of max attention) |
| `model_name` | `str` | `"sd1-4"` | Model key from `rdaam.core.constants.SUPPORTED_MODELS` |

**Returns:** `(image, heatmap, binary_mask)` — PIL Image, `(H,W)` tensor, `(H,W)` binary tensor.

### `ForwardDAAMAnalyzer(model_name, device)`

Stateful wrapper that loads the pipeline once and reuses it across calls.

| Method | Returns | Description |
|---|---|---|
| `generate_and_analyze(prompt, word, seed, steps, tau)` | `(image, heatmap)` | Generate image and extract heatmap |
| `extract_words_from_prompt(prompt)` | `List[str]` | Tokenize prompt and return word list |

## Supported Models

Inherits the model registry from `rdaam`:

| Key | Model |
|---|---|
| `sd1-4` | Stable Diffusion 1.4 |
| `sd1-5` | Stable Diffusion 1.5 |
| `sdxl` | Stable Diffusion XL |
| `sdl3-5` | Stable Diffusion 3.5 Large |
| `dfxl` | DeepFloyd IF XL |

## Relation to BiDAAM

BiDAAM (Bidirectional DAAM) combines both directions:

| Direction | Package | Question answered |
|---|---|---|
| Forward | `daam` | Which image regions does word W attend to? |
| Reverse | `rdaam` | Which words contributed to image region R? |
