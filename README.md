# BiDAAM: Bidirectional Deep Attention Attribution Maps

BiDAAM provides bidirectional analysis of attention maps in Stable Diffusion models — mapping between text tokens and image regions in both directions.

| Direction | Package | Question Answered |
|---|---|---|
| **Forward** (word → region) | [`daam/`](daam/) | Which image regions does a word attend to? |
| **Reverse** (region → word) | [`rdaam/`](rdaam/) | Which words contributed to a region? |

**Forward DAAM** — attention heatmaps per word:

![Forward DAAM Demo](media/daam_demo.gif)

**Reverse DAAM** — word attribution for a drawn region:

![Reverse DAAM Demo](media/rdaam_demo.gif)

---

## Repository Structure

```
BiDAAM/
├── rdaam/                      # Reverse DAAM package (git submodule)
│   ├── core/                   # Shared core: hooks, processing, constants
│   ├── analysis/               # reverse.py, batch.py
│   └── ui/                     # Gradio app (region → words)
│
├── daam/                       # Forward DAAM package
│   ├── analysis/               # forward.py
│   └── ui/                     # Gradio app (word → regions)
│
├── experiments/
│   └── multi_object_generation/  # Multi-object generation evaluation
│
├── scripts/                    # Paper reproduction pipeline (run in order)
│   ├── 1_filter_coco_captions.py
│   ├── 2_generate_coco_images.py
│   ├── 3_create_annotated_json.py
│   ├── 4_quantitative_analysis.py
│   └── compare_daam.py
│
├── data/jsons/                 # Filtered COCO caption datasets
├── results/                    # Quantitative and qualitative results
└── media/                      # Demo recordings
```

---

## Installation

### Step 1 — Clone with submodules

```bash
git clone --recurse-submodules https://github.com/Muhammad-Ahmad-Waseem/BiDAAM.git
cd BiDAAM
```

> If you already cloned without `--recurse-submodules`:
> ```bash
> git submodule update --init --recursive
> ```

### Step 2 — Create the conda environment

```bash
conda create -n bidaam python=3.10 -y
conda activate bidaam
```

> [!IMPORTANT]
> Always activate the environment before running any code:
> ```bash
> conda activate bidaam
> ```

### Step 3 — Install PyTorch

```bash
# CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Step 4 — Install both packages

```bash
# rdaam must be installed first (daam depends on its core)
pip install -e rdaam/
pip install -e daam/
```

### Step 5 — Verify

```bash
python -c "
from rdaam import run_reverse_daam, ReverseDAAMAnalyzer
from daam import run_forward_daam, ForwardDAAMAnalyzer
print('BiDAAM installation successful!')
"
```

### Optional — Gradio UI and experiment dependencies

```bash
pip install gradio>=3.50.0 scipy
pip install ultralytics                  # for multi-object generation experiment
```

---

## Usage

> [!NOTE]
> Always import `rdaam` and `daam` from the **BiDAAM root directory**, not from inside the package folders, due to editable-install behavior.

### Forward DAAM — word → region

```python
from diffusers import DiffusionPipeline
from daam import run_forward_daam

pipe = DiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
pipe.to("cuda")

image, heatmap, mask = run_forward_daam(
    pipe=pipe,
    prompt="A white cat sitting beside the wheel of a bicycle",
    word="cat",
    seed=42,
    steps=30,
    model_name="sd1-5"
)
# heatmap: (H, W) tensor — attention strength per pixel for "cat"
# mask:    (H, W) binary tensor after thresholding
```

### Reverse DAAM — region → words

```python
from rdaam import run_reverse_daam

image, tokens, scores = run_reverse_daam(
    prompt="A white cat sitting beside the wheel of a bicycle",
    seed=42,
    steps=30,
    model_id="sd1-5",
    bbox=[50, 80, 300, 400]   # [x_min, y_min, x_max, y_max]
)
# tokens: ['cat', 'white', 'sitting', ...]
# scores: [0.42,  0.18,    0.11,     ...]  — attention scores per token
```

### Interactive Gradio UIs

```bash
# Forward DAAM — select a word, see where it attends
python daam/ui/app.py

# Reverse DAAM — draw a region, see which words contributed
python rdaam/ui/app.py
```

---

## Supported Models

| Key | Model | Type |
|---|---|---|
| `sd1-4` | CompVis/stable-diffusion-v1-4 | UNet |
| `sd1-5` | runwayml/stable-diffusion-v1-5 | UNet |
| `sdxl` | stabilityai/stable-diffusion-xl-base-1.0 | UNet |
| `sdl3-5` | stabilityai/stable-diffusion-3.5-large | Transformer |
| `dfxl` | DeepFloyd/IF-I-XL-v1.0 | Multi-stage |

---

## Reproducing Paper Results

Run the pipeline scripts in order from the BiDAAM root:

```bash
conda activate bidaam

# 1. Filter COCO captions to two-object prompts
python scripts/1_filter_coco_captions.py

# 2. Generate images with each SD model
python scripts/2_generate_coco_images.py --model sd1-4 --json-file data/jsons/coco_captions_2_3_100.json --seed 42
python scripts/2_generate_coco_images.py --model sdl3-5 --json-file data/jsons/coco_captions_2_3_100.json --seed 42

# 3. Create annotated JSON with bounding boxes (manual annotation required)
python scripts/3_create_annotated_json.py

# 4. Run quantitative analysis
python scripts/4_quantitative_analysis.py
```

Pre-computed results are available in [`results/`](results/):
- `results/sd1-4/` and `results/sdl3-5/` — quantitative scores and plots
- `results/qualitative/` — qualitative evaluation CSVs (handedness, counting, spatial reference, attribute binding)

---

## Generating the Forward DAAM Demo

```bash
conda activate bidaam
python daam/create_demo.py
# Output: daam/assets/demo_daam.png
```

---

## Configuration

Model parameters and defaults are defined in `rdaam/core/constants.py`:

```python
DEFAULT_MODEL_NAME   = "sd1-4"
DEFAULT_SEED         = 42
DEFAULT_STEPS        = 50
DEFAULT_QUICK_STEPS  = 25
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_TAU          = 0.5    # binary mask threshold
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{bidaam,
  title  = {BiDAAM: Bidirectional Deep Attention Attribution Maps for Stable Diffusion},
  author = {Muhammad Ahmad Waseem},
  year   = {2026},
  url    = {https://github.com/Muhammad-Ahmad-Waseem/BiDAAM}
}
```

---

## License

MIT License
