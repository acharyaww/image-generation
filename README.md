# DALL-E + SAM Image Editing Pipeline

A three-stage generative-image pipeline that combines OpenAI's **DALL-E 3** for text-to-image generation, Meta's **Segment Anything Model (SAM)** for region selection, and DALL-E's **edit / inpaint** endpoint to modify a chosen region. Demonstrated on a fashion design concept (Lederhosen-inspired leather jumpsuit).

## Pipeline

```
text prompt
   │
   ▼
DALL-E 3 (generate)  ──▶  base image (1024×1024 PNG)
                              │
                              ▼
                          SAM predictor          ◀── click coordinates
                              │
                              ▼
                          binary mask (1024×1024)
                              │
                              ▼
                          DALL-E edit            ◀── edit prompt
                              │
                              ▼
                          inpainted variants (×3)
```

## Stack

- **Python** (Jupyter)
- **PyTorch** + torchvision (SAM inference backbone)
- **OpenAI Python SDK** (DALL-E 3 generate + edit endpoints)
- **Meta segment-anything** (`SamPredictor`, ViT-H checkpoint)
- **OpenCV** + **Pillow** + **matplotlib** (image I/O and visualization)

## Files

- `image_generation.ipynb` — full pipeline notebook with rendered outputs
- `.env.example` — template for required environment variables

## Setup

### 1. Install dependencies

```bash
pip install torch torchvision torchaudio
pip install opencv-python pycocotools matplotlib onnxruntime onnx pillow numpy requests
pip install openai
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 2. Download the SAM checkpoint (~2.4 GB)

```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

Place it next to the notebook. **Do not commit this file** — it's already in `.gitignore`.

### 3. Set your OpenAI API key

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# edit .env — set OPENAI_API_KEY=sk-...
```

Then load it in your shell:

```bash
export $(cat .env | xargs)
```

The notebook reads from `os.environ.get("OPENAI_API_KEY")` — never hardcode the key.

### 4. Run

```bash
jupyter notebook image_generation.ipynb
```

## Notes

- The integration pattern follows Meta's released SAM tutorial combined with OpenAI's image-edit cookbook.
- DALL-E edit requires a transparent (alpha=0) region in the mask to indicate where to repaint.
- SAM returns three candidate masks per click; the notebook picks the largest segment by default.

## Credits

- Segment Anything Model — Meta AI Research, [github.com/facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)
- DALL-E 3 — OpenAI
