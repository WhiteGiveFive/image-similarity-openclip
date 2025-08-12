# Image Similarity (OpenCLIP + FastAPI)

A minimal FastAPI app that computes semantic similarity between two uploaded images using OpenCLIP, with multi-crop averaging (TenCrop) for robustness.

## Features
- OpenCLIP model loading (default: `ViT-B-32 laion2b_s34b_b79k`).
- Multi-crop embedding (TenCrop, 10 crops; optional `num_crops` to limit).
- Cosine similarity with simple label bands.
- Apple Silicon support via `mps` device when available.

## Requirements
- Python 3.9+
- macOS (Apple Silicon supported via PyTorch MPS), Linux or Windows

## Install
```bash
cd image-similarity-openclip
python -m venv .venv && source .venv/bin/activate  # or use your preferred env manager
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- On Apple Silicon (Mac Studio), the standard PyTorch wheels include MPS support; no extra steps are required. If you prefer CPU-only on Intel/macOS, you can install CPU wheels explicitly.
- First run will download the OpenCLIP checkpoint for the chosen pretrained name.

## Run
```bash
uvicorn app.main:app --reload --port 8000
# Open http://127.0.0.1:8000 in your browser
```

## Configure model
Use environment variables (optional):
```bash
export OPENCLIP_MODEL="ViT-B-32"
export OPENCLIP_PRETRAINED="laion2b_s34b_b79k"
```
Other popular options: `ViT-L-14`, `ViT-L-14@336px`, `laion2b_s32b_b82k`, `openai`.

## API
- `GET /` – HTML form to upload two images and compute similarity
- `POST /similarity` – multipart form fields `file1`, `file2`, optional `num_crops` (1–10)
- `GET /healthz` – status, device and model info

## Implementation details
- Preprocessing uses Resize(256, bicubic) then TenCrop(image_size) with CLIP normalization.
- Embeddings are L2-normalized per crop; averaged and re-normalized before similarity.
- Device priority: MPS (Apple) → CUDA → CPU.

## Caveats
- Similarity thresholds depend on your domain; the provided labels are rough guides.
- MPS kernels may use more memory than CPU; if you see OOM, reduce `num_crops`.

## License
This repo contains glue code and uses OpenCLIP and PyTorch under their respective licenses. Check checkpoint licenses before commercial use.
