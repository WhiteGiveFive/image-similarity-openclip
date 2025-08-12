import io
import os
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from PIL import Image

import open_clip


# -----------------------------
# Device selection
# -----------------------------
def select_device() -> torch.device:
    # Prefer Apple Silicon (MPS) on Mac, otherwise CUDA, else CPU
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = select_device()


# -----------------------------
# Model loading
# -----------------------------
MODEL_NAME = os.getenv("OPENCLIP_MODEL", "ViT-B-32")
PRETRAINED = os.getenv("OPENCLIP_PRETRAINED", "laion2b_s34b_b79k")


class ModelBundle:
    def __init__(self, model_name: str, pretrained: str, device: torch.device) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.model = None
        self.image_size = 224  # default; will be updated after load

    def load(self):
        if self.model is not None:
            return self
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        model.eval()
        # Determine image size from model if available
        try:
            size = getattr(getattr(model, "visual", None), "image_size", None)
            if isinstance(size, (list, tuple)):
                size = size[0]
            if isinstance(size, int) and size > 0:
                self.image_size = size
        except Exception:
            pass
        self.model = model
        return self


bundle = ModelBundle(MODEL_NAME, PRETRAINED, DEVICE).load()


# -----------------------------
# Multi-crop preprocessing
# -----------------------------
# CLIP mean/std
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_multicrop_transform(image_size: int, resize_size: Optional[int] = None, ten_crop: bool = True):
    # Typical CLIP resize is 224 with resize to 224 (shorter side) or 256 then center crop.
    # For multi-crop we do Resize -> TenCrop/ FiveCrop -> ToTensor+Normalize per crop.
    resize_to = resize_size if resize_size is not None else (image_size + 32)
    base = [
        T.Resize(resize_to, interpolation=InterpolationMode.BICUBIC),
        T.TenCrop(image_size) if ten_crop else T.FiveCrop(image_size),
    ]

    # TenCrop returns tuple of PIL Images (5 corners + center + their horizontal flips)
    def transform(img: Image.Image) -> torch.Tensor:
        img_list = T.Compose(base)(img)
        if isinstance(img_list, Image.Image):
            img_list = [img_list]
        to_tensor = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
        crops = torch.stack([to_tensor(c) for c in img_list])  # [N, 3, H, W]
        return crops

    return transform


MULTICROP = build_multicrop_transform(bundle.image_size, ten_crop=True)


@torch.no_grad()
def embed_image_bytes(data: bytes, num_crops: Optional[int] = None) -> torch.Tensor:
    # Load image
    img = Image.open(io.BytesIO(data)).convert("RGB")
    # Produce crops tensor
    crops = MULTICROP(img)  # [N, 3, H, W]
    if num_crops is not None and num_crops > 0 and num_crops < crops.shape[0]:
        crops = crops[:num_crops]
    # Move to device
    crops = crops.to(DEVICE)
    # Encode each crop
    feats = bundle.model.encode_image(crops)
    # Normalize each crop embedding
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    # Average then re-normalize for a single vector
    feat = feats.mean(dim=0)
    feat = feat / feat.norm().clamp(min=1e-6)
    return feat.cpu()


def cosine_similarity(e1: torch.Tensor, e2: torch.Tensor) -> float:
    return float((e1 @ e2).item())


# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Image Similarity (OpenCLIP)", version="0.1.0")
templates = Jinja2Templates(directory=str(os.path.join(os.path.dirname(__file__), "..", "templates")))


@app.get("/healthz")
def healthz():
    return {"status": "ok", "device": str(DEVICE), "model": MODEL_NAME, "pretrained": PRETRAINED}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_name": MODEL_NAME,
            "pretrained": PRETRAINED,
            "device": str(DEVICE),
            "image_size": bundle.image_size,
        },
    )


@app.post("/similarity")
async def similarity(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    num_crops: Optional[int] = Form(None),
):
    try:
        b1 = await file1.read()
        b2 = await file2.read()
        e1 = embed_image_bytes(b1, num_crops=num_crops)
        e2 = embed_image_bytes(b2, num_crops=num_crops)
        sim = cosine_similarity(e1, e2)
        label = (
            "low" if sim < 0.4 else "medium" if sim < 0.75 else "high" if sim < 0.85 else "very high"
        )
        return JSONResponse(
            {
                "similarity": sim,
                "label": label,
                "model": MODEL_NAME,
                "pretrained": PRETRAINED,
                "device": str(DEVICE),
                "crops": int(num_crops) if num_crops else None,
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)

