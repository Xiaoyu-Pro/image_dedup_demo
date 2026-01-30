# dedup.py
import os
from typing import List
from PIL import Image
import imagehash
import torch
import clip
import numpy as np

# ======== 全局变量：默认图片路径 ========
IMAGE_DIR = "./images"

# ======== 参数可调 ========
PHASH_HAMMING_THRESHOLD = 6
CLIP_SIM_THRESHOLD = 0.97
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_images(paths: List[str]):
    images = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
            images.append((p, img))
        except Exception:
            pass
    return images


def phash_dedup(images):
    """第一阶段：pHash 去重"""
    kept = []
    hashes = []

    for path, img in images:
        h = imagehash.phash(img)
        duplicate = False
        for exist_h in hashes:
            if h - exist_h <= PHASH_HAMMING_THRESHOLD:
                duplicate = True
                break
        if not duplicate:
            hashes.append(h)
            kept.append((path, img))
    return kept


def clip_dedup(images):
    """第二阶段：CLIP embedding 去重"""
    if len(images) <= 1:
        return images

    model, preprocess = clip.load("ViT-B/32", device=DEVICE)

    imgs = [preprocess(img).unsqueeze(0) for _, img in images]
    imgs = torch.cat(imgs).to(DEVICE)

    with torch.no_grad():
        feats = model.encode_image(imgs)
        feats = feats / feats.norm(dim=-1, keepdim=True)

    kept = []
    kept_feats = []

    for i, (path, img) in enumerate(images):
        f = feats[i]
        duplicate = False
        for kf in kept_feats:
            sim = torch.cosine_similarity(f, kf, dim=0)
            if sim.item() >= CLIP_SIM_THRESHOLD:
                duplicate = True
                break
        if not duplicate:
            kept.append((path, img))
            kept_feats.append(f)
    return kept


def dedup_images(image_paths: List[str]):
    images = load_images(image_paths)
    stage1 = phash_dedup(images)
    stage2 = clip_dedup(stage1)
    return stage2
