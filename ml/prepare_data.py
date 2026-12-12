"""
Prepare deduplicated, leak-free train/val/test splits from the Kaggle
Indian Sign Language Alphabet dataset (rushilverma07) plus an 'unknown'
class for non-ISL images.
"""

import hashlib
import os
import re
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from sklearn.datasets import fetch_olivetti_faces, load_sample_images
from tensorflow import keras

BASE_RAW = r"c:\Users\Lenovo\Downloads\mini_project_chp8\data\raw\dataset - Gesture Speech"
OUT_DIR = r"c:\Users\Lenovo\Downloads\mini_project_chp8\data\processed"
IMG_SIZE = (128, 128)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NEG_CLASS = "unknown"
SEED = 42


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prefix_num(filename: str) -> tuple[str, int]:
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"\s*-\s*Copy.*$", "", stem, flags=re.IGNORECASE).strip()
    m = re.match(r"^(.*?)(\d+)$", stem)
    if m:
        return m.group(1), int(m.group(2))
    return stem, 0


def save_gray_square(img: Image.Image, dest_path: str) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    fitted = ImageOps.fit(img.convert("L"), IMG_SIZE, method=Image.Resampling.BILINEAR)
    fitted.save(dest_path, quality=92)


def generate_synthetic_negatives(out_dir: str, counts: dict[str, int], rng: np.random.Generator) -> int:
    """Create varied non-hand images (gradients, textures, geometric shapes, noise)."""
    saved = 0
    for split, n in counts.items():
        for i in range(n):
            kind = i % 4
            if kind == 0:
                # Smooth linear gradient + mild noise
                a = rng.integers(20, 230)
                b = rng.integers(20, 230)
                grad = np.linspace(a, b, IMG_SIZE[0], dtype=np.float32)[None, :]
                arr = np.repeat(grad, IMG_SIZE[1], axis=0)
                if i % 8 == 0:
                    arr = arr.T
                arr = np.clip(arr + rng.normal(0, 8, IMG_SIZE), 0, 255).astype(np.uint8)
                im = Image.fromarray(arr, mode="L")
            elif kind == 1:
                # Geometric shapes on random background
                bg = int(rng.integers(15, 240))
                im = Image.new("L", IMG_SIZE, bg)
                draw = ImageDraw.Draw(im)
                for _ in range(int(rng.integers(3, 9))):
                    x0, y0 = int(rng.integers(0, 96)), int(rng.integers(0, 96))
                    x1, y1 = int(rng.integers(x0 + 8, 128)), int(rng.integers(y0 + 8, 128))
                    col = int(rng.integers(0, 255))
                    if rng.random() < 0.5:
                        draw.rectangle([x0, y0, x1, y1], fill=col, outline=int(rng.integers(0, 255)))
                    else:
                        draw.ellipse([x0, y0, x1, y1], fill=col, outline=int(rng.integers(0, 255)))
                im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.5))))
            elif kind == 2:
                # Low-frequency cloudy texture
                small = rng.integers(0, 255, (8, 8), dtype=np.uint8)
                im = Image.fromarray(small, mode="L").resize(IMG_SIZE, Image.Resampling.BICUBIC)
            else:
                # Uniform dark/light/noisy frame
                val = int(rng.integers(0, 255))
                arr = np.clip(np.full(IMG_SIZE, val, dtype=np.float32) + rng.normal(0, 18, IMG_SIZE), 0, 255).astype(np.uint8)
                im = Image.fromarray(arr, mode="L")

            save_gray_square(im, os.path.join(out_dir, split, NEG_CLASS, f"synth_{i:04d}.jpg"))
            saved += 1
    return saved


def main() -> None:
    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)

    records = []
    seen_md5 = set()

    for folder in sorted(os.listdir(BASE_RAW)):
        fdir = os.path.join(BASE_RAW, folder)
        if not os.path.isdir(fdir):
            continue
        is_letter = len(folder) == 1 and folder.isalpha()
        cls_name = folder.upper() if is_letter else NEG_CLASS
        for fname in sorted(os.listdir(fdir)):
            if not fname.lower().endswith(IMG_EXTS):
                continue
            fpath = os.path.join(fdir, fname)
            h = md5_file(fpath)
            if h in seen_md5:
                continue
            seen_md5.add(h)
            prefix, num = parse_prefix_num(fname)
            records.append(
                {
                    "path": fpath,
                    "cls": cls_name,
                    "is_letter": is_letter,
                    "prefix": prefix,
                    "num": num,
                }
            )

    df = pd.DataFrame(records)
    print(f"Unique deduplicated images: {len(df)} across {df['cls'].nunique()} folders")

    # Split each (cls, prefix) contiguously: 70% train, 15% val, 15% test
    # so sequential video frames don't leak across splits and all recording sessions are represented.
    df = df.sort_values(["cls", "prefix", "num", "path"]).reset_index(drop=True)
    grp_size = df.groupby(["cls", "prefix"])["path"].transform("size")
    grp_idx = df.groupby(["cls", "prefix"]).cumcount()
    pos = grp_idx / np.maximum(grp_size, 1)
    df["split"] = np.where(pos < 0.70, "train", np.where(pos < 0.85, "val", "test"))

    # Copy A-Z letters
    letter_df = df[df["is_letter"]].copy()
    for i, row in letter_df.iterrows():
        dest = os.path.join(OUT_DIR, row["split"], row["cls"], f"{row['cls']}_{i:05d}.jpg")
        try:
            with Image.open(row["path"]) as im:
                save_gray_square(im, dest)
        except Exception as exc:
            print(f"Skipped {row['path']}: {exc}")

    # Copy subset of '{' background/blank frames into 'unknown'
    blank_df = df[~df["is_letter"]].copy()
    blank_limits = {"train": 350, "val": 80, "test": 80}
    for split, limit in blank_limits.items():
        sub = blank_df[blank_df["split"] == split]
        if len(sub) > limit:
            sub = sub.sample(limit, random_state=SEED)
        for j, (_, row) in enumerate(sub.iterrows()):
            dest = os.path.join(OUT_DIR, split, NEG_CLASS, f"blank_{j:04d}.jpg")
            with Image.open(row["path"]) as im:
                save_gray_square(im, dest)

    # Add diverse negative samples into 'unknown':
    # 1. Real human faces (Olivetti faces)
    rng = np.random.default_rng(SEED)
    faces = (fetch_olivetti_faces().images * 255.0).clip(0, 255).astype(np.uint8)
    f_perm = rng.permutation(len(faces))
    for j, idx in enumerate(f_perm[:280]):
        save_gray_square(Image.fromarray(faces[idx], mode="L"), os.path.join(OUT_DIR, "train", NEG_CLASS, f"face_{j:04d}.jpg"))
    for j, idx in enumerate(f_perm[280:340]):
        save_gray_square(Image.fromarray(faces[idx], mode="L"), os.path.join(OUT_DIR, "val", NEG_CLASS, f"face_{j:04d}.jpg"))
    for j, idx in enumerate(f_perm[340:400]):
        save_gray_square(Image.fromarray(faces[idx], mode="L"), os.path.join(OUT_DIR, "test", NEG_CLASS, f"face_{j:04d}.jpg"))

    # 2. Everyday apparel/objects (Fashion-MNIST) & handwritten digits (MNIST)
    (fxtr, _), (fxte, _) = keras.datasets.fashion_mnist.load_data()
    for j, idx in enumerate(rng.permutation(len(fxtr))[:350]):
        save_gray_square(Image.fromarray(fxtr[idx], mode="L"), os.path.join(OUT_DIR, "train", NEG_CLASS, f"fash_{j:04d}.jpg"))
    f_test_perm = rng.permutation(len(fxte))
    for j, idx in enumerate(f_test_perm[:80]):
        save_gray_square(Image.fromarray(fxte[idx], mode="L"), os.path.join(OUT_DIR, "val", NEG_CLASS, f"fash_{j:04d}.jpg"))
    for j, idx in enumerate(f_test_perm[80:160]):
        save_gray_square(Image.fromarray(fxte[idx], mode="L"), os.path.join(OUT_DIR, "test", NEG_CLASS, f"fash_{j:04d}.jpg"))

    (mxtr, _), (mxte, _) = keras.datasets.mnist.load_data()
    for j, idx in enumerate(rng.permutation(len(mxtr))[:150]):
        save_gray_square(Image.fromarray(mxtr[idx], mode="L"), os.path.join(OUT_DIR, "train", NEG_CLASS, f"digit_{j:04d}.jpg"))
    m_test_perm = rng.permutation(len(mxte))
    for j, idx in enumerate(m_test_perm[:35]):
        save_gray_square(Image.fromarray(mxte[idx], mode="L"), os.path.join(OUT_DIR, "val", NEG_CLASS, f"digit_{j:04d}.jpg"))
    for j, idx in enumerate(m_test_perm[35:70]):
        save_gray_square(Image.fromarray(mxte[idx], mode="L"), os.path.join(OUT_DIR, "test", NEG_CLASS, f"digit_{j:04d}.jpg"))

    # 3. Natural scene crops (flower & temple)
    sample_imgs = load_sample_images().images
    for split, n_crops in [("train", 120), ("val", 30), ("test", 30)]:
        for j in range(n_crops):
            src = sample_imgs[j % len(sample_imgs)]
            h, w, _ = src.shape
            ch = int(rng.integers(140, min(h, w)))
            y0 = int(rng.integers(0, h - ch + 1))
            x0 = int(rng.integers(0, w - ch + 1))
            crop = Image.fromarray(src[y0:y0 + ch, x0:x0 + ch])
            save_gray_square(crop, os.path.join(OUT_DIR, split, NEG_CLASS, f"scene_{j:04d}.jpg"))

    # 4. Synthetic geometric/gradient/noise negatives
    synth_n = generate_synthetic_negatives(OUT_DIR, {"train": 170, "val": 40, "test": 40}, rng)
    print(f"Added {synth_n} synthetic negative images.")

    for split in ["train", "val", "test"]:
        sdir = os.path.join(OUT_DIR, split)
        classes = sorted(os.listdir(sdir))
        total = sum(len(os.listdir(os.path.join(sdir, c))) for c in classes)
        neg_n = len(os.listdir(os.path.join(sdir, NEG_CLASS)))
        print(f"Split {split:5s}: {total:6d} images ({len(classes)} classes, unknown={neg_n})")


if __name__ == "__main__":
    main()
