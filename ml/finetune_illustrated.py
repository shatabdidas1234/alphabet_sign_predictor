"""
Fine-tune the trained ISL_SepResCNN model on both the deduplicated Kaggle
dataset and augmented illustrated/poster ISL A-Z images (modeled on the
SlideShare A-Z Indian Sign Language deck), plus text-only/non-hand slide
negatives for the 'unknown' class.
"""

import json
import os
import time
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageOps
from tensorflow import keras

ROOT = r"c:\Users\Lenovo\Downloads\mini_project_chp8"
DATA_DIR = os.path.join(ROOT, "data", "processed")
SLIDE_DIR = os.path.join(ROOT, "data", "slideshare_az")
MODEL_DIR = os.path.join(ROOT, "models")
IMG_H, IMG_W = 96, 96
BATCH_SIZE = 64
EPOCHS = 8
NEG_CLASS = "unknown"
SEED = 108


def isolate_uniform_backdrop_rgb(rgb: np.ndarray) -> np.ndarray:
    border_px = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg_color = np.median(border_px, axis=0)
    border_dist = np.linalg.norm(border_px - bg_color, axis=1)
    if float((border_dist < 28.0).mean()) < 0.70 or float(bg_color.mean()) < 35.0:
        return rgb
    dist_map = np.linalg.norm(rgb.astype(np.float32) - bg_color[None, None, :], axis=2)
    candidate = (dist_map < 32.0).astype(np.uint8)
    _, labels = cv2.connectedComponents(candidate, connectivity=4)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border_labels.discard(0)
    if not border_labels:
        return rgb
    bg_mask = np.isin(labels, list(border_labels))
    fg_ratio = 1.0 - float(bg_mask.mean())
    if fg_ratio < 0.04 or fg_ratio > 0.90:
        return rgb
    fg_mask = cv2.GaussianBlur((~bg_mask).astype(np.float32), (3, 3), 0.7)
    return np.clip(rgb.astype(np.float32) * fg_mask[..., None], 0, 255).astype(np.uint8)


def load_split_into_ram(split: str, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    split_dir = os.path.join(DATA_DIR, split)
    for idx, cname in enumerate(class_names):
        cdir = os.path.join(split_dir, cname)
        for fname in sorted(os.listdir(cdir)):
            with Image.open(os.path.join(cdir, fname)) as im:
                arr = np.asarray(im.convert("L").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR), dtype=np.uint8)
            xs.append(arr[..., None])
            ys.append(idx)
    return np.stack(xs, axis=0), keras.utils.to_categorical(np.array(ys, dtype=np.int32), num_classes=len(class_names))


def clean_hand_crop(slide_rgb: Image.Image) -> Image.Image:
    """Crop the hand region and erase any leftover top letter-oval pixels with card cream."""
    arr = np.asarray(slide_rgb).copy()
    # Sample inner cream tone near top-right of card
    cream = np.median(arr[120:180, 1380:1480], axis=(0, 1)).astype(np.uint8)
    # Erase header region above y=432 where badge/text lives (keep tall fingers below y=432 intact;
    # for letters like H/A/L/V whose tips approach y=410..432, only erase the narrow center badge box)
    arr[70:440, 880:1160] = cream
    crop = Image.fromarray(arr).crop((515, 395, 1525, 1082))
    return crop


def to_model_uint8(pil_im: Image.Image, isolate_bg: bool = False) -> np.ndarray:
    rgb = np.asarray(pil_im.convert("RGB"))
    if isolate_bg:
        rgb = isolate_uniform_backdrop_rgb(rgb)
    gray = ImageOps.fit(Image.fromarray(rgb).convert("L"), (IMG_W, IMG_H), method=Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8)[..., None]


def build_illustrated_samples(class_names: list[str], rng: np.random.Generator):
    """Create disjoint train and val/test views from SlideShare A-Z and text slides."""
    tr_x, tr_y, va_x, va_y = [], [], [], []
    neg_idx = class_names.index(NEG_CLASS)

    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        cls_idx = class_names.index(ch)
        im = Image.open(os.path.join(SLIDE_DIR, f"{ch}.jpg")).convert("RGB")
        card = im.crop((509, 70, 1531, 1083))
        hand = clean_hand_crop(im)

        # Training augmentations (60 per letter across hand-only, inner card, full slide, & backdrop-isolated)
        for k in range(60):
            mode = k % 5
            if mode in (0, 1, 2):
                base = hand
            elif mode == 3:
                base = card
            else:
                base = im

            angle = float(rng.uniform(-11.0, 11.0))
            fill = tuple(int(v) for v in np.median(np.asarray(base)[0:5, :], axis=(0, 1)))
            aug = base.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill)

            # Random slight zoom/crop
            w, h = aug.size
            pad_x = int(w * rng.uniform(0.0, 0.08))
            pad_y = int(h * rng.uniform(0.0, 0.08))
            aug = aug.crop((pad_x, pad_y, w - pad_x, h - pad_y))

            aug = ImageEnhance.Contrast(aug).enhance(float(rng.uniform(0.82, 1.25)))
            aug = ImageEnhance.Brightness(aug).enhance(float(rng.uniform(0.85, 1.15)))

            iso = (k % 3 == 0) and (mode != 4)
            tr_x.append(to_model_uint8(aug, isolate_bg=iso))
            tr_y.append(cls_idx)

        # Held-out illustrated evaluation views (8 per letter: full slide, card, hand-only, isolated)
        eval_variants = [
            to_model_uint8(im, isolate_bg=False),
            to_model_uint8(card, isolate_bg=False),
            to_model_uint8(card, isolate_bg=True),
            to_model_uint8(hand, isolate_bg=False),
            to_model_uint8(hand, isolate_bg=True),
            to_model_uint8(hand.rotate(6, resample=Image.Resampling.BILINEAR, fillcolor=(226, 222, 196)), isolate_bg=False),
            to_model_uint8(card.rotate(-6, resample=Image.Resampling.BILINEAR, fillcolor=(226, 222, 196)), isolate_bg=False),
            to_model_uint8(ImageEnhance.Contrast(hand).enhance(1.2), isolate_bg=True),
        ]
        for arr in eval_variants:
            va_x.append(arr)
            va_y.append(cls_idx)

    # Add non-hand slides (title slide 1, text slide 2, and top text headers) as 'unknown'
    for s_name in ["slide_01.jpg", "slide_02.jpg"]:
        s_im = Image.open(os.path.join(SLIDE_DIR, s_name)).convert("RGB")
        for k in range(30):
            angle = float(rng.uniform(-8, 8))
            aug = s_im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
            tr_x.append(to_model_uint8(aug, isolate_bg=(k % 2 == 0)))
            tr_y.append(neg_idx)
        va_x.append(to_model_uint8(s_im, isolate_bg=False))
        va_y.append(neg_idx)

    n_cls = len(class_names)
    return (
        np.stack(tr_x, axis=0),
        keras.utils.to_categorical(np.array(tr_y, dtype=np.int32), num_classes=n_cls),
        np.stack(va_x, axis=0),
        keras.utils.to_categorical(np.array(va_y, dtype=np.int32), num_classes=n_cls),
    )


def augment_train_batch(x: tf.Tensor, y: tf.Tensor, neg_idx: int) -> tuple[tf.Tensor, tf.Tensor]:
    x = tf.cast(x, tf.float32)
    b = tf.shape(x)[0]
    y_cls = tf.argmax(y, axis=-1)
    is_letter = tf.cast(tf.not_equal(y_cls, neg_idx), tf.float32)[:, None, None, None]

    # Randomize near-black backgrounds up to pure white (255) on 35% of letter images
    bg_mask = tf.cast(x <= 16.0, tf.float32)
    bg_mask = tf.nn.avg_pool2d(bg_mask, ksize=3, strides=1, padding="SAME")
    base = tf.random.uniform((b, 1, 1, 1), 25.0, 255.0)
    grid = tf.image.resize(tf.random.uniform((b, 5, 5, 1), 20.0, 250.0), (IMG_H, IMG_W))
    mix = tf.random.uniform((b, 1, 1, 1), 0.0, 1.0)
    synth_bg = mix * base + (1.0 - mix) * grid
    use_bg = tf.cast(tf.random.uniform((b, 1, 1, 1)) < 0.35, tf.float32) * is_letter
    m = bg_mask * use_bg
    x = x * (1.0 - m) + synth_bg * m

    noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=4.5)
    use_noise = tf.cast(tf.random.uniform((b, 1, 1, 1)) < 0.20, tf.float32)
    x = tf.clip_by_value(x + noise * use_noise, 0.0, 255.0)
    return x, y


def evaluate_arrays(model: keras.Model, x: np.ndarray, y_onehot: np.ndarray, neg_idx: int):
    probs = model.predict(x.astype(np.float32), batch_size=128, verbose=0)
    y_true = y_onehot.argmax(axis=1)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    is_letter = y_true != neg_idx
    overall = float((y_pred == y_true).mean())
    letter = float((y_pred[is_letter] == y_true[is_letter]).mean()) if is_letter.any() else 0.0
    neg = float((y_pred[~is_letter] == neg_idx).mean()) if (~is_letter).any() else 0.0
    return probs, y_true, y_pred, conf, is_letter, overall, letter, neg


def main() -> None:
    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)

    with open(os.path.join(MODEL_DIR, "class_names.json"), "r", encoding="utf-8") as f:
        class_names = json.load(f)
    with open(os.path.join(MODEL_DIR, "model_config.json"), "r", encoding="utf-8") as f:
        old_cfg = json.load(f)
    neg_idx = class_names.index(NEG_CLASS)

    x_tr_k, y_tr_k = load_split_into_ram("train", class_names)
    x_va_k, y_va_k = load_split_into_ram("val", class_names)
    x_te_k, y_te_k = load_split_into_ram("test", class_names)

    x_tr_s, y_tr_s, x_va_s, y_va_s = build_illustrated_samples(class_names, rng)
    print(f"Illustrated samples: train={x_tr_s.shape}, eval={x_va_s.shape}")

    x_tr = np.concatenate([x_tr_k, x_tr_s], axis=0)
    y_tr = np.concatenate([y_tr_k, y_tr_s], axis=0)
    x_va = np.concatenate([x_va_k, x_va_s], axis=0)
    y_va = np.concatenate([y_va_k, y_va_s], axis=0)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
        .shuffle(len(x_tr), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(lambda xb, yb: augment_train_batch(xb, yb, neg_idx), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_va.astype(np.float32), y_va)).batch(128).prefetch(tf.data.AUTOTUNE)

    model = keras.models.load_model(os.path.join(MODEL_DIR, "isl_cnn.keras"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=4e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, "isl_cnn.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)
    ft_secs = round(time.time() - t0, 1)
    print(f"Fine-tuning finished in {ft_secs}s")

    # Evaluate Kaggle val, Kaggle test, and Illustrated eval sets
    _, _, _, _, _, va_all, va_let, va_neg = evaluate_arrays(model, x_va_k, y_va_k, neg_idx)
    _, y_true, y_pred, conf, is_letter, te_all, te_let, te_neg = evaluate_arrays(model, x_te_k, y_te_k, neg_idx)
    _, _, _, _, _, il_all, il_let, il_neg = evaluate_arrays(model, x_va_s, y_va_s, neg_idx)

    best_thresh = float(old_cfg.get("reject_below", 0.35))
    accepted = (y_pred != neg_idx) & (conf >= best_thresh)
    te_let_acc = float((accepted & (y_pred == y_true))[is_letter].mean())
    te_unk_rej = float((~accepted)[~is_letter].mean())

    per_class = {}
    for i, cname in enumerate(class_names):
        mask = y_true == i
        if mask.sum() > 0:
            per_class[cname] = round(float((y_pred[mask] == i).mean()), 4)

    print(f"KAGGLE TEST -> overall={te_all:.2%}, letters={te_let:.2%}, unknown={te_neg:.2%}")
    print(f"ILLUSTRATED EVAL -> overall={il_all:.2%}, letters={il_let:.2%}, slide_neg={il_neg:.2%}")

    model.save(os.path.join(MODEL_DIR, "isl_cnn.keras"))
    old_cfg["epochs_trained"] = int(old_cfg.get("epochs_trained", 0)) + len(hist.history["accuracy"])
    old_cfg["metrics"] = {
        "val_overall_acc": round(va_all, 4),
        "val_letter_acc": round(va_let, 4),
        "val_unknown_acc": round(va_neg, 4),
        "test_overall_acc": round(te_all, 4),
        "test_letter_acc": round(te_let, 4),
        "test_unknown_acc": round(te_neg, 4),
        "test_letter_acc_thresholded": round(te_let_acc, 4),
        "test_unknown_rejected_thresholded": round(te_unk_rej, 4),
        "illustrated_eval_acc": round(il_all, 4),
    }
    old_cfg["per_class_test_accuracy"] = per_class
    with open(os.path.join(MODEL_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(old_cfg, f, indent=2)
    print("Updated model and model_config.json.")


if __name__ == "__main__":
    main()
