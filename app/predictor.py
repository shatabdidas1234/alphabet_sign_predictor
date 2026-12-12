"""
Model inference, Grad-CAM visual explanation, and unknown-image rejection
for the Indian Sign Language (A-Z) Recognition web application.
"""

import io
import json
import os
import threading
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


class ISLPredictor:
    def __init__(self, model_dir: str = MODEL_DIR) -> None:
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self.model = None
        self.grad_model = None
        self.class_names: list[str] = []
        self.config: dict = {}
        self.ready = False
        self.load()

    def load(self) -> bool:
        model_path = os.path.join(self.model_dir, "isl_cnn.keras")
        names_path = os.path.join(self.model_dir, "class_names.json")
        cfg_path = os.path.join(self.model_dir, "model_config.json")
        if not (os.path.exists(model_path) and os.path.exists(names_path) and os.path.exists(cfg_path)):
            self.ready = False
            return False

        with open(names_path, "r", encoding="utf-8") as f:
            self.class_names = json.load(f)
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.model = keras.models.load_model(model_path, compile=False)
        last_conv = self.model.get_layer("last_conv").output
        self.grad_model = keras.Model(self.model.inputs, [last_conv, self.model.output])
        self.ready = True
        return True

    @property
    def img_size(self) -> tuple[int, int]:
        return int(self.config.get("img_w", 96)), int(self.config.get("img_h", 96))

    @staticmethod
    def _isolate_uniform_backdrop(rgb: np.ndarray) -> np.ndarray:
        """
        If an image has a uniform non-black outer studio/wall backdrop (e.g. white),
        flood-fill connected border pixels and mask them to black so the hand
        silhouette matches the dark-backdrop training distribution.
        """
        border_px = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
        bg_color = np.median(border_px, axis=0)
        border_dist = np.linalg.norm(border_px - bg_color, axis=1)

        uniform_ratio = float((border_dist < 28.0).mean())
        if uniform_ratio < 0.70 or float(bg_color.mean()) < 35.0:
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

        fg_mask = (~bg_mask).astype(np.float32)
        fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0.7)
        return np.clip(rgb.astype(np.float32) * fg_mask[..., None], 0, 255).astype(np.uint8)

    def _preprocess_pil(self, pil_img: Image.Image, enhance_contrast: bool = False) -> tuple[Image.Image, np.ndarray]:
        img = ImageOps.exif_transpose(pil_img).convert("RGB")
        cleaned_rgb = self._isolate_uniform_backdrop(np.asarray(img))
        gray = Image.fromarray(cleaned_rgb, mode="RGB").convert("L")
        if enhance_contrast:
            gray = ImageOps.autocontrast(gray, cutoff=1)
        w, h = self.img_size
        fitted = ImageOps.fit(gray, (w, h), method=Image.Resampling.BILINEAR)
        arr = np.asarray(fitted, dtype=np.float32)[None, ..., None]  # (1, H, W, 1) in [0, 255]
        return fitted, arr

    def _compute_gradcam(self, arr: np.ndarray, class_idx: int) -> np.ndarray:
        x_tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_out, preds = self.grad_model(x_tensor, training=False)
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return np.zeros((arr.shape[1], arr.shape[2]), dtype=np.float32)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_out[0]
        heatmap = tf.reduce_sum(conv_map * pooled, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 1e-8:
            heatmap = heatmap / max_val
        heat_resized = tf.image.resize(heatmap[..., None], (arr.shape[1], arr.shape[2]))[..., 0]
        return heat_resized.numpy()

    @staticmethod
    def _overlay_heatmap(gray_img: Image.Image, heatmap: np.ndarray) -> Image.Image:
        """Blend an accessible Sage-to-Gold-to-Coral heatmap over the grayscale input."""
        base = np.asarray(gray_img.convert("RGB"), dtype=np.float32)
        h = np.clip(heatmap, 0.0, 1.0)
        # Smooth perceptual ramp: low=#42634D (sage), mid=#E2B95F (amber), high=#D95D39 (terracotta)
        r = np.interp(h, [0.0, 0.45, 1.0], [66, 226, 224])
        g = np.interp(h, [0.0, 0.45, 1.0], [99, 185, 88])
        b = np.interp(h, [0.0, 0.45, 1.0], [77, 95, 55])
        color = np.stack([r, g, b], axis=-1)
        alpha = (0.15 + 0.55 * h)[..., None]
        blended = np.clip(base * (1.0 - alpha) + color * alpha, 0, 255).astype(np.uint8)
        return Image.fromarray(blended, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR)

    def predict_bytes(
        self,
        image_bytes: bytes,
        enhance_contrast: bool = False,
    ) -> dict:
        if not self.ready and not self.load():
            raise RuntimeError("Model artifacts are not loaded yet. Please wait for training to complete.")

        pil_orig = Image.open(io.BytesIO(image_bytes))
        orig_rgb = ImageOps.exif_transpose(pil_orig).convert("RGB")
        fitted_gray, arr = self._preprocess_pil(pil_orig, enhance_contrast=enhance_contrast)

        with self._lock:
            probs = self.model.predict(arr, verbose=0)[0]
            top_idx = int(np.argmax(probs))
            grad_idx = top_idx
            neg_class = self.config.get("neg_class", "unknown")
            neg_idx = self.class_names.index(neg_class) if neg_class in self.class_names else -1

            # If top class is unknown, still highlight highest letter candidate if close, else unknown
            if top_idx == neg_idx and len(probs) > 1:
                sorted_idx = np.argsort(probs)[::-1]
                grad_idx = int(sorted_idx[0])

            heatmap = self._compute_gradcam(arr, grad_idx)

        top_prob = float(probs[top_idx])
        eps = 1e-8
        entropy = float(-np.sum(probs * np.log(np.clip(probs, eps, 1.0))) / np.log(len(probs)))
        reject_below = float(self.config.get("reject_below", 0.50))

        raw_top = self.class_names[top_idx]
        is_unknown_cls = raw_top == neg_class

        is_known = not is_unknown_cls
        if is_known:
            verdict = raw_top
            reason = f"Highest-probability ISL alphabet match: {raw_top} ({top_prob * 100:.1f}%)."
        else:
            verdict = "Unknown"
            reason = f"Highest-probability class is non-ISL / unknown imagery ({top_prob * 100:.1f}%)."

        order = np.argsort(probs)[::-1][:5]
        top_k = [
            {
                "label": "Unknown" if self.class_names[i] == neg_class else self.class_names[i],
                "is_unknown": self.class_names[i] == neg_class,
                "probability": round(float(probs[i]), 4),
                "percent": round(float(probs[i]) * 100.0, 1),
            }
            for i in order
        ]

        # Best A-Z candidate even when unknown
        letter_candidates = [item for item in top_k if not item["is_unknown"]]
        best_letter = letter_candidates[0]["label"] if letter_candidates else None

        orig_preview = ImageOps.fit(orig_rgb, (320, 320), method=Image.Resampling.BILINEAR)
        model_preview = fitted_gray.convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
        grad_preview = self._overlay_heatmap(fitted_gray, heatmap)

        return {
            "is_known_sign": is_known,
            "predicted_label": verdict,
            "best_letter_candidate": best_letter,
            "raw_top_class": raw_top,
            "confidence": round(top_prob, 4),
            "confidence_percent": round(top_prob * 100.0, 1),
            "entropy": round(entropy, 4),
            "reject_threshold_percent": round(reject_below * 100.0, 1),
            "reason": reason,
            "top_k": top_k,
            "images": {
                "original": orig_preview,
                "model_input": model_preview,
                "gradcam": grad_preview,
            },
        }
