"""
Train a fast, high-accuracy custom Residual/Separable CNN on the deduplicated
Kaggle ISL Alphabet (A-Z) + unknown dataset, evaluate on the held-out test set,
calibrate OOD rejection thresholds on validation data, and save artifacts.
"""

import json
import os
import time
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = r"c:\Users\Lenovo\Downloads\mini_project_chp8\data\processed"
MODEL_DIR = r"c:\Users\Lenovo\Downloads\mini_project_chp8\models"
IMG_H, IMG_W = 96, 96
BATCH_SIZE = 64
EPOCHS = 24
NEG_CLASS = "unknown"
SEED = 42


def load_split_into_ram(split: str, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    split_dir = os.path.join(DATA_DIR, split)
    for idx, cname in enumerate(class_names):
        cdir = os.path.join(split_dir, cname)
        for fname in sorted(os.listdir(cdir)):
            fpath = os.path.join(cdir, fname)
            with Image.open(fpath) as im:
                arr = np.asarray(im.convert("L").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR), dtype=np.uint8)
            xs.append(arr[..., None])
            ys.append(idx)
    x_arr = np.stack(xs, axis=0)
    y_arr = keras.utils.to_categorical(np.array(ys, dtype=np.int32), num_classes=len(class_names))
    return x_arr, y_arr


def augment_train_batch(x: tf.Tensor, y: tf.Tensor, neg_idx: int) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Vectorized domain randomization:
    - Replace black backgrounds on 40% of letter images with varied synthetic backgrounds
    - Mild blur on 20% of images + Gaussian noise on 20%
    """
    x = tf.cast(x, tf.float32)
    b = tf.shape(x)[0]

    y_cls = tf.argmax(y, axis=-1)
    is_letter = tf.cast(tf.not_equal(y_cls, neg_idx), tf.float32)[:, None, None, None]

    bg_mask = tf.cast(x <= 16.0, tf.float32)
    bg_mask = tf.nn.avg_pool2d(bg_mask, ksize=3, strides=1, padding="SAME")

    base = tf.random.uniform((b, 1, 1, 1), 25.0, 205.0)
    grid = tf.image.resize(tf.random.uniform((b, 5, 5, 1), 20.0, 215.0), (IMG_H, IMG_W))
    mix = tf.random.uniform((b, 1, 1, 1), 0.0, 1.0)
    synth_bg = mix * base + (1.0 - mix) * grid

    use_bg = tf.cast(tf.random.uniform((b, 1, 1, 1)) < 0.40, tf.float32) * is_letter
    m = bg_mask * use_bg
    x = x * (1.0 - m) + synth_bg * m

    blurred = tf.image.resize(tf.image.resize(x, (40, 40)), (IMG_H, IMG_W))
    use_blur = tf.random.uniform((b, 1, 1, 1)) < 0.20
    x = tf.where(use_blur, blurred, x)

    noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=5.0)
    use_noise = tf.cast(tf.random.uniform((b, 1, 1, 1)) < 0.20, tf.float32)
    x = tf.clip_by_value(x + noise * use_noise, 0.0, 255.0)
    return x, y


def sep_res_block(x: tf.Tensor, filters: int, name: str, pool: bool = True, is_last: bool = False) -> tf.Tensor:
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_proj")(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_proj_bn")(shortcut)

    y = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_sconv1")(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.Activation("relu", name=f"{name}_act1")(y)

    y = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_sconv2")(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)

    out = layers.Add(name=f"{name}_add")([shortcut, y])
    out = layers.Activation("relu", name="last_conv" if is_last else f"{name}_out")(out)
    if pool:
        out = layers.MaxPooling2D(2, name=f"{name}_pool")(out)
    return out


def build_model(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(IMG_H, IMG_W, 1), name="image_input")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    # Training-only geometric/photometric augmentation
    x = layers.RandomRotation(0.05, fill_mode="nearest", name="aug_rot")(x)
    x = layers.RandomZoom(0.10, fill_mode="nearest", name="aug_zoom")(x)
    x = layers.RandomTranslation(0.07, 0.07, fill_mode="nearest", name="aug_shift")(x)
    x = layers.RandomContrast(0.20, value_range=(0, 1), name="aug_contrast")(x)
    x = layers.RandomBrightness(0.15, value_range=(0, 1), name="aug_bright")(x)

    # Crisp spatial stem (96 -> 48)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_act")(x)
    x = layers.MaxPooling2D(2, name="stem_pool")(x)

    # Residual separable stages (48 -> 24 -> 12 -> 6)
    x = sep_res_block(x, 64, "stage1", pool=True)
    x = sep_res_block(x, 112, "stage2", pool=True)
    x = sep_res_block(x, 160, "stage3", pool=True)
    x = sep_res_block(x, 224, "stage4", pool=False, is_last=True)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.30, name="drop1")(x)
    x = layers.Dense(192, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.20, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="ISL_SepResCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1.5e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def compute_class_weights(y_onehot: np.ndarray) -> dict[int, float]:
    counts = y_onehot.sum(axis=0)
    median = float(np.median(counts))
    weights = np.clip(median / np.maximum(counts, 1.0), 0.55, 1.45)
    return {i: float(w) for i, w in enumerate(weights)}


def evaluate_arrays(model: keras.Model, x: np.ndarray, y_onehot: np.ndarray, neg_idx: int):
    probs = model.predict(x.astype(np.float32), batch_size=128, verbose=0)
    y_true = y_onehot.argmax(axis=1)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    is_letter = y_true != neg_idx
    overall_acc = float((y_pred == y_true).mean())
    letter_acc = float((y_pred[is_letter] == y_true[is_letter]).mean())
    neg_acc = float((y_pred[~is_letter] == neg_idx).mean())
    return probs, y_true, y_pred, conf, is_letter, overall_acc, letter_acc, neg_acc


def main() -> None:
    keras.utils.set_random_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    class_names = sorted(os.listdir(os.path.join(DATA_DIR, "train")))
    neg_idx = class_names.index(NEG_CLASS)

    t_load = time.time()
    x_tr, y_tr = load_split_into_ram("train", class_names)
    x_va, y_va = load_split_into_ram("val", class_names)
    x_te, y_te = load_split_into_ram("test", class_names)
    print(f"Loaded into RAM in {time.time() - t_load:.1f}s -> train={x_tr.shape}, val={x_va.shape}, test={x_te.shape}")

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
        .shuffle(len(x_tr), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(lambda xb, yb: augment_train_batch(xb, yb, neg_idx), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_va.astype(np.float32), y_va)).batch(128).prefetch(tf.data.AUTOTUNE)

    class_weights = compute_class_weights(y_tr)
    model = build_model(len(class_names))
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, "isl_cnn.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    train_secs = round(time.time() - t0, 1)
    print(f"\nTraining finished in {train_secs}s")

    # Calibrate confidence threshold on validation set
    _, val_true, val_pred, val_conf, val_is_letter, val_all, val_let, val_neg = evaluate_arrays(
        model, x_va, y_va, neg_idx
    )
    print(f"VAL -> overall={val_all:.2%}, letters={val_let:.2%}, unknown={val_neg:.2%}")

    best_thresh = 0.50
    best_score = -1.0
    threshold_table = []
    for t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        accepted = (val_pred != neg_idx) & (val_conf >= t)
        let_ok = float((accepted & (val_pred == val_true))[val_is_letter].mean())
        unk_rej = float((~accepted)[~val_is_letter].mean())
        bal = 0.65 * let_ok + 0.35 * unk_rej
        threshold_table.append({"threshold": t, "letter_acc": round(let_ok, 4), "unknown_reject": round(unk_rej, 4)})
        if bal > best_score:
            best_score = bal
            best_thresh = t

    # Final evaluation on held-out test set
    _, y_true, y_pred, conf, is_letter, test_all, test_let, test_neg = evaluate_arrays(
        model, x_te, y_te, neg_idx
    )
    accepted = (y_pred != neg_idx) & (conf >= best_thresh)
    test_let_accepted = float((accepted & (y_pred == y_true))[is_letter].mean())
    test_unk_rejected = float((~accepted)[~is_letter].mean())

    per_class = {}
    for i, cname in enumerate(class_names):
        mask = y_true == i
        if mask.sum() > 0:
            per_class[cname] = round(float((y_pred[mask] == i).mean()), 4)

    print(f"\nTEST (all 27 classes): {test_all:.2%}")
    print(f"TEST (A-Z letters raw): {test_let:.2%}")
    print(f"TEST (unknown raw):     {test_neg:.2%}")
    print(f"TEST (with threshold={best_thresh:.2f}): letters_accepted={test_let_accepted:.2%}, unknown_rejected={test_unk_rejected:.2%}")

    model.save(os.path.join(MODEL_DIR, "isl_cnn.keras"))
    with open(os.path.join(MODEL_DIR, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    config = {
        "img_h": IMG_H,
        "img_w": IMG_W,
        "neg_class": NEG_CLASS,
        "reject_below": best_thresh,
        "epochs_trained": len(history.history["accuracy"]),
        "train_seconds": train_secs,
        "metrics": {
            "val_overall_acc": round(val_all, 4),
            "val_letter_acc": round(val_let, 4),
            "val_unknown_acc": round(val_neg, 4),
            "test_overall_acc": round(test_all, 4),
            "test_letter_acc": round(test_let, 4),
            "test_unknown_acc": round(test_neg, 4),
            "test_letter_acc_thresholded": round(test_let_accepted, 4),
            "test_unknown_rejected_thresholded": round(test_unk_rejected, 4),
        },
        "threshold_sweep": threshold_table,
        "per_class_test_accuracy": per_class,
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in history.history.items()},
    }
    with open(os.path.join(MODEL_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("Saved model and metadata to", MODEL_DIR)


if __name__ == "__main__":
    main()
