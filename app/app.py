"""
Flask backend for the singular SignSage ISL Recognition + History web application.
Provides a single-page UI at '/' plus JSON inference and history APIs.
"""

import base64
import json
import os
import threading
import uuid
from datetime import datetime
from flask import Flask, jsonify, redirect, render_template, request, url_for

from isl_catalog import ISL_BY_LETTER
from predictor import ISLPredictor

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
UPLOAD_DIR = os.path.join(APP_DIR, "static", "uploads")
SAMPLES_DIR = os.path.join(APP_DIR, "static", "samples")
HISTORY_PATH = os.path.join(ROOT_DIR, "data", "history.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

predictor = ISLPredictor()
_history_lock = threading.Lock()


def read_history() -> list[dict]:
    with _history_lock:
        if not os.path.exists(HISTORY_PATH):
            return []
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []


def write_history(items: list[dict]) -> None:
    with _history_lock:
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(items[:100], f, indent=2)


def compute_history_stats(history: list[dict]) -> dict:
    total = len(history)
    known = sum(1 for h in history if h.get("is_known_sign"))
    unknown = total - known
    avg_conf = round(sum(h.get("confidence_percent", 0.0) for h in history) / total, 1) if total else 0.0
    return {"total": total, "known": known, "unknown": unknown, "avg_conf": avg_conf}


def get_model_summary() -> dict:
    if not predictor.ready:
        predictor.load()
    cfg = predictor.config or {}
    metrics = cfg.get("metrics", {})
    return {
        "ready": predictor.ready,
        "num_classes": len(predictor.class_names) if predictor.class_names else 27,
        "img_size": f"{cfg.get('img_w', 96)}x{cfg.get('img_h', 96)}",
        "reject_below_percent": round(float(cfg.get("reject_below", 0.5)) * 100, 1),
        "test_overall_acc": round(float(metrics.get("test_overall_acc", 0.0)) * 100, 1),
        "test_letter_acc": round(float(metrics.get("test_letter_acc", 0.0)) * 100, 1),
        "test_unknown_acc": round(
            float(metrics.get("test_unknown_rejected_thresholded", metrics.get("test_unknown_acc", 0.0))) * 100, 1
        ),
        "epochs_trained": cfg.get("epochs_trained", 0),
    }


def list_sample_cards() -> list[dict]:
    if not os.path.isdir(SAMPLES_DIR):
        return []
    cards = []
    for fname in sorted(os.listdir(SAMPLES_DIR)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fname)[0].replace("sample_", "")
        label = "Unknown" if stem.lower() == "unknown" else stem.upper()
        cards.append({"filename": fname, "label": label, "url": f"/static/samples/{fname}"})
    return cards


@app.route("/")
def index_page():
    history = read_history()
    return render_template(
        "recognize.html",
        model_info=get_model_summary(),
        samples=list_sample_cards(),
        history=history,
        stats=compute_history_stats(history),
        latest_record=history[0] if history else None,
    )


@app.route("/recognize")
@app.route("/learn")
@app.route("/results")
@app.route("/history")
def legacy_routes_redirect():
    return redirect(url_for("index_page"))


@app.route("/api/model-info")
def api_model_info():
    return jsonify(get_model_summary())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not predictor.ready and not predictor.load():
        return jsonify({"error": "Model is not ready yet. Training may still be in progress."}), 503

    source_kind = "upload"
    enhance_contrast = False
    img_bytes = None
    orig_filename = "capture.png"

    if request.content_type and "application/json" in request.content_type:
        payload = request.get_json(silent=True) or {}
        enhance_contrast = bool(payload.get("enhance_contrast", False))
        if payload.get("sample"):
            sample_name = os.path.basename(str(payload["sample"]))
            sample_path = os.path.join(SAMPLES_DIR, sample_name)
            if not os.path.exists(sample_path):
                return jsonify({"error": "Sample image not found."}), 404
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
            source_kind = "sample"
            orig_filename = sample_name
        elif payload.get("data_url"):
            data_url = str(payload["data_url"])
            if "," not in data_url:
                return jsonify({"error": "Invalid image data URL."}), 400
            b64 = data_url.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
            source_kind = "webcam"
            orig_filename = "webcam_capture.png"
    else:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided."}), 400
        file = request.files["image"]
        if not file or not file.filename:
            return jsonify({"error": "Empty file upload."}), 400
        img_bytes = file.read()
        orig_filename = os.path.basename(file.filename)
        source_kind = request.form.get("source", "upload")
        enhance_contrast = request.form.get("enhance_contrast", "false").lower() == "true"

    if not img_bytes:
        return jsonify({"error": "Image payload is empty."}), 400

    try:
        result = predictor.predict_bytes(img_bytes, enhance_contrast=enhance_contrast)
    except Exception as exc:
        return jsonify({"error": f"Could not process image: {exc}"}), 400

    pred_id = uuid.uuid4().hex[:12]
    orig_rel = f"/static/uploads/{pred_id}_orig.png"
    input_rel = f"/static/uploads/{pred_id}_input.png"
    cam_rel = f"/static/uploads/{pred_id}_gradcam.png"

    result["images"]["original"].save(os.path.join(UPLOAD_DIR, f"{pred_id}_orig.png"))
    result["images"]["model_input"].save(os.path.join(UPLOAD_DIR, f"{pred_id}_input.png"))
    result["images"]["gradcam"].save(os.path.join(UPLOAD_DIR, f"{pred_id}_gradcam.png"))

    letter_meta = ISL_BY_LETTER.get(result["predicted_label"]) if result["is_known_sign"] else None

    record = {
        "id": pred_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": orig_filename,
        "source": source_kind,
        "enhance_contrast": enhance_contrast,
        "is_known_sign": result["is_known_sign"],
        "predicted_label": result["predicted_label"],
        "best_letter_candidate": result["best_letter_candidate"],
        "confidence": result["confidence"],
        "confidence_percent": result["confidence_percent"],
        "entropy": result["entropy"],
        "reject_threshold_percent": result["reject_threshold_percent"],
        "reason": result["reason"],
        "top_k": result["top_k"],
        "original_url": orig_rel,
        "model_input_url": input_rel,
        "gradcam_url": cam_rel,
        "reference_url": f"/static/reference_signs/{result['predicted_label']}.jpg" if result["is_known_sign"] else None,
        "letter_meta": letter_meta,
    }

    history = read_history()
    history.insert(0, record)
    write_history(history)

    return jsonify({"record": record, "history": history, "stats": compute_history_stats(history)})


@app.route("/api/history", methods=["GET"])
def api_history():
    history = read_history()
    return jsonify({"history": history, "stats": compute_history_stats(history)})


@app.route("/api/history/<item_id>", methods=["DELETE"])
def api_delete_history(item_id: str):
    history = read_history()
    kept = [h for h in history if h["id"] != item_id]
    if len(kept) == len(history):
        return jsonify({"error": "Item not found."}), 404
    for suffix in ("_orig.png", "_input.png", "_gradcam.png"):
        p = os.path.join(UPLOAD_DIR, f"{item_id}{suffix}")
        if os.path.exists(p):
            os.remove(p)
    write_history(kept)
    return jsonify({"deleted": item_id, "history": kept, "stats": compute_history_stats(kept)})


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    for fname in os.listdir(UPLOAD_DIR):
        if fname.endswith(".png"):
            os.remove(os.path.join(UPLOAD_DIR, fname))
    write_history([])
    return jsonify({"cleared": True, "history": [], "stats": compute_history_stats([])})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
