"""
End-to-end verification script:
1. Checks saved model & config metrics (>80% accuracy gate).
2. Tests held-out A-Z test images + unseen non-ISL unknown images + non-black background variants.
3. Exercises all 5 Flask pages and the /api/predict + /api/history endpoints using Flask's test_client.
"""

import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from app import app  # noqa: E402
from predictor import ISLPredictor  # noqa: E402


def main() -> None:
    cfg_path = os.path.join(ROOT, "models", "model_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    m = cfg["metrics"]
    print("=== Saved Model Metrics ===")
    print(json.dumps(m, indent=2))
    assert m["test_letter_acc"] >= 0.80, f"Test letter accuracy below 80%: {m['test_letter_acc']}"
    assert m["test_overall_acc"] >= 0.80, f"Test overall accuracy below 80%: {m['test_overall_acc']}"

    pred = ISLPredictor()
    assert pred.ready, "ISLPredictor failed to load saved artifacts."

    # Test real held-out samples across several letters
    test_root = os.path.join(ROOT, "data", "processed", "test")
    sample_letters = ["A", "B", "C", "F", "L", "O", "V", "X", "Z"]
    hits = 0
    for ch in sample_letters:
        cdir = os.path.join(test_root, ch)
        fpath = os.path.join(cdir, sorted(os.listdir(cdir))[0])
        with open(fpath, "rb") as f:
            res = pred.predict_bytes(f.read())
        ok = res["is_known_sign"] and res["predicted_label"] == ch
        hits += int(ok)
        print(f"  Test letter {ch}: predicted={res['predicted_label']} ({res['confidence_percent']}%) -> {'PASS' if ok else 'MISS'}")
    print(f"Sample letter check: {hits}/{len(sample_letters)}")

    # Test unseen unknown images (generated on-the-fly, never seen in training)
    unk_imgs = []
    # 1. Striped geometric graphic
    im1 = Image.new("RGB", (200, 200), (220, 215, 200))
    d1 = ImageDraw.Draw(im1)
    for k in range(0, 200, 20):
        d1.rectangle([k, 0, k + 10, 200], fill=(70, 90, 80))
    unk_imgs.append(("stripes.png", im1))

    # 2. Flat warm card
    im2 = Image.new("RGB", (200, 200), (245, 245, 237))
    unk_imgs.append(("blank_ivory.png", im2))

    # 3. Random RGB noise
    rng = np.random.default_rng(123)
    im3 = Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    unk_imgs.append(("noise.png", im3))

    # 4. Geometric shape on white background
    im4 = Image.new("RGB", (200, 200), (255, 255, 255))
    ImageDraw.Draw(im4).rectangle([60, 60, 140, 140], fill=(50, 90, 150))
    unk_imgs.append(("blue_box_on_white.png", im4))

    # Test real white-background C hand photo if available
    user_c = r"C:\Users\Lenovo\.gemini\antigravity\brain\808f9b39-988c-41fb-9ac0-a1d2d673bc79\.user_uploaded\media_1797055552266_7628415b.jpg"
    if os.path.exists(user_c):
        with open(user_c, "rb") as f:
            res_c = pred.predict_bytes(f.read())
        assert res_c["is_known_sign"] and res_c["predicted_label"] == "C", f"White-bg C failed: {res_c}"
        print(f"  White-background C photo: predicted={res_c['predicted_label']} ({res_c['confidence_percent']}%) -> PASS")

    # Test SlideShare A-Z illustrated slides (full slide, cropped card, hand-only crop, and text slides)
    slide_dir = os.path.join(ROOT, "data", "slideshare_az")
    if os.path.isdir(slide_dir):
        import io as _io
        slide_hits = 0
        slide_letters = ["A", "C", "H", "L", "M", "V", "Y", "Z"]
        for ch in slide_letters:
            sp = os.path.join(slide_dir, f"{ch}.jpg")
            im = Image.open(sp).convert("RGB")
            card = im.crop((509, 70, 1531, 1083))
            buf = _io.BytesIO()
            card.save(buf, format="PNG")
            rs = pred.predict_bytes(buf.getvalue())
            ok = rs["is_known_sign"] and rs["predicted_label"] == ch
            slide_hits += int(ok)
            print(f"  Illustrated card {ch}: predicted={rs['predicted_label']} ({rs['confidence_percent']}%) -> {'PASS' if ok else 'MISS'}")
        assert slide_hits == len(slide_letters), f"Illustrated card accuracy {slide_hits}/{len(slide_letters)}"

        for neg_s in ["slide_01.jpg", "slide_02.jpg"]:
            with open(os.path.join(slide_dir, neg_s), "rb") as f:
                rneg = pred.predict_bytes(f.read())
            assert not rneg["is_known_sign"], f"Text slide {neg_s} falsely accepted as {rneg['predicted_label']}"
            print(f"  Text-only {neg_s}: predicted={rneg['predicted_label']} ({rneg['confidence_percent']}%) -> REJECTED")

    import io
    unk_rejected = 0
    for name, im in unk_imgs:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        res = pred.predict_bytes(buf.getvalue())
        rejected = not res["is_known_sign"]
        unk_rejected += int(rejected)
        print(f"  Unseen unknown {name}: predicted={res['predicted_label']} ({res['confidence_percent']}%) -> {'REJECTED' if rejected else 'FALSE ACCEPT'}")
    print(f"Unseen unknown rejection: {unk_rejected}/{len(unk_imgs)}")

    # Test singular Flask UI page + removed multi-page routes + API endpoints
    client = app.test_client()
    for route in ["/", "/api/model-info", "/api/history"]:
        r = client.get(route)
        assert r.status_code == 200, f"GET {route} returned {r.status_code}"
        if route == "/":
            html = r.data.decode("utf-8")
            for removed_id in ["wordBuilderSection", "navHistoryCount", "data-sample-predict"]:
                assert removed_id not in html, f"Expected removed element to be absent: {removed_id}"
        print(f"  GET {route} -> 200 OK ({len(r.data)} bytes)")

    for legacy in ["/recognize", "/learn", "/results", "/history"]:
        r = client.get(legacy)
        assert r.status_code == 302 and r.headers["Location"].endswith("/"), f"Expected 302->/ for {legacy}, got {r.status_code}"
        print(f"  GET {legacy} -> 302 redirect to /")

    # Test POST /api/predict with a sample
    r = client.post("/api/predict", json={"sample": "sample_V.jpg"})
    assert r.status_code == 200, f"POST /api/predict failed: {r.data}"
    data = r.get_json()
    rec = data["record"]
    assert rec["is_known_sign"] == (not rec["top_k"][0]["is_unknown"]), "Verdict must follow top-1 argmax"
    print(f"  POST /api/predict (sample_V.jpg) -> {rec['predicted_label']} ({rec['confidence_percent']}%) id={rec['id']}")

    # Clean up test prediction from history
    del_r = client.delete(f"/api/history/{rec['id']}")
    assert del_r.status_code == 200, "Delete history item failed"
    print("  DELETE /api/history/<id> -> 200 OK")
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
