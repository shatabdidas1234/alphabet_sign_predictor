# SignSage Studio — Indian Sign Language (A–Z) CNN & Web App

A singular-page Indian Sign Language (ISL) Alphabet Recognition web application built on the Kaggle **Indian Sign Language Alphabet Dataset** (`rushilverma07/indian-sign-language-alphabet-dataset`) with a custom Separable Residual CNN, unknown-image rejection, Grad-CAM explainability, inline history, and a **Sage Green + Warm Ivory** Glassmorphism & Neumorphism UI supporting Light and Dark modes.

## Features
- **Leak-Free Dataset Pipeline (`ml/prepare_data.py`)**: Deduplicates exact image hashes before splitting recording sequences across `train`, `val`, and `test`, and builds a diverse `unknown` class (blank/background frames, human faces, apparel/objects, digits, natural scenes, and synthetic textures).
- **Custom Separable Residual CNN (`ml/train_cnn.py`)**: 4-stage residual separable CNN with background-randomization augmentation, label smoothing, and validation-calibrated confidence/entropy rejection for unknown images.
- **Singular Sign Recognition & History Page (`/` in `app/`)**:
  - Drag-and-drop upload, clipboard paste (`Ctrl+V`), optional webcam capture, auto-contrast normalization, and quick held-out test samples.
  - Inline prediction verdict, top-5 probability bars, Grad-CAM spatial attention triptych, and Web Speech readout.
  - Inline filterable, searchable prediction History log with one-click reload into the viewer and individual/bulk deletion.

## Running Locally
```powershell
C:\Users\Lenovo\anaconda3\python.exe app\app.py
```
Then open `http://127.0.0.1:5000` in your browser.
