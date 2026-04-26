# AI Cinematic & Structural Image Stylizer

An end-to-end computer vision pipeline combining deep learning for structural preservation and classical CV for cinematic aesthetic grading.

## Technical Architecture
- **Structural Module (PyTorch):** Uses custom convolutional kernels (Sobel operators) to extract and enhance edge magnitudes, ensuring 100% preservation of facial geometry without generative hallucination.
- **Cinematic Module (OpenCV & NumPy):** Applies mathematical color space transformations and synthetic 35mm Gaussian noise distributions to achieve a high-fidelity vintage aesthetic.

## Tech Stack
- Python, OpenCV, NumPy
- PyTorch
- Streamlit (Web UI)

## How to Run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`