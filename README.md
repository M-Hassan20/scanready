# ScanReady: Lightweight Pre-OCR Document Capture Quality Gate

ScanReady is a fast, mobile-ready binary image quality classifier (**Acceptable** vs. **Retake required**) designed to intercept blurry, washed-out, or illegible smartphone document captures *before* downstream OCR processing.

## Key Highlights
- **Curated 1,910-Image Benchmark Corpus:** Combines **1,710** annotated images from SmartDoc-QA (validated with **Cohen's $\kappa = 0.6958$** / $86.89\%$ raw agreement across a 122-image double-annotated overlap) with **200** custom-captured portrait smartphone document images spanning 20 documents $\times$ 10 controlled degradation conditions.
- **Leakage-Free Evaluation Protocol:** Grouped strictly by `page_group_id` across 60/20/20 `train`/`val`/`test` splits so multiple shots of the same physical sheet never cross splits.
- **Domain Adaptation Gains:** Fine-tuning MobileNetV2 on combined SmartDoc-QA + oversampled local phone captures boosts held-out smartphone test accuracy from **87.50%** (zero-shot) to **95.00%** ($38/40$, Macro F1 = **0.9479**, ROC-AUC = **0.9635**).
- **Edge Deployment Ready:** Exported as a dynamic-range quantized TensorFlow Lite model (`scanready_mobilenetv2_int8.tflite`) with an interactive Gradio web/camera demo (`app.py`).

## Benchmark Results

| Model | Test Split | Accuracy | Macro F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Variance of Laplacian ($t=258.43$) | SmartDoc Test ($N=342$) | 63.74% | 0.6200 | 0.7405 | — |
| Variance of Laplacian ($t=258.43$) | Local Phone Test ($N=40$) | 85.00% | 0.8364 | 0.9635 | — |
| SmartDoc-Only MobileNetV2 ($t=0.67$) | SmartDoc Test ($N=342$) | 67.54% | 0.6562 | 0.7759 | 0.7999 |
| SmartDoc-Only MobileNetV2 ($t=0.67$) | Zero-Shot Local Test ($N=40$) | 87.50% | 0.8730 | 0.9323 | 0.9370 |
| **Domain-Adapted MobileNetV2 ($t=0.49$)** | **SmartDoc Test ($N=342$)** | **70.18%** | **0.6984** | **0.7742** | **0.7990** |
| **Domain-Adapted MobileNetV2 ($t=0.49$)** | **Local Phone Test ($N=40$)** | **95.00%** | **0.9479** | **0.9635** | **0.9586** |
| **Domain-Adapted MobileNetV2 ($t=0.49$)** | **Combined Test ($N=382$)** | **72.77%** | **0.7241** | **0.8092** | **0.8208** |

## Quickstart (Local Demo)
```bash
pip install gradio tensorflow pillow numpy
python app.py