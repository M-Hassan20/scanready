import time
import numpy as np
import gradio as gr
from PIL import Image, ImageOps
import tensorflow as tf

MODEL_PATH = "scanready_mobilenetv2_int8.tflite"
DEFAULT_THRESHOLD = 0.50  # Replace with your tuned t_comb from Experiment 3

# Load TFLite model once at startup
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def assess_document(image: Image.Image, threshold: float):
    if image is None:
        return {}, "Please upload or capture a document photo."

    t0 = time.perf_counter()

    # 1. Fix smartphone EXIF orientation & resize to MobileNetV2 input (224x224)
    img = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)

    # 2. MobileNetV2 preprocess_input: scale [0, 255] -> [-1.0, 1.0]
    arr = (arr / 127.5) - 1.0
    input_tensor = np.expand_dims(arr, axis=0)

    # 3. Run TFLite inference
    interpreter.set_tensor(input_details[0]["index"], input_tensor)
    interpreter.invoke()
    prob_retake = float(interpreter.get_tensor(output_details[0]["index"])[0][0])
    prob_accept = 1.0 - prob_retake

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Decision based on tuned validation threshold
    if prob_retake >= threshold:
        verdict = (
            f"### ❌ Retake Required (Retake Score: {prob_retake:.1%} | {latency_ms:.1f} ms)\n"
            "Document shows blur, glare, shadow, or framing degradation that risks OCR failure. "
            "Hold steady, avoid overhead glare, and recapture."
        )
    else:
        verdict = (
            f"### ✅ Acceptable for OCR (Quality Score: {prob_accept:.1%} | {latency_ms:.1f} ms)\n"
            "Document passes pre-OCR quality gating and is ready for text extraction."
        )

    confidences = {
        "Acceptable": round(prob_accept, 4),
        "Retake required": round(prob_retake, 4),
    }
    return confidences, verdict


with gr.Blocks(title="ScanReady — Pre-OCR Document Quality Gate") as demo:
    gr.Markdown(
        "# ScanReady: Document Capture Quality Gate\n"
        "Upload a document scan or capture one live with your camera to verify OCR readiness."
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(
                type="pil",
                sources=["upload", "webcam"],
                label="Document Image (Upload or Camera)",
            )
            thresh_slider = gr.Slider(
                minimum=0.10,
                maximum=0.90,
                value=DEFAULT_THRESHOLD,
                step=0.01,
                label="Retake Decision Threshold (Lower = Stricter Gate)",
            )
            submit_btn = gr.Button("Check Document Quality", variant="primary")

        with gr.Column(scale=1):
            verdict_md = gr.Markdown("### Ready\nUpload or capture an image to begin.")
            label_out = gr.Label(num_top_classes=2, label="Class Probabilities")

    submit_btn.click(
        fn=assess_document,
        inputs=[img_input, thresh_slider],
        outputs=[label_out, verdict_md],
    )
    img_input.change(
        fn=assess_document,
        inputs=[img_input, thresh_slider],
        outputs=[label_out, verdict_md],
    )

if __name__ == "__main__":
    demo.launch(share=True)