import os
import json
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, Label


# Config
MODEL_PATH = r"yolov8n.onnx"
CONF_THRESHOLD = 0.4
OUTPUT_JSON = "output_raw.json"

# Helper functions
def safe_read_image(path):
    """Read an image safely (PIL fallback). Returns a BGR numpy array."""
    try:
        pil = Image.open(path).convert("RGB")
        arr = np.array(pil)
        bgr = arr[:, :, ::-1].copy()
        return bgr
    except Exception as e:
        raise FileNotFoundError(f"Unable to read image: {path}\n{e}")


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize & pad image to new_shape while keeping aspect ratio."""
    h0, w0 = im.shape[:2]
    new_h, new_w = new_shape
    scale = min(new_w / w0, new_h / h0)
    unpad_w, unpad_h = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(im, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    pad_w = new_w - unpad_w
    pad_h = new_h - unpad_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (left, top)


def run_inference(model_path, image_path):
    """Run ONNX inference and return detections JSON."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load ONNX model
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape

    resolved = [(-1 if s is None else s) for s in input_shape]
    if len(resolved) >= 4:
        _, c_in, H_model, W_model = resolved[:4]
    else:
        c_in, H_model, W_model = 3, 640, 640
    if H_model == -1 or W_model == -1:
        H_model, W_model = 480, 640

    # Read image + preprocess
    orig_img = safe_read_image(image_path)
    img_input, scale, pad = letterbox(orig_img, new_shape=(H_model, W_model))
    img_rgb = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :].astype(np.float32)

    # Run inference
    outputs = session.run(None, {input_name: img_chw})
    arr = np.array(outputs[0])
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = np.squeeze(arr).T

    # YOLOv8 style parsing
    boxes = arr[:, :4]
    objectness = arr[:, 4]
    class_scores = arr[:, 5:]
    scores = objectness[:, None] * class_scores
    confidences = np.max(scores, axis=1)
    class_ids = np.argmax(scores, axis=1)

    mask = confidences > CONF_THRESHOLD
    filtered_classes = class_ids[mask].tolist()
    filtered_scores = confidences[mask].tolist()

    detections = []
    for i in np.where(mask)[0]:
        detections.append(
            {
                "class_id": int(class_ids[i]),
                "score": float(confidences[i]),
                "bbox": boxes[i].tolist(),
            }
        )

    # Prepare JSON
    json_ready = {
        "model": os.path.basename(model_path),
        "image": os.path.basename(image_path),
        "detections": {
            "count": len(detections),
            "classes": filtered_classes,
            "scores": filtered_scores,
            "details": detections[:50],
        },
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(json_ready, f, indent=2)

    return json_ready

# Tkinter UI
class YOLO_UI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO ONNX Inference UI")
        self.root.geometry("500x400")
        self.image_path = None

        Label(root, text="YOLO ONNX Inference", font=("Arial", 16, "bold")).pack(pady=10)

        self.preview_label = Label(root, text="No image selected", fg="gray")
        self.preview_label.pack(pady=5)

        tk.Button(root, text="Select Image", command=self.select_image, width=20).pack(pady=5)
        tk.Button(root, text="Run Inference", command=self.run_inference, width=20).pack(pady=5)

        self.result_label = Label(root, text="", wraplength=400, justify="center")
        self.result_label.pack(pady=10)

    def select_image(self):
        filetypes = [("Image files", "*.jpg *.jpeg *.png *.bmp")]
        filepath = filedialog.askopenfilename(title="Select Image", filetypes=filetypes)
        if filepath:
            self.image_path = filepath
            img = Image.open(filepath)
            img.thumbnail((200, 200))
            img_tk = ImageTk.PhotoImage(img)
            self.preview_label.config(image=img_tk, text="")
            self.preview_label.image = img_tk

    def run_inference(self):
        if not self.image_path:
            messagebox.showerror("Error", "Please select an image first.")
            return
        try:
            result = run_inference(MODEL_PATH, self.image_path)
            msg = f"✅ {len(result['detections']['details'])} detections\nSaved to {OUTPUT_JSON}"
            self.result_label.config(text=msg)
            messagebox.showinfo("Success", msg)
        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = YOLO_UI(root)
    root.mainloop()
