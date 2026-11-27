import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MOBILENET_PATH = BASE_DIR / "waste_classifier.keras"
YOLO_PATH = BASE_DIR / "waste_detection_best.pt"

# On Render, set DATABASE_PATH=/var/data/smartwaste.db after attaching a persistent disk.
DB_PATH = Path(os.environ.get("DATABASE_PATH", str(BASE_DIR / "smartwaste.db")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

def initialize_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS waste_events (
                event_id TEXT PRIMARY KEY,
                received_at TEXT,
                bin_id TEXT,
                waste_category TEXT,
                material_subtype TEXT,
                confidence REAL,
                weight_grams REAL,
                source TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS collections (
                collection_id TEXT PRIMARY KEY,
                event_id TEXT,
                material_subtype TEXT,
                collected_weight_grams REAL,
                collected_at TEXT,
                status TEXT DEFAULT 'verified',
                source TEXT DEFAULT 'simulated'
            )
        """)

def load_models():
    if not MOBILENET_PATH.is_file():
        raise FileNotFoundError(f"Missing model file: {MOBILENET_PATH.name}")
    if not YOLO_PATH.is_file():
        raise FileNotFoundError(f"Missing model file: {YOLO_PATH.name}")
    mobile = tf.keras.models.load_model(MOBILENET_PATH)
    yolo = YOLO(str(YOLO_PATH))
    return mobile, yolo

initialize_database()
mobilenet_model, yolo_model = load_models()

def save_waste_event(category, subtype, confidence, source):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO waste_events
            (event_id, received_at, bin_id, waste_category, material_subtype,
             confidence, weight_grams, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(uuid.uuid4()),
            datetime.now().astimezone().isoformat(timespec="seconds"),
            "DEMO-BIN-01",
            category,
            subtype,
            float(confidence),
            None,
            source
        ))

def get_detection_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT * FROM waste_events
            ORDER BY received_at DESC
            LIMIT 50
        """, conn)

def mobilenet_dashboard(image):
    if image is None:
        return {"Please upload an image": 0}
    image = image.convert("RGB").resize((160, 160))
    array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    predictions = mobilenet_model.predict(array, verbose=0)[0]
    results = {
        CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }
    index = int(np.argmax(predictions))
    save_waste_event(
        CLASS_NAMES[index].title(),
        CLASS_NAMES[index].title(),
        predictions[index],
        "MobileNetV2"
    )
    return results

def yolo_dashboard(image):
    if image is None:
        return None, {"Error": "Please upload or capture an image"}
    result = yolo_model.predict(image.convert("RGB"), conf=0.25, verbose=False)[0]
    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        name = yolo_model.names[class_id]
        confidence = float(box.conf[0])
        detections.append({
            "Material": name,
            "Confidence": round(confidence * 100, 2)
        })
        save_waste_event("Recyclable", name, confidence, "YOLO11n")
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    return annotated, {"Detections": detections}

def history_dashboard():
    return get_detection_history()

with gr.Blocks(title="Smart Waste Segregation", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # ♻️ Smart Waste Segregation System
    ### AI-Powered Waste Classification and Recycling Monitoring
    """)

    with gr.Tab("MobileNetV2 - Waste Classification"):
        mobile_input = gr.Image(type="pil", label="Upload Waste Image")
        mobile_button = gr.Button("Classify Waste")
        mobile_output = gr.Label(num_top_classes=6, label="Classification Results")
        mobile_button.click(
            fn=mobilenet_dashboard,
            inputs=mobile_input,
            outputs=mobile_output
        )

    with gr.Tab("YOLO11n - Recyclable Detection"):
        yolo_input = gr.Image(
            type="pil",
            sources=["upload", "webcam"],
            label="Upload or Capture Waste Image"
        )
        yolo_button = gr.Button("Detect Recyclables")
        yolo_image_output = gr.Image(label="Detection Result")
        yolo_result_output = gr.JSON(label="Detected Materials")
        yolo_button.click(
            fn=yolo_dashboard,
            inputs=yolo_input,
            outputs=[yolo_image_output, yolo_result_output]
        )

    with gr.Tab("Database - Detection History"):
        history_table = gr.Dataframe(
            value=history_dashboard(),
            label="Latest Detection Records",
            interactive=False
        )
        refresh_button = gr.Button("Refresh History")
        refresh_button.click(
            fn=history_dashboard,
            inputs=None,
            outputs=history_table
        )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "10000")),
        show_error=True
    )
