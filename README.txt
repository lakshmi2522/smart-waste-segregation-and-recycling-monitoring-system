SMART WASTE - RENDER DEPLOYMENT STARTER

Files:
- app.py
- requirements.txt

Before deploying, put these two trained model files in the same folder:
- waste_classifier.keras
- waste_detection_best.pt

Do NOT upload your dataset or Colab notebook.

Render settings:
- Runtime: Python
- Build command: pip install -r requirements.txt
- Start command: python app.py

For persistent SQLite storage on Render:
1. Attach a persistent disk to the web service.
2. Set its mount path to /var/data.
3. Add environment variable DATABASE_PATH=/var/data/smartwaste.db

Important:
The model files are small enough for a normal GitHub repository. The Python ML libraries
are much larger and can take time to install. A 512 MB service may run out of memory when
loading TensorFlow and YOLO; use a service with at least 2 GB RAM for a more realistic
attempt. Confirm current Render pricing before selecting a paid plan.
