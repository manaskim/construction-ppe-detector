---
title: Construction PPE Detection
emoji: 🦺
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
---

# Construction PPE Detection

A Streamlit application using a fine-tuned YOLO11n model to detect construction PPE-related classes.

## Add the trained model

Copy your trained `best.pt` file into:

`models/best.pt`

The app expects the model at that exact path.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Space and choose **Docker** as the SDK.
2. Upload all project files.
3. Upload `best.pt` into the `models` folder.
4. Wait for the Space to build, then open the app.
