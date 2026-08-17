{\rtf1\ansi\ansicpg1252\cocoartf2869
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\margl1440\margr1440\vieww34000\viewh18200\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 # CaviAI \'97 AI-Powered Dental Cavity Detection System\
\
CaviAI is a deep learning vision pipeline built to detect dental caries (cavities) on bitewing radiographs. It utilizes CLAHE contrast enhancement and a customized YOLOv8 object detection architecture to flag subtle radiolucencies while reducing anatomical false positives from root and pulp areas.\
\
---\
\
## Key Features\
* **Adaptive Contrast Preprocessing:** Automatically applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to expose early enamel/dentine decay.\
* **Dual Visualization:** Renders bounding box locations with confidence metrics alongside continuous thermal heatmaps.\
* **Adjustable Thresholds:** Interactive UI controls for adjusting detection confidence and transparency overlays in real time.\
\
---\
\
## Project Structure\
```text\
\uc0\u9500 \u9472 \u9472  app.py              # Streamlit Web Application Interface\
\uc0\u9500 \u9472 \u9472  caviAIv3.pth        # Trained Model Weights File\
\uc0\u9500 \u9472 \u9472  requirements.txt    # Required Python Dependencies\
\uc0\u9492 \u9472 \u9472  README.md           # Project Documentation}