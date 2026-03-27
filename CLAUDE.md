# Project: LSTM-Based Insider Threat Detection (PyTorch rebuild)

**Dataset:** CERT Insider Threat Dataset r4.2 (located at `~/data/cert-r4.2/`)

**Goal:** Rebuild the dual-input LSTM insider threat detector in PyTorch, train on full dataset using Colab T4, serve via FastAPI + Streamlit, track experiments with MLflow.

## Architecture

Dual-input LSTM: sequence branch (token embeddings → 2-layer LSTM) + feature branch (numerical features → RepeatVector equivalent)

- **Sequence input:** `(batch, 200)` int tokens from `EVENT_VOCAB` (16 tokens)
- **Feature input:** `(batch, 6)` float32 — `avg_hour`, `after_hours_ratio`, `weekend_ratio`, `usb_count`, `email_external_ratio`, `http_jobsite_ratio`
- **LSTM Layer 1:** hidden=128, dropout=0.3, return all hidden states
- **LSTM Layer 2:** hidden=64, dropout=0.3, return last hidden state only
- **Concatenate** LSTM output (64) + features (6) → Dense(32, ReLU) → Dropout(0.2) → Dense(1, Sigmoid)
- **Total params:** ~137K

## Data Pipeline Constants

- Window size: 30 days, step: 1 day
- Max sequence length: 200 tokens per window
- User-level train/val/test split: 70/15/15
- `http.csv`: convert to Parquet first (chunked), then process full file

## EVENT_VOCAB (16 tokens)

| Token | ID |
|---|---|
| UNKNOWN | 0 |
| NORMAL_LOGIN | 1 |
| AFTERHOURS_LOGIN | 2 |
| WEEKEND_LOGIN | 3 |
| LOGOFF | 4 |
| USB_CONNECT | 5 |
| USB_DISCONNECT | 6 |
| FILE_OPEN | 7 |
| FILE_COPY | 8 |
| LARGE_FILE_ACTIVITY | 9 |
| HTTP_NORMAL | 10 |
| HTTP_JOBSITE | 11 |
| HTTP_CLOUD_STORAGE | 12 |
| EMAIL_NORMAL | 13 |
| EMAIL_WITH_ATTACHMENT | 14 |
| EMAIL_EXTERNAL | 15 |

## Key Domains

- **Job sites:** linkedin, indeed, glassdoor, monster, careerbuilder
- **Cloud storage:** dropbox, drive.google, onedrive, box.com, wetransfer
- **Org email domain:** @dtaa.com

## Ground Truth

`answers/insiders.csv` → filter `dataset==4.2` → 70 threat users with start/end dates

## Training

- **Environment:** Google Colab T4 (15GB VRAM)
- **Loss:** Weighted BCE (class_weight capped at 20x)
- **Optimizer:** Adam(lr=0.001)
- **Callbacks:** EarlyStopping on val PR-AUC, ReduceLR, ModelCheckpoint
- **Primary metric:** PR-AUC (not ROC-AUC)

## Current Phase

**Phase 1 — Data Pipeline**

## Stack

PyTorch · FastAPI · Streamlit · MLflow

## Framework Note

This is a PyTorch rebuild of a TensorFlow/Keras original. All code must use PyTorch, not TensorFlow.
