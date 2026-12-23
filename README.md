# 🧠 Mental Health Screening Assistant

A Streamlit decision-support prototype for text-based mental health distress screening and 7-day temporal risk tracking, powered by a fine-tuned RoBERTa sequence classification model.

> ⚠️ **Disclaimer:** This application is a **screening-support prototype, NOT a medical diagnosis tool**. Text is processed strictly in memory and is never stored or transmitted. If you or someone you know is in immediate danger or crisis, please contact local emergency services or a helpline:
> - **India (Tele-MANAS):** `14416` / `1800-891-4416`
> - **US:** Call or text `988`
> - **UK & ROI (Samaritans):** `116 123`

---

## ✨ Features

- **Single Check-in Analysis (`💬 Check in`)**
  - Classifies self-reported text across **7 categories**: `Anxiety`, `Bipolar`, `Depression`, `Normal`, `Personality disorder`, `Stress`, and `Suicidal`.
  - Computes a **composite Risk Score (`0–100`)** weighted by category severity (`Normal: 0`, `Stress: 1`, `Anxiety: 2`, `Bipolar: 2`, `Personality disorder: 2.5`, `Depression: 3`, `Suicidal: 4`).
  - Categorizes risk into four zones:
    - 🟢 **LOW** (`0 – 15`)
    - 🟡 **MILD** (`15 – 40`)
    - 🟠 **MODERATE** (`40 – 65`)
    - 🔴 **HIGH** (`65 – 100`)
  - Displays a category probability breakdown chart (Altair) and confidence gating (labels predictions below `0.70` confidence as **Uncertain**, unless safety flags are triggered).
  - Applies safety guardrails: regex-based crisis-language detection (with negation handling), suicidal probability threshold (`0.341`), and short-text reliability warnings (`< 4` words).

- **7-Day Timeline & Trajectory Analysis (`📅 7-day timeline`)**
  - Tracks multiple daily check-ins and applies exponential smoothing (`alpha = 0.6`) to reduce day-to-day noise.
  - Plots raw daily risk vs. smoothed risk over time alongside a daily breakdown table.
  - Generates trajectory alerts for **HIGH** (recent crisis signals), **SUSTAINED** (smoothed risk `>= 40` for 3+ consecutive days), and **RISING** (steep upward trend over the last 4 days).

---

## 📊 Model & Evaluation Metrics

The model in `mh_model/` uses `RobertaForSequenceClassification` (`12` layers, `12` attention heads, hidden size `768`, `max_len = 192`) with temperature scaling (`temperature = 1.3986`).

From `results.json`:

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| Baseline | 77.78% | 73.72% | 77.76% |
| **RoBERTa (Fine-tuned)** | **83.31%** | **81.58%** | **83.40%** |

- **Suicidal Class Safety Operating Point:** threshold `0.3406`, recall `88.71%`, precision `64.11%`.

---

## 📁 Project Structure

```text
.
├── .streamlit/
│   └── config.toml          # Streamlit theme & headless server configuration
├── mh_model/
│   ├── config.json          # RoBERTa model architecture config
│   ├── model.safetensors    # Fine-tuned model weights (tracked via Git LFS)
│   ├── screener_config.json # Label map, severity weights, temperature & thresholds
│   ├── tokenizer.json       # Tokenizer vocabulary & rules
│   ├── tokenizer_config.json
│   └── training_args.bin
├── app.py                   # Streamlit web application UI
├── assess.py                # MentalHealthScreener inference, safety rules & timeline logic
├── requirements.txt         # Python dependencies
├── results.json             # Evaluation metrics summary
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+ (tested on Python 3.12)
- [Git LFS](https://git-lfs.com/) (required to pull `mh_model/model.safetensors` when cloning)

### 1. Clone the repository

```bash
git lfs install
git clone https://github.com/Faizu-Emperor/mental-health.git
cd mental-health
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

By default `.streamlit/config.toml` sets `headless = true`, so open the local URL shown in your terminal (typically `http://localhost:8501`), or pass `--server.headless false` to open a browser tab automatically:

```bash
streamlit run app.py --server.headless false
```
