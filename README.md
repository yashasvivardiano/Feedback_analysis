# Intelligent Customer Feedback Analysis System

This project analyzes, summarizes, and predicts sentiment from customer feedback (emails, chats, social media).

## Setup

1. Create venv and install dependencies:
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords wordnet omw-1.4
```

Windows note (DLL / GPU issues): If you see a Torch DLL error on Windows, install CPU-only PyTorch:
```bash
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
```

2. Generate dataset (1,000+ rows):
```bash
python scripts/generate_feedback.py --output data/simulated_feedback.csv --num_rows 1500
```

3. Preprocess data:
```bash
python src/data_preprocessing.py --input data/simulated_feedback.csv --output data/cleaned_feedback.csv
```

4. Train sentiment model:
```bash
python src/train_sentiment_model.py --input data/cleaned_feedback.csv --model_dir models/distilbert
```

5. Summarize long feedback:
```bash
python src/summarization.py --input data/cleaned_feedback.csv --output data/summaries.csv
```

6. Generate insights and forecast:
```bash
python src/insights.py --input data/cleaned_feedback.csv --report outputs/AI_insights_report.pdf
```

7. Run Streamlit app:
```bash
python -m streamlit run app/streamlit_app.py
```

Upload a CSV with a `text` or `cleaned_text` column. The app will:
- run sentiment classification (uses saved DistilBERT if present)
- show short and detailed summaries for a sample
- surface top terms and provide a simple QA over the corpus

## Structure
- `scripts/` data generation
- `src/` processing, training, summarization, insights
- `app/` Streamlit UI
- `data/` CSV files
- `models/` saved models
- `outputs/` reports and charts

## Submission Checklist (maps to assignment parts)

- Part 1 – Data Handling:
  - Dataset: `data/cleaned_feedback.csv` (from `data/simulated_feedback.csv`)
  - Code: `src/data_preprocessing.py`, `scripts/generate_feedback.py`
- Part 2 – Sentiment Classification:
  - Model code: `src/train_sentiment_model.py`
  - Saved model: `models/distilbert/`, `models/distilbert/sentiment_model.pkl`
  - Metrics: accuracy, precision, recall, F1 printed after training
- Part 3 – Summarization:
  - Code: `src/summarization.py`
  - Output: `data/summaries.csv`
- Part 4 – Predictive Insights:
  - Code: `src/insights.py`
  - Outputs: `outputs/forecast.png`, `outputs/forecast_components.png`, `outputs/AI_insights_report.pdf`
- Part 5 – Deployment:
  - App: `app/streamlit_app.py`
  - Run: `python -m streamlit run app/streamlit_app.py`

## Troubleshooting

- Torch DLL init failed on Windows: install CPU-only torch (see Setup step 1).
- Streamlit not found: ensure venv is activated and dependencies installed.
- QA tab requires first-time model download; ensure internet access on first run.
