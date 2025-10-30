import os
import pandas as pd
import streamlit as st
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Feedback Analysis", layout="wide")

st.title("Intelligent Customer Feedback Analysis System")

uploaded = st.file_uploader("Upload feedback CSV (columns: text or cleaned_text)", type=["csv"]) 

@st.cache_resource
def load_sentiment_pipeline(model_dir: str = "models/distilbert"):
	try:
		from transformers import pipeline  # lazy import to avoid torch at module load
		if os.path.exists(model_dir):
			return pipeline("text-classification", model=model_dir, tokenizer=model_dir, top_k=None)
		return pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
	except Exception:
		return None

@st.cache_resource
def load_summarizer():
	try:
		from transformers import pipeline  # lazy import
		return pipeline("summarization", model="t5-small")
	except Exception:
		return None

@st.cache_resource
def load_qa_pipeline():
	try:
		from transformers import pipeline  # lazy import
		return pipeline("question-answering", model="deepset/roberta-base-squad2")
	except Exception:
		return None


def blob_sentiment_label(text: str) -> str:
	pol = TextBlob(text).sentiment.polarity
	if pol > 0.1:
		return "positive"
	elif pol < -0.1:
		return "negative"
	return "neutral"


def extractive_summary(text: str, max_sentences: int = 3) -> str:
	# Simple TF-IDF based extractive summary: top-N sentences by similarity to document centroid
	import re
	sentences = re.split(r"(?<=[\.!?])\s+", text.strip())
	if len(sentences) <= max_sentences:
		return text
	vectorizer = TfidfVectorizer(stop_words='english')
	X = vectorizer.fit_transform(sentences)
	centroid = X.mean(axis=0)
	from numpy import argsort
	scores = (X @ centroid.T).A.ravel()
	idx = argsort(scores)[::-1][:max_sentences]
	idx_sorted = sorted(idx)  # preserve original order
	return " ".join([sentences[i] for i in idx_sorted])


def answer_data_query(question: str, df: pd.DataFrame) -> str | None:
	q = question.lower().strip()
	# Total feedback count
	if ("how many" in q or "count" in q or "total" in q) and ("feedback" in q or "rows" in q or "entries" in q):
		return str(len(df))
	# Count by sentiment if available
	if any(w in q for w in ["positive", "negative", "neutral", "by sentiment", "per sentiment"]):
		col = "predicted_sentiment" if "predicted_sentiment" in df.columns else ("sentiment" if "sentiment" in df.columns else None)
		if col is not None:
			vc = df[col].astype(str).str.lower().value_counts()
			parts = [f"{k}: {int(v)}" for k, v in vc.items()]
			return ", ".join(parts)
	# Count by channel if available
	if "channel" in q and "channel" in df.columns:
		vc = df["channel"].astype(str).value_counts()
		parts = [f"{k}: {int(v)}" for k, v in vc.items()]
		return ", ".join(parts)
	return None

if uploaded:
	df = pd.read_csv(uploaded)
	text_col = "cleaned_text" if "cleaned_text" in df.columns else ("text" if "text" in df.columns else None)
	if text_col is None:
		st.error("CSV must have 'text' or 'cleaned_text' column")
		st.stop()

	st.success(f"Loaded {len(df)} rows")

	tabs = st.tabs(["Sentiment", "Summarization", "Insights", "Chatbot (optional)"])

	with tabs[0]:
		st.subheader("Sentiment Analysis")
		clf = load_sentiment_pipeline()
		sample_texts = df[text_col].astype(str).tolist()
		labels = []
		if clf is not None:
			preds = clf(sample_texts)
			for i, p in enumerate(preds):
				if isinstance(p, list):
					p = max(p, key=lambda x: x['score'])
				lbl = p['label'].lower()
				labels.append(lbl)
				df.loc[df.index[i], 'predicted_sentiment'] = lbl
		else:
			st.warning("Transformer model unavailable; using TextBlob fallback.")
			for i, txt in enumerate(sample_texts):
				lbl = blob_sentiment_label(txt)
				labels.append(lbl)
				df.loc[df.index[i], 'predicted_sentiment'] = lbl
		st.dataframe(df[[text_col, 'predicted_sentiment']].head(20))
		st.bar_chart(df['predicted_sentiment'].value_counts())
		st.download_button("Download analyzed CSV", df.to_csv(index=False), file_name="analyzed_feedback.csv")

	with tabs[1]:
		st.subheader("Summarization (example row)")
		summarizer = load_summarizer()
		example = df[text_col].astype(str).iloc[0]
		if len(example) < 40:
			st.info("Example text too short to summarize; showing original.")
			st.write(example)
		else:
			if summarizer is not None:
				short = summarizer(example, max_length=60, min_length=15, do_sample=False)[0]['summary_text']
				detail = summarizer(example, max_length=150, min_length=40, do_sample=False)[0]['summary_text']
			else:
				st.warning("Summarizer unavailable; using extractive fallback.")
				short = extractive_summary(example, max_sentences=2)
				detail = extractive_summary(example, max_sentences=5)
			st.write("Short:")
			st.write(short)
			st.write("Detailed:")
			st.write(detail)

	with tabs[2]:
		st.subheader("Top Terms (quick view)")
		proc_col = 'processed_text' if 'processed_text' in df.columns else text_col
		vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
		X = vectorizer.fit_transform(df[proc_col].astype(str))
		sums = X.sum(axis=0).A1
		terms = vectorizer.get_feature_names_out()
		top = sorted(zip(terms, sums), key=lambda x: x[1], reverse=True)[:15]
		for t, v in top:
			st.write(f"- {t}")
		st.caption("For full PDF with forecasting, run insights script from README.")

	with tabs[3]:
		st.subheader("Ask questions about your feedback")
		qa = load_qa_pipeline()
		if qa is None:
			st.info("QA model could not be loaded. Check internet/transformers cache.")
		else:
			question = st.text_input("Your question")
			if question:
				# First try rule-based answers for dataset-level questions
				direct = answer_data_query(question, df)
				if direct is not None:
					st.write(f"Answer: {direct}")
					st.caption("Confidence: 1.000 (deterministic)")
				else:
					vectorizer = TfidfVectorizer(max_features=4000, stop_words='english')
					corpus = df[text_col].astype(str).tolist()
					X = vectorizer.fit_transform(corpus)
					q_vec = vectorizer.transform([question])
					sims = cosine_similarity(q_vec, X).ravel()
					idxs = sims.argsort()[::-1][:5]
					context = "\n".join(df.iloc[idxs][text_col].tolist())
					try:
						ans = qa(question=question, context=context)
						st.write(f"Answer: {ans.get('answer', '')}")
						st.caption(f"Confidence: {ans.get('score', 0):.3f}")
					except Exception as e:
						st.error(f"QA error: {e}")
else:
	st.info("Upload a CSV to begin.")
