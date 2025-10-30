import argparse
import os
import re
from typing import List

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure NLTK resources are available (safe if already downloaded)
try:
	_ = stopwords.words("english")
	_ = nltk.data.find('tokenizers/punkt')
	_ = nltk.data.find('corpora/wordnet')
except LookupError:
	nltk.download("punkt", quiet=True)
	nltk.download("stopwords", quiet=True)
	nltk.download("wordnet", quiet=True)
	nltk.download("omw-1.4", quiet=True)


def normalize_whitespace(text: str) -> str:
	return re.sub(r"\s+", " ", text).strip()


def basic_clean(text: str) -> str:
	# Lowercase, remove URLs, mentions, hashtags, and non-alphanumeric except basic punctuation
	text = text.lower()
	text = re.sub(r"https?://\S+|www\.\S+", " ", text)
	text = re.sub(r"[@#]\w+", " ", text)
	text = re.sub(r"[^a-z0-9\s\.,!'?]", " ", text)
	return normalize_whitespace(text)


def tokenize_lemmatize(text: str, lemmatizer: WordNetLemmatizer, stop_words: set) -> List[str]:
	tokens = word_tokenize(text)
	lemmas = []
	for tok in tokens:
		if tok.isalpha() and tok not in stop_words:
			lemmas.append(lemmatizer.lemmatize(tok))
	return lemmas


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
	# Drop duplicates and rows with missing text
	df = df.drop_duplicates(subset=["text"]).dropna(subset=["text"]).copy()

	lemmatizer = WordNetLemmatizer()
	stop_words = set(stopwords.words("english"))

	cleaned_texts = []
	tokens_joined = []
	for txt in df["text"].astype(str).tolist():
		clean_txt = basic_clean(txt)
		toks = tokenize_lemmatize(clean_txt, lemmatizer, stop_words)
		cleaned_texts.append(clean_txt)
		tokens_joined.append(" ".join(toks))

	df["cleaned_text"] = cleaned_texts
	df["processed_text"] = tokens_joined
	return df


def main():
	parser = argparse.ArgumentParser(description="Clean and preprocess feedback dataset")
	parser.add_argument("--input", type=str, required=True)
	parser.add_argument("--output", type=str, default="data/cleaned_feedback.csv")
	args = parser.parse_args()

	os.makedirs(os.path.dirname(args.output), exist_ok=True)
	df = pd.read_csv(args.input)
	df_processed = preprocess_dataframe(df)
	df_processed.to_csv(args.output, index=False)
	print(f"Saved cleaned data with {len(df_processed)} rows to {args.output}")


if __name__ == "__main__":
	main()
