import argparse
import os

import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def summarize_batch(texts, tokenizer, model, max_length: int, min_length: int = 10) -> list:
	inputs = tokenizer([f"summarize: {t}" for t in texts], return_tensors="pt", truncation=True, padding=True)
	outputs = model.generate(
		**inputs,
		max_length=max_length,
		min_length=min_length,
		length_penalty=1.0,
		no_repeat_ngram_size=3,
		early_stopping=True,
	)
	return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def main():
	parser = argparse.ArgumentParser(description="Summarize long feedback using T5")
	parser.add_argument("--input", required=True)
	parser.add_argument("--text_col", default="cleaned_text")
	parser.add_argument("--output", default="data/summaries.csv")
	parser.add_argument("--model_name", default="t5-small")
	parser.add_argument("--long_threshold", type=int, default=180)
	args = parser.parse_args()

	os.makedirs(os.path.dirname(args.output), exist_ok=True)
	df = pd.read_csv(args.input)
	text_col = args.text_col if args.text_col in df.columns else "cleaned_text"

	tokenizer = AutoTokenizer.from_pretrained(args.model_name)
	model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

	short_summaries = []
	detail_summaries = []
	for txt in df[text_col].astype(str).tolist():
		if len(txt) < args.long_threshold:
			short_summaries.append("")
			detail_summaries.append("")
			continue
		short = summarize_batch([txt], tokenizer, model, max_length=60, min_length=15)[0]
		detail = summarize_batch([txt], tokenizer, model, max_length=150, min_length=40)[0]
		short_summaries.append(short)
		detail_summaries.append(detail)

	df_out = df.copy()
	df_out["summary_short"] = short_summaries
	df_out["summary_detailed"] = detail_summaries
	df_out.to_csv(args.output, index=False)
	print(f"Saved summaries to {args.output}")


if __name__ == "__main__":
	main()
