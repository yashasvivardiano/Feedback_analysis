import argparse
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments)
import torch

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class FeedbackDataset(torch.utils.data.Dataset):
	def __init__(self, texts, labels, tokenizer, max_length=160):
		self.texts = texts
		self.labels = labels
		self.tokenizer = tokenizer
		self.max_length = max_length

	def __len__(self):
		return len(self.texts)

	def __getitem__(self, idx):
		enc = self.tokenizer(
			self.texts[idx],
			padding="max_length",
			truncation=True,
			max_length=self.max_length,
			return_tensors="pt",
		)
		item = {k: v.squeeze(0) for k, v in enc.items()}
		if self.labels is not None:
			item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
		return item


def main():
	parser = argparse.ArgumentParser(description="Train DistilBERT sentiment classifier")
	parser.add_argument("--input", required=True, help="CSV with columns: processed_text or cleaned_text, sentiment")
	parser.add_argument("--text_col", default="processed_text")
	parser.add_argument("--label_col", default="sentiment")
	parser.add_argument("--model_name", default="distilbert-base-uncased")
	parser.add_argument("--model_dir", default="models/distilbert")
	parser.add_argument("--epochs", type=int, default=2)
	parser.add_argument("--batch_size", type=int, default=16)
	args = parser.parse_args()

	os.makedirs(args.model_dir, exist_ok=True)
	df = pd.read_csv(args.input)
	text_col = args.text_col if args.text_col in df.columns else "cleaned_text"
	labels = df[args.label_col].map(LABEL2ID).astype(int).tolist()
	texts = df[text_col].astype(str).tolist()

	tok = AutoTokenizer.from_pretrained(args.model_name)
	model = AutoModelForSequenceClassification.from_pretrained(
		args.model_name, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
	)

	X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
	train_ds = FeedbackDataset(X_train, y_train, tok)
	val_ds = FeedbackDataset(X_val, y_val, tok)

	training_args = TrainingArguments(
		output_dir=os.path.join(args.model_dir, "runs"),
		evaluation_strategy="epoch",
		save_strategy="epoch",
		per_device_train_batch_size=args.batch_size,
		per_device_eval_batch_size=args.batch_size,
		num_train_epochs=args.epochs,
		load_best_model_at_end=True,
		metric_for_best_model="eval_loss",
	)

	def compute_metrics(eval_pred):
		from sklearn.metrics import precision_recall_fscore_support, accuracy_score
		logits, labels = eval_pred
		preds = logits.argmax(axis=-1)
		precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
		acc = accuracy_score(labels, preds)
		return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

	trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds, tokenizer=tok, compute_metrics=compute_metrics)
	trainer.train()

	# Final eval report
	preds = trainer.predict(val_ds)
	y_pred = preds.predictions.argmax(axis=-1)
	print(classification_report(y_val, y_pred, target_names=["negative","neutral","positive"]))

	# Save model and tokenizer
	trainer.save_model(args.model_dir)
	tok.save_pretrained(args.model_dir)

	# Also write a small pkl pointer to the model directory for deliverable compatibility
	pkl_path = os.path.join(args.model_dir, "sentiment_model.pkl")
	joblib.dump({"model_dir": args.model_dir, "label2id": LABEL2ID, "id2label": ID2LABEL}, pkl_path)
	print(f"Saved model to {args.model_dir} and {pkl_path}")


if __name__ == "__main__":
	main()
