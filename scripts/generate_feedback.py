import argparse
import os
import random
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

TOPICS = [
	"delivery delay", "payment failure", "refund status", "product quality", "app crash",
	"customer support", "feature request", "pricing", "login issue", "account blocked",
	"slow performance", "missing items", "wrong item", "subscription cancel", "order tracking",
	"UI/UX issue", "notification spam", "promo code not working", "duplicate charge", "warranty claim"
]

CHANNELS = ["email", "chat", "twitter", "facebook", "instagram", "web_form"]

POSITIVE_TEMPLATES = [
	"Loved the {topic}, everything worked perfectly!",
	"Great experience with {topic}, very satisfied.",
	"Support resolved my {topic} quickly, thanks!",
	"Happy with the service and {topic} handling.",
	"App feels smooth, {topic} is much better now."
]

NEGATIVE_TEMPLATES = [
	"Very disappointed with {topic}, please fix immediately.",
	"Terrible experience, {topic} keeps happening.",
	"Unacceptable {topic}, I want a refund.",
	"The {topic} problem is still not resolved.",
	"I faced {topic} again and I'm unhappy."
]

NEUTRAL_TEMPLATES = [
	"I have a question about {topic}.",
	"Please provide an update on {topic}.",
	"Noticed {topic}, is this expected?",
	"Feedback: {topic} could be improved.",
	"Regarding {topic}, looking for clarification."
]

SENTIMENTS = ["positive", "negative", "neutral"]


def random_sentence(sentiment: str, topic: str) -> str:
	if sentiment == "positive":
		template = random.choice(POSITIVE_TEMPLATES)
	elif sentiment == "negative":
		template = random.choice(NEGATIVE_TEMPLATES)
	else:
		template = random.choice(NEUTRAL_TEMPLATES)
	noise = "" if random.random() > 0.2 else " ".join(
		"".join(random.choices(string.ascii_letters, k=random.randint(3, 8))) for _ in range(random.randint(1, 3))
	)
	return f"{template.format(topic=topic)} {noise}".strip()


def generate_rows(num_rows: int, seed: int = 42) -> pd.DataFrame:
	random.seed(seed)
	np.random.seed(seed)
	start_date = datetime.today() - timedelta(days=180)
	rows = []
	for i in range(num_rows):
		sentiment = random.choices(SENTIMENTS, weights=[0.4, 0.35, 0.25], k=1)[0]
		topic = random.choice(TOPICS)
		channel = random.choice(CHANNELS)
		text = random_sentence(sentiment, topic)
		created_at = start_date + timedelta(days=random.randint(0, 180))
		rows.append({
			"id": i + 1,
			"text": text,
			"sentiment": sentiment,
			"channel": channel,
			"created_at": created_at.strftime("%Y-%m-%d")
		})
	return pd.DataFrame(rows)


def main():
	parser = argparse.ArgumentParser(description="Simulate customer feedback data")
	parser.add_argument("--output", type=str, default="data/simulated_feedback.csv")
	parser.add_argument("--num_rows", type=int, default=1500)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	os.makedirs(os.path.dirname(args.output), exist_ok=True)
	df = generate_rows(args.num_rows, args.seed)
	df.to_csv(args.output, index=False)
	print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
	main()
