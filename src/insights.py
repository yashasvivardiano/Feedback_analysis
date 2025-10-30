import argparse
import os
from datetime import timedelta

import matplotlib.pyplot as plt
import pandas as pd
from prophet import Prophet
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


SENTIMENT_TO_SCORE = {"negative": -1, "neutral": 0, "positive": 1}


def recurring_terms(df: pd.DataFrame, text_col: str, top_k: int = 15):
	from collections import Counter
	terms = []
	for t in df[text_col].astype(str):
		terms.extend(t.split())
	counts = Counter(terms)
	return counts.most_common(top_k)


def forecast_satisfaction(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["score"] = df["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0).astype(int)
	daily = df.groupby("created_at", as_index=False)["score"].mean()
	daily = daily.rename(columns={"created_at": "ds", "score": "y"})
	m = Prophet()
	m.fit(daily)
	future = m.make_future_dataframe(periods=30)
	forecast = m.predict(future)
	# Plot and save
	os.makedirs("outputs", exist_ok=True)
	fig = m.plot(forecast)
	fig.savefig("outputs/forecast.png", bbox_inches="tight")
	plt.close(fig)
	fig2 = m.plot_components(forecast)
	fig2.savefig("outputs/forecast_components.png", bbox_inches="tight")
	plt.close(fig2)
	return forecast


def generate_pdf_report(path: str, top_terms: list):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	c = canvas.Canvas(path, pagesize=A4)
	width, height = A4
	c.setFont("Helvetica-Bold", 16)
	c.drawString(50, height - 50, "AI Insights Report")
	c.setFont("Helvetica", 10)

	c.drawString(50, height - 80, "Top Recurring Terms:")
	y = height - 100
	for term, cnt in top_terms:
		c.drawString(60, y, f"- {term}: {cnt}")
		y -= 14

	# Add images if they exist
	if os.path.exists("outputs/forecast.png"):
		c.drawImage("outputs/forecast.png", 50, 140, width=500, height=280, preserveAspectRatio=True, anchor='nw')

	c.setFont("Helvetica-Oblique", 9)
	c.drawString(50, 100, "Forecast shows expected average sentiment score trend for the next 30 days.")
	c.showPage()
	c.save()


def main():
	parser = argparse.ArgumentParser(description="Generate insights and forecast report")
	parser.add_argument("--input", required=True)
	parser.add_argument("--report", default="outputs/AI_insights_report.pdf")
	parser.add_argument("--text_col", default="processed_text")
	args = parser.parse_args()

	df = pd.read_csv(args.input)
	if "created_at" not in df.columns:
		raise ValueError("Input must contain 'created_at' date column")

	text_col = args.text_col if args.text_col in df.columns else "cleaned_text"
	top_terms = recurring_terms(df, text_col)
	_ = forecast_satisfaction(df)
	generate_pdf_report(args.report, top_terms)
	print(f"Report written to {args.report}")


if __name__ == "__main__":
	main()
