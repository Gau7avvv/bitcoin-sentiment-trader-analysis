# Trader Performance vs. Bitcoin Market Sentiment

Analysis of Hyperliquid trader data cross-referenced against the Bitcoin Fear & Greed Index.

## Contents
- `sentiment_analysis_report.html` — interactive web report (open in a browser, needs internet for chart/3D libraries)
- `Trader_Sentiment_Analysis_Report.docx` — written report with findings and charts
- `analysis.py` — reproducible Python analysis script
- `summary_by_sentiment.csv` — core metrics table
- `charts/` — chart images used in the report
- `historical_data.csv`, `fear_greed_index.csv` — source datasets

## Run the analysis
```
pip install pandas numpy matplotlib scipy
python analysis.py
```
