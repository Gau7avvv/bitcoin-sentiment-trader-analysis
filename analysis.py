"""
Trader Performance vs Bitcoin Market Sentiment (Fear & Greed) Analysis
------------------------------------------------------------------------
Datasets:
  1. fear_greed_index.csv   -> daily Bitcoin market sentiment classification
  2. historical_data.csv    -> Hyperliquid historical trader-level execution data

Goal: merge trader activity with the sentiment regime active on that day,
then quantify how performance (PnL, win rate, risk-taking, positioning)
shifts across Extreme Fear -> Fear -> Neutral -> Greed -> Extreme Greed.

Run: python analysis.py
Outputs written to ./outputs/ (charts as PNG, summary table as CSV)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import os

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
COLORS = ["#8B0000", "#E74C3C", "#95A5A6", "#2ECC71", "#145A32"]
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def load_and_merge(trader_path="historical_data.csv", sentiment_path="fear_greed_index.csv"):
    trades = pd.read_csv(trader_path)
    trades["dt"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M", dayfirst=True)
    trades["date"] = trades["dt"].dt.date

    sentiment = pd.read_csv(sentiment_path)
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.date

    merged = trades.merge(sentiment[["date", "classification", "value"]], on="date", how="left")
    merged = merged.dropna(subset=["classification"])  # a handful of dates fall outside sentiment coverage
    merged["date"] = pd.to_datetime(merged["date"])
    return merged


def performance_summary(merged):
    """Core performance table: only rows that realize PnL (closing trades)."""
    closes = merged[merged["Closed PnL"] != 0].copy()
    closes["win"] = closes["Closed PnL"] > 0

    summary = closes.groupby("classification").agg(
        trades=("Closed PnL", "count"),
        total_pnl=("Closed PnL", "sum"),
        avg_pnl_per_trade=("Closed PnL", "mean"),
        median_pnl=("Closed PnL", "median"),
        win_rate=("win", "mean"),
        avg_trade_size_usd=("Size USD", "mean"),
        total_volume_usd=("Size USD", "sum"),
    ).reindex(SENTIMENT_ORDER)

    # Trading efficiency: PnL generated per $ of volume traded (return on notional)
    summary["pnl_pct_of_volume"] = (
        closes.groupby("classification").apply(lambda g: g["Closed PnL"].sum() / g["Size USD"].sum() * 100)
    ).reindex(SENTIMENT_ORDER)

    return summary.round(3), closes


def significance_test(closes):
    """Kruskal-Wallis test: do daily aggregate PnL distributions differ across sentiment regimes?"""
    daily = closes.groupby(["date", "classification"])["Closed PnL"].sum().reset_index()
    groups = [daily[daily["classification"] == c]["Closed PnL"].values for c in SENTIMENT_ORDER]
    return stats.kruskal(*groups)


def positioning_mix(merged):
    """Long vs short open-position skew by sentiment regime."""
    opens = merged[merged["Direction"].isin(["Open Long", "Open Short"])]
    mix = opens.groupby(["classification", "Direction"]).size().unstack().reindex(SENTIMENT_ORDER)
    return (mix.div(mix.sum(axis=1), axis=0) * 100).round(1)


def make_charts(summary, closes, merged):
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Win rate + avg PnL/trade
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()
    ax1.bar(SENTIMENT_ORDER, summary["win_rate"] * 100, color=COLORS, alpha=0.85)
    ax2.plot(SENTIMENT_ORDER, summary["avg_pnl_per_trade"], color="black", marker="o", linewidth=2)
    ax1.set_ylabel("Win Rate (%)")
    ax2.set_ylabel("Avg Closed PnL per Trade (USD)")
    ax1.set_title("Win Rate and Average PnL per Trade by Market Sentiment")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/win_rate_avg_pnl.png", dpi=150)
    plt.close()

    # 2. Daily PnL distribution
    daily = closes.groupby(["date", "classification"])["Closed PnL"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    data_box = [daily[daily["classification"] == c]["Closed PnL"].values for c in SENTIMENT_ORDER]
    bp = ax.boxplot(data_box, tick_labels=SENTIMENT_ORDER, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], COLORS):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.set_ylabel("Total Daily Closed PnL (USD)")
    ax.set_title("Distribution of Daily Aggregate PnL by Market Sentiment")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/daily_pnl_boxplot.png", dpi=150)
    plt.close()

    # 3. Efficiency
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(SENTIMENT_ORDER, summary["pnl_pct_of_volume"], color=COLORS, alpha=0.85)
    for i, v in enumerate(summary["pnl_pct_of_volume"]):
        ax.text(i, v + 0.05, f"{v:.2f}%", ha="center")
    ax.set_ylabel("PnL as % of Volume Traded")
    ax.set_title("Trading Efficiency (Return on Notional) by Market Sentiment")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/efficiency_by_sentiment.png", dpi=150)
    plt.close()

    # 4. Long/short positioning mix
    mix = positioning_mix(merged)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(SENTIMENT_ORDER, mix["Open Long"], label="Open Long", color="#2ECC71")
    ax.bar(SENTIMENT_ORDER, mix["Open Short"], bottom=mix["Open Long"], label="Open Short", color="#E74C3C")
    ax.set_ylabel("% of Position-Opening Trades")
    ax.set_title("Long vs Short Positioning by Market Sentiment")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/long_short_mix.png", dpi=150)
    plt.close()

    # 5. Time series
    closes_local = closes.copy()
    daily_all = closes_local.groupby("date")["Closed PnL"].sum().reset_index()
    fg_daily = merged[["date", "value"]].drop_duplicates("date")
    ts = daily_all.merge(fg_daily, on="date").sort_values("date")
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(ts["date"], ts["Closed PnL"], color="#3498DB", alpha=0.5, width=1)
    ax1.set_ylabel("Daily Total Closed PnL (USD)", color="#3498DB")
    ax2 = ax1.twinx()
    ax2.plot(ts["date"], ts["value"], color="#8B0000", linewidth=1.2)
    ax2.set_ylabel("Fear/Greed Score (0-100)", color="#8B0000")
    ax1.set_title("Daily Trading PnL vs Fear/Greed Sentiment Score Over Time")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/timeseries_pnl_vs_sentiment.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    merged = load_and_merge()
    summary, closes = performance_summary(merged)
    print("=== Performance Summary by Sentiment ===")
    print(summary)

    kw = significance_test(closes)
    print(f"\nKruskal-Wallis test on daily PnL across sentiment regimes: {kw}")

    print("\n=== Long/Short Positioning Mix (%) ===")
    print(positioning_mix(merged))

    summary.to_csv(f"{OUT_DIR}/summary_by_sentiment.csv")
    make_charts(summary, closes, merged)
    print(f"\nCharts and summary table written to ./{OUT_DIR}/")
