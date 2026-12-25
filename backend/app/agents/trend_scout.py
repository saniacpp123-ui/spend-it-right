"""
Trend Scout Agent — Data-Derived Topic Extraction & Time-Series Forecasting.

Extracts topics from real historical video titles, tags, and categories,
aggregates weekly topic activity & engagement, and forecasts near-term momentum
using Moving Average, Exponential Smoothing (Holt/SES), and ARIMA (when >= 12
weekly observations exist) with chronological backtesting.

NEVER uses a static list of manually invented trending topics.
"""

from __future__ import annotations

import re
import warnings
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

PLANNING_CUTOFF_DATE = pd.Timestamp("2019-04-01")

# Clean stop-phrases / YouTube boilerplate that aren't real content topics
NOISE_TERMS = {
    "official", "video", "youtube", "subscribe", "channel", "new", "2017", "2018", "2019",
    "hd", "full", "episode", "part", "ft", "feat", "vs", "best", "top", "watch", "live",
    "like", "comment", "share", "instagram", "twitter", "facebook", "http", "https", "www",
    "com", "amp", "quot", "day", "time", "make", "get", "one", "two", "first", "last",
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if len(t) >= 3 and t not in NOISE_TERMS and not t.isdigit()]
    return " ".join(tokens)


def _forecast_series(weekly_vals: np.ndarray) -> Dict[str, Any]:
    """
    Chronologically backtest Moving Average, Exponential Smoothing, and ARIMA
    on the weekly series and produce a 4-week ahead forecast using the best model.
    """
    n = len(weekly_vals)
    if n < 6:
        return {
            "forecast_4wk_avg": round(float(np.mean(weekly_vals)) if n else 0.0, 2),
            "best_model": "insufficient_history",
            "backtest_mae": None,
            "confidence": "low",
        }

    # Chronological holdout: last 4 weeks
    train = weekly_vals[:-4]
    val = weekly_vals[-4:]

    candidates: Dict[str, float] = {}
    # 1. 4-week Moving Average
    ma_pred = np.full(4, float(np.mean(train[-4:])))
    candidates["moving_average"] = float(np.mean(np.abs(val - ma_pred)))

    # 2. Simple Exponential Smoothing
    try:
        ses_fit = SimpleExpSmoothing(train).fit(optimized=True)
        ses_pred = ses_fit.forecast(4)
        candidates["exponential_smoothing"] = float(np.mean(np.abs(val - ses_pred)))
    except Exception:
        pass

    # 3. ARIMA(1,0,1) only when >= 12 weekly observations exist
    if len(train) >= 12 and np.std(train) > 1e-6:
        try:
            arima_fit = ARIMA(train, order=(1, 0, 1)).fit()
            arima_pred = arima_fit.forecast(4)
            candidates["arima_1_0_1"] = float(np.mean(np.abs(val - arima_pred)))
        except Exception:
            pass

    best_model = min(candidates.keys(), key=lambda k: candidates[k])
    best_mae = candidates[best_model]

    # Refit best model on full series to forecast next 4 weeks
    if best_model == "arima_1_0_1" and np.std(weekly_vals) > 1e-6:
        try:
            fc = float(np.mean(ARIMA(weekly_vals, order=(1, 0, 1)).fit().forecast(4)))
        except Exception:
            fc = float(np.mean(weekly_vals[-4:]))
    elif best_model == "exponential_smoothing":
        try:
            fc = float(np.mean(SimpleExpSmoothing(weekly_vals).fit(optimized=True).forecast(4)))
        except Exception:
            fc = float(np.mean(weekly_vals[-4:]))
    else:
        fc = float(np.mean(weekly_vals[-4:]))

    fc = max(0.0, fc)
    mean_val = max(float(np.mean(weekly_vals)), 1.0)
    rel_err = best_mae / mean_val

    if n >= 16 and rel_err < 0.35:
        confidence = "high"
    elif n >= 10 and rel_err < 0.65:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "forecast_4wk_avg": round(fc, 2),
        "best_model": best_model,
        "backtest_mae": round(best_mae, 2),
        "confidence": confidence,
    }


def run_trend_scout(
    posts_df: pd.DataFrame,
    campaign_keywords: Optional[List[str]] = None,
    cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
    top_k: int = 12,
) -> List[Dict[str, Any]]:
    """
    Extract data-driven topics from historical posts (< cutoff_date),
    aggregate weekly activity & engagement, and forecast near-term growth.
    """
    df = posts_df[pd.to_datetime(posts_df["published_at"]) < cutoff_date].copy()
    df["published_at"] = pd.to_datetime(df["published_at"])
    # Focus on trailing 52 weeks before cutoff for trend relevance
    window_start = cutoff_date - pd.Timedelta(days=365)
    df = df[df["published_at"] >= window_start].copy()
    if df.empty:
        return []

    df["norm_text"] = (df["title"].fillna("") + " " + df["tags"].fillna("")).apply(normalize_text)
    df["week"] = df["published_at"].dt.to_period("W").apply(lambda p: p.start_time)
    all_weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="W-MON")

    # 1. Extract data-driven candidate topics via TF-IDF n-grams
    vec = TfidfVectorizer(max_features=45, ngram_range=(1, 2), min_df=15)
    X = vec.fit_transform(df["norm_text"])
    vocab = list(vec.get_feature_names_out())

    # Include campaign-specific keywords if they appear in real historical posts
    candidate_topics = list(vocab)
    if campaign_keywords:
        for kw in campaign_keywords:
            kw_clean = normalize_text(kw)
            if kw_clean and kw_clean not in candidate_topics:
                candidate_topics.append(kw_clean)

    # Also evaluate top content categories as macro topics
    top_cats = df["category"].value_counts().head(8).index.tolist()

    results: List[Dict[str, Any]] = []
    seen = set()

    def evaluate_topic(topic_label: str, mask: pd.Series, is_category: bool = False) -> None:
        sub = df[mask]
        total_posts = int(len(sub))
        if total_posts < 5:
            if campaign_keywords and any(normalize_text(k) == topic_label for k in campaign_keywords):
                results.append(
                    {
                        "topic": topic_label,
                        "historical_activity": total_posts,
                        "avg_weekly_views": round(float(sub["views"].mean()), 1) if total_posts else 0.0,
                        "growth_rate": 0.0,
                        "forecast": 0.0,
                        "forecast_model": "unavailable",
                        "backtest_mae": None,
                        "confidence": "low",
                        "is_campaign_matched": True,
                        "explanation": f"Only {total_posts} historical posts matched '{topic_label}' in the trailing 52 weeks; forecast unavailable (low confidence).",
                    }
                )
            return

        weekly_counts = sub.groupby("week").size().reindex(all_weeks, fill_value=0).values.astype(float)
        weekly_views = sub.groupby("week")["views"].mean().reindex(all_weeks, fill_value=0.0).values.astype(float)

        fc_info = _forecast_series(weekly_counts)
        recent_8 = float(np.mean(weekly_counts[-8:])) if len(weekly_counts) >= 8 else float(np.mean(weekly_counts))
        prior_8 = float(np.mean(weekly_counts[-16:-8])) if len(weekly_counts) >= 16 else float(np.mean(weekly_counts[: max(1, len(weekly_counts) // 2)]))
        growth_rate = ((recent_8 - prior_8) / max(prior_8, 0.5)) * 100.0
        growth_rate = float(np.clip(growth_rate, -95.0, 300.0))

        is_matched = False
        if campaign_keywords:
            for kw in campaign_keywords:
                k = normalize_text(kw)
                if k and (k in topic_label.lower() or topic_label.lower() in k):
                    is_matched = True
                    break

        direction = "growing" if growth_rate > 8 else ("declining" if growth_rate < -8 else "stable")
        explanation = (
            f"'{topic_label}' appeared in {total_posts} posts over 52 weeks "
            f"({direction} at {growth_rate:+.1f}% over the last 8 weeks vs prior 8 weeks). "
            f"Best backtested model: {fc_info['best_model']} (forecast {fc_info['forecast_4wk_avg']:.1f} posts/wk, "
            f"confidence: {fc_info['confidence']})."
        )

        results.append(
            {
                "topic": topic_label,
                "historical_activity": total_posts,
                "avg_weekly_views": round(float(np.mean(weekly_views[weekly_views > 0])) if np.any(weekly_views > 0) else 0.0, 1),
                "growth_rate": round(growth_rate, 1),
                "forecast": fc_info["forecast_4wk_avg"],
                "forecast_model": fc_info["best_model"],
                "backtest_mae": fc_info["backtest_mae"],
                "confidence": fc_info["confidence"],
                "is_campaign_matched": is_matched,
                "explanation": explanation,
            }
        )

    for cat in top_cats:
        label = cat
        if label.lower() not in seen:
            seen.add(label.lower())
            evaluate_topic(label, df["category"] == cat, is_category=True)

    for term in candidate_topics:
        if term.lower() in seen:
            continue
        seen.add(term.lower())
        mask = df["norm_text"].str.contains(rf"\b{re.escape(term)}\b", regex=True, na=False)
        evaluate_topic(term, mask)

    # Sort: campaign-matched first, then highest growth_rate with decent activity
    results.sort(
        key=lambda r: (
            1 if r["is_campaign_matched"] else 0,
            1 if r["confidence"] != "low" else 0,
            r["growth_rate"],
        ),
        reverse=True,
    )
    return results[:top_k]
