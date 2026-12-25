"""
Zero-leakage chronological feature engineering for Influencer Intel.

STRICT LEAKAGE PREVENTION GUARANTEES:
1. All posts are sorted chronologically by (creator_id, published_at, post_id).
2. Every historical creator feature is computed with .shift(1) so post t
   ONLY ever sees posts strictly prior to t.
3. Post-cutoff subscribers_cc is NEVER included as an ML feature.
4. Post-publication likes/views of post t are NEVER used to predict views of post t.
5. TF-IDF + SVD content vectorizers are fit ONLY on the training split
   (published_at < cutoff) and transformed on validation/test splits.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

GROUP_A_FEATURES: List[str] = [
    "category_code",
    "log_duration",
    "title_len",
    "desc_len",
    "tag_count",
    "title_word_count",
    "has_question",
    "has_number",
    "pub_weekday",
    "pub_month",
    "creator_post_index",
]

GROUP_B_FEATURES: List[str] = [
    "hist_mean_log_views",
    "hist_median_log_views",
    "recent_5_mean_log_views",
    "recent_10_mean_log_views",
    "recent_5_median_log_views",
    "hist_std_log_views",
    "hist_ema_log_views",
    "hist_mean_log_likes",
    "hist_engagement_rate",
    "recent_5_engagement_rate",
    "momentum_5_vs_hist",
    "trend_5_vs_10",
    "days_since_last_post",
    "posting_freq_30d",
    "cat_past_mean_log_views",
]

SVD_COMPONENTS = 16
GROUP_C_FEATURES: List[str] = [f"content_svd_{i}" for i in range(SVD_COMPONENTS)]


def build_chronological_features(
    posts_df: pd.DataFrame,
    category_map: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Compute strictly causal (zero-leakage) features for all posts."""
    df = posts_df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"])
    df = df.sort_values(["published_at", "creator_id", "post_id"]).reset_index(drop=True)

    # Targets in log1p space (handles skew cleanly)
    df["log_views"] = np.log1p(df["views"].clip(lower=0))
    df["log_likes"] = np.where(df["likes"].notna(), np.log1p(df["likes"].clip(lower=0)), np.nan)
    df["engagement_rate"] = np.where(
        df["likes"].notna(),
        df["likes"].clip(lower=0) / df["views"].clip(lower=1),
        np.nan,
    )

    # Group A: Pre-publication post metadata
    if category_map is None:
        cats = sorted(df["category"].fillna("Unknown").unique().tolist())
        category_map = {c: idx for idx, c in enumerate(cats)}
    df["category_code"] = df["category"].fillna("Unknown").map(category_map).fillna(-1).astype(int)
    df["log_duration"] = np.log1p(df["duration"].clip(lower=0))
    title_s = df["title"].fillna("").astype(str)
    desc_s = df["description"].fillna("").astype(str)
    tags_s = df["tags"].fillna("").astype(str)

    df["title_len"] = title_s.str.len().astype(float)
    df["desc_len"] = desc_s.str.len().astype(float)
    df["tag_count"] = tags_s.apply(lambda t: len([x for x in t.split(",") if x.strip()]) if t else 0).astype(float)
    df["title_word_count"] = title_s.str.split().str.len().fillna(0).astype(float)
    df["has_question"] = title_s.str.contains(r"\?", regex=True).astype(float)
    df["has_number"] = title_s.str.contains(r"\d", regex=True).astype(float)
    df["pub_weekday"] = df["published_at"].dt.weekday.astype(float)
    df["pub_month"] = df["published_at"].dt.month.astype(float)

    # Strictly causal category-level expanding mean (shifted by 1 globally in time)
    df["cat_past_mean_log_views"] = (
        df.groupby("category")["log_views"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    global_past_mean = df["log_views"].shift(1).expanding(min_periods=1).mean()
    df["cat_past_mean_log_views"] = df["cat_past_mean_log_views"].fillna(global_past_mean).fillna(8.5)

    # Sort by creator + time for per-creator shifted historical features
    df = df.sort_values(["creator_id", "published_at", "post_id"]).reset_index(drop=True)
    g = df.groupby("creator_id", group_keys=False)

    df["creator_post_index"] = g.cumcount().astype(float)
    df["hist_mean_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    df["hist_median_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    df["recent_5_mean_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["recent_10_mean_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df["recent_5_median_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).median())
    df["hist_std_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=2).std()).fillna(0.5)
    df["hist_ema_log_views"] = g["log_views"].transform(lambda s: s.shift(1).ewm(span=6, min_periods=1).mean())

    # Recent raw-space average for baseline comparison (strictly shifted!)
    df["recent_5_mean_raw_views"] = g["views"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["recent_10_median_raw_views"] = g["views"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).median())

    # Historical likes & engagement (strictly shifted!)
    df["hist_mean_log_likes"] = g["log_likes"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    df["hist_engagement_rate"] = g["engagement_rate"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    df["recent_5_engagement_rate"] = g["engagement_rate"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

    # Momentum & temporal spacing
    df["momentum_5_vs_hist"] = df["recent_5_mean_log_views"] - df["hist_mean_log_views"]
    df["trend_5_vs_10"] = df["recent_5_mean_log_views"] - df["recent_10_mean_log_views"]
    df["days_since_last_post"] = (
        g["published_at"].diff().dt.total_seconds().div(86400.0).clip(lower=0.0, upper=365.0).fillna(7.0)
    )

    # Approximate 30-day posting frequency from rolling mean gap over last 5 posts
    avg_gap_5 = g["days_since_last_post"].transform(lambda s: s.rolling(5, min_periods=1).mean()).clip(lower=0.5)
    df["posting_freq_30d"] = (30.0 / avg_gap_5).clip(upper=60.0)

    # Fill cold-start NaNs using strictly causal category mean
    for col in [
        "hist_mean_log_views",
        "hist_median_log_views",
        "recent_5_mean_log_views",
        "recent_10_mean_log_views",
        "recent_5_median_log_views",
        "hist_ema_log_views",
    ]:
        df[col] = df[col].fillna(df["cat_past_mean_log_views"])

    df["hist_mean_log_likes"] = df["hist_mean_log_likes"].fillna((df["hist_mean_log_views"] - 3.5).clip(lower=0.0))
    df["hist_engagement_rate"] = df["hist_engagement_rate"].fillna(0.03)
    df["recent_5_engagement_rate"] = df["recent_5_engagement_rate"].fillna(df["hist_engagement_rate"])
    df["momentum_5_vs_hist"] = df["momentum_5_vs_hist"].fillna(0.0)
    df["trend_5_vs_10"] = df["trend_5_vs_10"].fillna(0.0)

    # Combined text field for content vectorization
    df["text_blob"] = (title_s + " " + tags_s + " " + desc_s.str.slice(0, 200)).str.strip()

    return df, category_map


def fit_content_pipeline(train_texts: pd.Series) -> Tuple[TfidfVectorizer, TruncatedSVD]:
    """Fit TF-IDF + SVD strictly on training texts."""
    tfidf = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=3,
        stop_words="english",
        sublinear_tf=True,
    )
    X_tfidf = tfidf.fit_transform(train_texts.fillna(""))
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=42)
    svd.fit(X_tfidf)
    return tfidf, svd


def transform_content_features(
    df: pd.DataFrame,
    tfidf: TfidfVectorizer,
    svd: TruncatedSVD,
) -> pd.DataFrame:
    X_tfidf = tfidf.transform(df["text_blob"].fillna(""))
    comps = svd.transform(X_tfidf)
    for i in range(SVD_COMPONENTS):
        df[f"content_svd_{i}"] = comps[:, i]
    return df
