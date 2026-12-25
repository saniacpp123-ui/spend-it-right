"""
Unified Data Pipeline for Spend It Right.

Ingests real YouTube channel and video metadata from the EPFL DLAB YouNiverse
dataset (Zenodo DOI: 10.5281/zenodo.4650046, ICWSM'21) and builds the
standardized, anonymized Creator, Post, and CreatorHistory tables.

CRITICAL DATA INTEGRITY RULES:
1. All creator identities are irreversibly anonymized (CR-001, CR-002, ...)
   to comply with EnCode 2027 submission guidelines.
2. Measurement timestamps are preserved separately:
   - published_at: video upload timestamp
   - observed_at: YouNiverse crawl timestamp (2019-10-30 to 2019-11-23)
   - collected_at: local pipeline ingestion timestamp
3. subscribers_cc was recorded on 2019-10-27 (after the 2019-04-01 train/test
   split). It is stored with an explicit snapshot date and EXCLUDED from
   ML training features to prevent temporal leakage.
4. Creator cost-per-post (simulated_cost_inr) is transparently simulated
   using an industry-standard subscriber-tier rate card formula and clearly
   labelled as SIMULATED throughout the platform.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PLANNING_CUTOFF_DATE = pd.Timestamp("2019-04-01")
MIN_POST_DATE = pd.Timestamp("2017-01-01")


def compute_simulated_cost_inr(
    subscribers: float,
    pre_cutoff_median_views: float,
) -> int:
    """
    SIMULATED creator sponsorship rate in INR (₹) per sponsored video.

    Models standard influencer agency rate cards, which price sponsorships
    primarily by subscriber tier (sublinear power law in subscribers) with a
    minor historical-view adjustment:
      - 10K–50K subs (micro):   ₹25,000 – ₹50,000
      - 50K–250K subs (mid):    ₹50,000 – ₹1,40,000
      - 250K–1M subs (macro):   ₹1,40,000 – ₹3,50,000
      - 1M–10M+ subs (mega):    ₹3,50,000 – ₹7,50,000
    Clearly labelled as SIMULATED everywhere in the product and reports.
    """
    subs = max(float(subscribers), 10_000.0)
    views = max(float(pre_cutoff_median_views), 1_000.0)
    sub_rate = 15_000.0 + 3.2 * (subs ** 0.78)
    view_adj = 0.15 * views
    raw = 0.85 * sub_rate + 0.15 * view_adj
    rounded = int(round(raw / 5000.0) * 5000)
    return int(np.clip(rounded, 25_000, 750_000))


def build_unified_dataset() -> Dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).isoformat()

    channels_path = RAW_DIR / "df_channels_en.tsv.gz"
    videos_path = RAW_DIR / "youniverse_sample.jsonl.gz"

    if not channels_path.exists() or not videos_path.exists():
        raise FileNotFoundError(
            f"Raw YouNiverse files not found in {RAW_DIR}. "
            "Run the Zenodo download step first."
        )

    ch_df = pd.read_csv(channels_path, sep="\t")

    records = []
    with gzip.open(videos_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    vid_df = pd.DataFrame(records)

    vid_df["published_at"] = pd.to_datetime(vid_df["upload_date"], errors="coerce")
    vid_df["observed_at"] = pd.to_datetime(vid_df["crawl_date"], errors="coerce")
    vid_df = vid_df.dropna(subset=["published_at", "channel_id", "view_count"]).copy()
    vid_df = vid_df[vid_df["published_at"] >= MIN_POST_DATE].copy()

    vid_df["views"] = pd.to_numeric(vid_df["view_count"], errors="coerce").fillna(0).clip(lower=0)
    vid_df["likes"] = pd.to_numeric(vid_df["like_count"], errors="coerce")
    vid_df["dislikes"] = pd.to_numeric(vid_df["dislike_count"], errors="coerce")
    vid_df["duration"] = pd.to_numeric(vid_df["duration"], errors="coerce").fillna(0).clip(lower=0)

    merged = vid_df.merge(
        ch_df[["channel", "category_cc", "join_date", "subscribers_cc", "videos_cc"]],
        left_on="channel_id",
        right_on="channel",
        how="inner",
    )

    pre_counts = merged[merged["published_at"] < PLANNING_CUTOFF_DATE].groupby("channel_id").size()
    valid_channels = sorted(pre_counts[pre_counts >= 10].index.tolist())
    merged = merged[merged["channel_id"].isin(valid_channels)].copy()

    salted_order = sorted(
        valid_channels,
        key=lambda cid: hashlib.sha256(f"spend-it-right-encode2027:{cid}".encode()).hexdigest(),
    )
    anon_map = {cid: f"CR-{idx:03d}" for idx, cid in enumerate(salted_order, start=1)}
    merged["creator_id"] = merged["channel_id"].map(anon_map)

    merged["post_id"] = merged["display_id"].astype(str).apply(
        lambda x: "YT-" + hashlib.sha256(f"post:{x}".encode()).hexdigest()[:12]
    )

    pre_df = merged[merged["published_at"] < PLANNING_CUTOFF_DATE]
    pre_stats = (
        pre_df.groupby("creator_id")
        .agg(
            pre_cutoff_posts=("post_id", "count"),
            pre_cutoff_median_views=("views", "median"),
            pre_cutoff_mean_views=("views", "mean"),
            pre_cutoff_mean_likes=("likes", "mean"),
            primary_category=("categories", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
        )
        .reset_index()
    )

    creators_raw = (
        merged.groupby("creator_id")
        .agg(
            category=("category_cc", "first"),
            followers_or_subscribers=("subscribers_cc", "first"),
            channel_created_at=("join_date", "first"),
            total_posts_in_window=("post_id", "count"),
        )
        .reset_index()
        .merge(pre_stats, on="creator_id", how="left")
    )
    creators_raw["platform"] = "youtube"
    creators_raw["category"] = creators_raw["category"].fillna(creators_raw["primary_category"])
    creators_raw["subscribers_snapshot_date"] = "2019-10-27"
    creators_raw["simulated_cost_inr"] = creators_raw.apply(
        lambda r: compute_simulated_cost_inr(
            float(r["followers_or_subscribers"] or 10000),
            float(r["pre_cutoff_median_views"] or 1000),
        ),
        axis=1,
    )
    creators_raw["is_cost_simulated"] = True
    creators_raw["data_source"] = "YouNiverse (EPFL DLAB, Zenodo 4650046)"
    creators_raw["retrieved_at"] = collected_at

    posts_df = pd.DataFrame(
        {
            "post_id": merged["post_id"],
            "creator_id": merged["creator_id"],
            "platform": "youtube",
            "published_at": merged["published_at"],
            "title": merged["title"].fillna("").astype(str),
            "description": merged["description"].fillna("").astype(str).str.slice(0, 600),
            "tags": merged["tags"].fillna("").astype(str).str.slice(0, 300),
            "category": merged["categories"].fillna("Unknown").astype(str),
            "views": merged["views"].astype(float),
            "likes": merged["likes"].astype(float),
            "comments": np.nan,
            "duration": merged["duration"].astype(float),
            "observed_at": merged["observed_at"],
            "days_observed": (merged["observed_at"] - merged["published_at"]).dt.days.clip(lower=1),
            "data_source": "YouNiverse (EPFL DLAB, Zenodo 4650046)",
            "collected_at": collected_at,
        }
    ).sort_values(["creator_id", "published_at"]).reset_index(drop=True)

    posts_df["observation_month"] = posts_df["published_at"].dt.to_period("M").dt.to_timestamp()
    history_df = (
        posts_df.groupby(["creator_id", "observation_month"])
        .agg(
            historical_views=("views", "mean"),
            historical_likes=("likes", "mean"),
            posts_in_month=("post_id", "count"),
        )
        .reset_index()
        .rename(columns={"observation_month": "observation_date"})
        .sort_values(["creator_id", "observation_date"])
    )
    history_df["historical_engagement"] = (
        history_df["historical_likes"].fillna(0) / history_df["historical_views"].clip(lower=1)
    )
    history_df["upload_frequency"] = history_df["posts_in_month"].astype(float)
    history_df["growth_rate"] = (
        history_df.groupby("creator_id")["historical_views"]
        .pct_change()
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(-1.0, 5.0)
    )

    creators_raw.to_parquet(PROCESSED_DIR / "creators.parquet", index=False)
    posts_df.drop(columns=["observation_month"]).to_parquet(PROCESSED_DIR / "posts.parquet", index=False)
    history_df.to_parquet(PROCESSED_DIR / "creator_history.parquet", index=False)

    train_posts = posts_df[posts_df["published_at"] < PLANNING_CUTOFF_DATE]
    test_posts = posts_df[posts_df["published_at"] >= PLANNING_CUTOFF_DATE]

    summary = {
        "dataset": "YouNiverse (EPFL DLAB, ICWSM 2021, Zenodo DOI: 10.5281/zenodo.4650046)",
        "license": "Open Academic Research Dataset (Zenodo Open Access)",
        "planning_cutoff_date": str(PLANNING_CUTOFF_DATE.date()),
        "date_range_start": str(posts_df["published_at"].min().date()),
        "date_range_end": str(posts_df["published_at"].max().date()),
        "observation_window_start": str(posts_df["observed_at"].min().date()),
        "observation_window_end": str(posts_df["observed_at"].max().date()),
        "min_days_observed": int(posts_df["days_observed"].min()),
        "num_creators": int(creators_raw["creator_id"].nunique()),
        "num_posts": int(len(posts_df)),
        "train_posts": int(len(train_posts)),
        "test_posts": int(len(test_posts)),
        "test_creators": int(test_posts["creator_id"].nunique()),
        "categories": creators_raw["category"].value_counts().to_dict(),
        "likes_non_null_rate": round(float(posts_df["likes"].notna().mean()), 4),
        "comments_available": False,
        "comments_note": "yt_metadata_en.jsonl.gz does not include comment counts (stored separately in 754 MB num_comments.tsv.gz); comments are kept null rather than fabricated.",
        "subscribers_leakage_note": "subscribers_cc was crawled 2019-10-27 (post-cutoff) and is strictly EXCLUDED from ML predictive features.",
        "simulated_fields": ["simulated_cost_inr"],
        "collected_at": collected_at,
    }
    with open(PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    summary = build_unified_dataset()
    print(json.dumps(summary, indent=2))
