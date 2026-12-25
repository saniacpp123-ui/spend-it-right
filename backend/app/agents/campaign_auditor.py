"""
Campaign Auditor Agent — Two Independent Modules:
  Module A: Engagement Anomaly Detection (Isolation Forest + Robust MAD Z-scores)
  Module B: Brand Relevance Scoring (TF-IDF Cosine Similarity + Category Alignment)

CRITICAL POLICY:
- Anomalies are NEVER treated as proof of fraud.
- Uses calibrated, non-accusatory language: "Review required",
  "Unusual engagement pattern", "Historical inconsistency", "Clear".
- Anomaly detection is strictly decoupled from Brand Relevance.
"""

from __future__ import annotations

import re
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PLANNING_CUTOFF_DATE = pd.Timestamp("2019-04-01")

# Map campaign product/audience domains to aligned YouTube categories
DOMAIN_CATEGORY_MAP: Dict[str, List[str]] = {
    "skincare": ["Howto & Style", "People & Blogs", "Education"],
    "sunscreen": ["Howto & Style", "People & Blogs", "Travel & Events"],
    "beauty": ["Howto & Style", "People & Blogs", "Entertainment"],
    "makeup": ["Howto & Style", "People & Blogs"],
    "fashion": ["Howto & Style", "People & Blogs", "Entertainment"],
    "college": ["People & Blogs", "Comedy", "Education", "Howto & Style", "Entertainment"],
    "student": ["Education", "People & Blogs", "Comedy", "Science & Technology"],
    "tech": ["Science & Technology", "Education", "Gaming"],
    "gadget": ["Science & Technology", "Gaming", "Howto & Style"],
    "software": ["Science & Technology", "Education"],
    "fitness": ["Sports", "Howto & Style", "People & Blogs"],
    "food": ["Howto & Style", "People & Blogs", "Travel & Events"],
    "travel": ["Travel & Events", "People & Blogs", "Autos & Vehicles"],
    "music": ["Music", "Entertainment"],
    "gaming": ["Gaming", "Entertainment", "Comedy"],
    "auto": ["Autos & Vehicles", "Science & Technology"],
    "pet": ["Pets & Animals", "People & Blogs"],
}


def run_engagement_anomaly_module(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
    cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
) -> Dict[str, Dict[str, Any]]:
    """
    Module A: Unsupervised engagement anomaly detection across creators
    using Isolation Forest + Robust MAD statistics on historical posts (< cutoff_date).
    """
    hist = posts_df[pd.to_datetime(posts_df["published_at"]) < cutoff_date].copy()
    hist["like_view_ratio"] = np.where(
        hist["likes"].notna() & (hist["views"] > 0),
        hist["likes"] / hist["views"].clip(lower=1),
        np.nan,
    )

    rows = []
    for _, cr in creators_df.iterrows():
        cid = cr["creator_id"]
        sub = hist[hist["creator_id"] == cid].sort_values("published_at")
        if sub.empty:
            continue
        views = sub["views"].values
        lvr = sub["like_view_ratio"].dropna().values
        med_views = float(np.median(views))
        mean_views = float(np.mean(views))
        cv_views = float(np.std(views) / max(mean_views, 1.0))
        spike_ratio = float(np.max(views) / max(med_views, 1.0))
        med_lvr = float(np.median(lvr)) if len(lvr) > 0 else 0.03
        std_lvr = float(np.std(lvr)) if len(lvr) > 1 else 0.01
        missing_likes_rate = float(sub["likes"].isna().mean())

        # Recent 5 vs historical engagement shift
        recent_lvr = float(np.median(lvr[-5:])) if len(lvr) >= 5 else med_lvr
        eng_deviation = abs(recent_lvr - med_lvr) / max(med_lvr, 0.005)

        rows.append(
            {
                "creator_id": cid,
                "med_lvr": med_lvr,
                "std_lvr": std_lvr,
                "cv_views": cv_views,
                "spike_ratio": np.log1p(spike_ratio),
                "eng_deviation": eng_deviation,
                "missing_likes_rate": missing_likes_rate,
                "post_count": len(sub),
            }
        )

    feat_df = pd.DataFrame(rows)
    if feat_df.empty:
        return {}

    feature_cols = ["med_lvr", "std_lvr", "cv_views", "spike_ratio", "eng_deviation", "missing_likes_rate"]
    X = feat_df[feature_cols].fillna(0.0).values

    # Isolation Forest (contamination=0.12 flags ~12% most unusual engagement patterns)
    iso = IsolationForest(n_estimators=150, contamination=0.12, random_state=42)
    iso_labels = iso.fit_predict(X)  # -1 = unusual, 1 = normal
    iso_scores = -iso.decision_function(X)  # higher = more anomalous

    # Robust MAD z-score on likes-to-views ratio and view volatility
    med_lvr_all = np.median(feat_df["med_lvr"])
    mad_lvr = max(float(np.median(np.abs(feat_df["med_lvr"] - med_lvr_all))), 1e-4)
    z_lvr = np.abs(feat_df["med_lvr"] - med_lvr_all) / (1.4826 * mad_lvr)

    med_cv_all = np.median(feat_df["cv_views"])
    mad_cv = max(float(np.median(np.abs(feat_df["cv_views"] - med_cv_all))), 1e-4)
    z_cv = np.abs(feat_df["cv_views"] - med_cv_all) / (1.4826 * mad_cv)

    out: Dict[str, Dict[str, Any]] = {}
    for i, row in feat_df.iterrows():
        cid = row["creator_id"]
        flags: List[str] = []
        if row["missing_likes_rate"] > 0.35:
            flags.append("Insufficient evidence: likes hidden/unavailable on >35% of historical posts")
        if z_lvr.iloc[i] > 3.0:
            flags.append(
                f"Unusual engagement pattern: median like-to-view ratio ({row['med_lvr']*100:.2f}%) "
                f"deviates from peer distribution (robust z={z_lvr.iloc[i]:.1f})"
            )
        if z_cv.iloc[i] > 3.0 or row["cv_views"] > 2.5:
            flags.append(
                f"Historical inconsistency: high view volatility across posts (CV={row['cv_views']:.2f})"
            )
        if row["eng_deviation"] > 0.75:
            flags.append("Recent engagement shift: last 5 posts diverge from creator's long-term engagement ratio")

        is_iso_anomaly = int(iso_labels[i]) == -1
        if is_iso_anomaly and not flags:
            flags.append("Unusual engagement pattern flagged by Isolation Forest multivariate profile")

        if is_iso_anomaly or len(flags) >= 2:
            status = "Review required"
            trust_multiplier = 0.65
        elif len(flags) == 1:
            status = "Minor historical inconsistency"
            trust_multiplier = 0.85
        else:
            status = "Clear"
            trust_multiplier = 1.0

        out[cid] = {
            "creator_id": cid,
            "audit_status": status,
            "anomaly_score": round(float(iso_scores[i]), 4),
            "trust_multiplier": trust_multiplier,
            "median_like_view_ratio": round(float(row["med_lvr"]), 5),
            "view_volatility_cv": round(float(row["cv_views"]), 2),
            "risk_flags": flags,
        }
    return out


def run_brand_relevance_module(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
    campaign_brief: str,
    target_keywords: List[str],
    cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
) -> Dict[str, Dict[str, Any]]:
    """
    Module B: Brand Relevance Scoring via TF-IDF cosine similarity + category alignment.
    Strictly independent of engagement anomaly detection.
    """
    hist = posts_df[pd.to_datetime(posts_df["published_at"]) < cutoff_date].copy()
    brief_lower = (campaign_brief + " " + " ".join(target_keywords)).lower()

    # Determine aligned categories from campaign brief keywords
    aligned_categories = set()
    for kw, cats in DOMAIN_CATEGORY_MAP.items():
        if kw in brief_lower:
            aligned_categories.update(cats)
    if not aligned_categories:
        aligned_categories = {"Howto & Style", "People & Blogs", "Entertainment", "Education"}

    # Build per-creator text corpus from their recent 30 historical posts
    creator_ids: List[str] = []
    creator_docs: List[str] = []
    creator_cats: Dict[str, str] = {}
    creator_sample_titles: Dict[str, List[str]] = {}

    for _, cr in creators_df.iterrows():
        cid = cr["creator_id"]
        sub = hist[hist["creator_id"] == cid].sort_values("published_at").tail(30)
        if sub.empty:
            continue
        doc = " ".join(
            (sub["title"].fillna("") + " " + sub["tags"].fillna("") + " " + sub["category"].fillna("")).tolist()
        )
        creator_ids.append(cid)
        creator_docs.append(doc)
        creator_cats[cid] = str(cr["category"])
        creator_sample_titles[cid] = sub["title"].dropna().tail(5).tolist()

    if not creator_docs:
        return {}

    query_doc = campaign_brief + " " + " ".join(target_keywords) + " " + " ".join(aligned_categories)
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    corpus_mat = vec.fit_transform(creator_docs + [query_doc])
    sims = cosine_similarity(corpus_mat[:-1], corpus_mat[-1:]).ravel()

    # Normalize cosine similarity relative to corpus distribution for clear 0-1 scoring
    max_sim = max(float(np.max(sims)), 0.05)
    feature_names = np.array(vec.get_feature_names_out())
    query_vec = corpus_mat[-1].toarray().ravel()
    query_terms = set(feature_names[query_vec > 0])

    out: Dict[str, Dict[str, Any]] = {}
    for idx, cid in enumerate(creator_ids):
        cat = creator_cats[cid]
        raw_sim = float(sims[idx])
        norm_sim = min(1.0, raw_sim / max(max_sim * 0.85, 0.08))
        cat_bonus = 0.35 if cat in aligned_categories else 0.0
        relevance_score = float(np.clip(0.65 * norm_sim + cat_bonus, 0.05, 0.99))

        # Extract top creator terms & overlap with query
        cr_vec = corpus_mat[idx].toarray().ravel()
        top_idx = np.argsort(cr_vec)[-12:][::-1]
        top_terms = [str(feature_names[i]) for i in top_idx if cr_vec[i] > 0]
        relevant_topics = [t for t in top_terms if t in query_terms or any(k.lower() in t for k in target_keywords)][:5]
        irrelevant_topics = [t for t in top_terms if t not in relevant_topics][:4]

        brand_flags: List[str] = []
        if cat in {"News & Politics"} and "news" not in brief_lower and "politic" not in brief_lower:
            brand_flags.append("Brand safety review: creator primarily publishes News & Politics content")
            relevance_score = min(relevance_score, 0.30)
        if relevance_score < 0.35:
            brand_flags.append(f"Low topical overlap with campaign brief (primary category: {cat})")

        evidence = (
            f"Primary category '{cat}' ({'aligned' if cat in aligned_categories else 'adjacent/non-core'}). "
            f"TF-IDF cosine similarity={raw_sim:.3f}. "
            + (f"Matched topics: {', '.join(relevant_topics)}." if relevant_topics else "Limited direct keyword overlap in recent titles.")
        )

        out[cid] = {
            "creator_id": cid,
            "relevance_score": round(relevance_score, 3),
            "cosine_similarity": round(raw_sim, 4),
            "category_aligned": cat in aligned_categories,
            "relevant_topics": relevant_topics,
            "irrelevant_topics": irrelevant_topics,
            "evidence": evidence,
            "brand_risk_flags": brand_flags,
        }
    return out


def run_campaign_auditor(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
    campaign_brief: str,
    target_keywords: List[str],
    cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
) -> Dict[str, Dict[str, Any]]:
    """Combine independent Anomaly Detection and Brand Relevance outputs per creator."""
    anomalies = run_engagement_anomaly_module(posts_df, creators_df, cutoff_date=cutoff_date)
    relevances = run_brand_relevance_module(posts_df, creators_df, campaign_brief, target_keywords, cutoff_date=cutoff_date)

    combined: Dict[str, Dict[str, Any]] = {}
    for cid in set(anomalies.keys()) | set(relevances.keys()):
        a = anomalies.get(cid, {})
        r = relevances.get(cid, {})
        combined[cid] = {
            "creator_id": cid,
            "audit_status": a.get("audit_status", "Clear"),
            "anomaly_score": a.get("anomaly_score", 0.0),
            "trust_multiplier": a.get("trust_multiplier", 1.0),
            "median_like_view_ratio": a.get("median_like_view_ratio", 0.0),
            "view_volatility_cv": a.get("view_volatility_cv", 0.0),
            "anomaly_flags": a.get("risk_flags", []),
            "relevance_score": r.get("relevance_score", 0.1),
            "cosine_similarity": r.get("cosine_similarity", 0.0),
            "category_aligned": r.get("category_aligned", False),
            "relevant_topics": r.get("relevant_topics", []),
            "irrelevant_topics": r.get("irrelevant_topics", []),
            "relevance_evidence": r.get("evidence", ""),
            "brand_risk_flags": r.get("brand_risk_flags", []),
            "all_risk_flags": a.get("risk_flags", []) + r.get("brand_risk_flags", []),
        }
    return combined
