"""
Inference Engine for Influencer Intel.

Loads offline-trained model artifacts from backend/artifacts/.
NEVER retrains at request time and NEVER silently falls back to LLM guesses
if artifacts fail to load.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import joblib
import numpy as np
import pandas as pd

from app.ml.features import (
    build_chronological_features,
    transform_content_features,
)

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLANNING_CUTOFF_DATE = pd.Timestamp("2019-04-01")


class ModelArtifactError(RuntimeError):
    """Raised when trained ML artifacts cannot be loaded."""


class InfluencerIntelModel:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self._views_model = None
        self._likes_model = None
        self._q_low = None
        self._q_high = None
        self._conformal_q_hat = 0.0
        self._pipeline: Optional[Dict[str, Any]] = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._loaded = False

    def load(self) -> None:
        required = [
            "views_model.joblib",
            "likes_model.joblib",
            "quantile_models.joblib",
            "feature_pipeline.joblib",
            "model_metadata.json",
        ]
        missing = [f for f in required if not (self.artifacts_dir / f).exists()]
        if missing:
            raise ModelArtifactError(
                f"Missing required trained ML artifacts in {self.artifacts_dir}: {missing}. "
                "Run `python3 app/ml/train.py` offline before starting the API."
            )
        try:
            self._views_model = joblib.load(self.artifacts_dir / "views_model.joblib")
            self._likes_model = joblib.load(self.artifacts_dir / "likes_model.joblib")
            q_bundle = joblib.load(self.artifacts_dir / "quantile_models.joblib")
            self._q_low = q_bundle["q_low"]
            self._q_high = q_bundle["q_high"]
            self._conformal_q_hat = float(q_bundle["conformal_q_hat"])
            self._pipeline = joblib.load(self.artifacts_dir / "feature_pipeline.joblib")
            with open(self.artifacts_dir / "model_metadata.json", "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
            self._loaded = True
        except Exception as exc:
            self._loaded = False
            raise ModelArtifactError(f"Failed to load ML artifacts: {exc}") from exc

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def metadata(self) -> Dict[str, Any]:
        if not self._loaded or self._metadata is None:
            raise ModelArtifactError("Model is not loaded.")
        return self._metadata

    def predict_next_posts_for_creators(
        self,
        posts_df: pd.DataFrame,
        creators_df: pd.DataFrame,
        campaign_topic_text: str = "",
        cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
    ) -> List[Dict[str, Any]]:
        """
        Predict next-post performance for each creator using strictly historical
        posts published BEFORE `cutoff_date`.
        """
        if not self._loaded or self._pipeline is None:
            raise ModelArtifactError("Model is not loaded. Call load() first.")

        hist_posts = posts_df[pd.to_datetime(posts_df["published_at"]) < cutoff_date].copy()
        if hist_posts.empty:
            raise ValueError("No historical posts available before planning cutoff.")

        # Append a synthetic "next post" row per creator right at cutoff_date so
        # build_chronological_features computes exact shift(1) historical stats up to cutoff
        next_rows = []
        for _, cr in creators_df.iterrows():
            cid = cr["creator_id"]
            c_posts = hist_posts[hist_posts["creator_id"] == cid].sort_values("published_at")
            if c_posts.empty:
                continue
            med_dur = float(c_posts["duration"].median())
            primary_cat = str(cr["category"])
            sample_title = campaign_topic_text.strip() or str(c_posts["title"].iloc[-1])
            next_rows.append(
                {
                    "post_id": f"NEXT-{cid}",
                    "creator_id": cid,
                    "platform": "youtube",
                    "published_at": cutoff_date,
                    "title": sample_title,
                    "description": campaign_topic_text.strip() or str(c_posts["description"].iloc[-1])[:200],
                    "tags": str(c_posts["tags"].iloc[-1])[:150],
                    "category": primary_cat,
                    "views": 0.0,
                    "likes": np.nan,
                    "comments": np.nan,
                    "duration": med_dur,
                    "observed_at": cutoff_date,
                    "days_observed": 30,
                    "data_source": "inference_query",
                    "collected_at": str(cutoff_date),
                }
            )

        if not next_rows:
            return []

        combined = pd.concat([hist_posts, pd.DataFrame(next_rows)], ignore_index=True)
        feat_df, _ = build_chronological_features(combined, category_map=self._pipeline["category_map"])
        next_feat = feat_df[feat_df["post_id"].str.startswith("NEXT-")].copy()
        next_feat = transform_content_features(next_feat, self._pipeline["tfidf"], self._pipeline["svd"])

        feature_cols = self._pipeline["feature_columns"]
        X_next = next_feat[feature_cols]

        pred_log_views = self._views_model.predict(X_next)
        pred_log_lo = self._q_low.predict(X_next) - self._conformal_q_hat
        pred_log_hi = self._q_high.predict(X_next) + self._conformal_q_hat
        pred_log_likes = self._likes_model.predict(X_next)

        # Enforce monotonicity lo <= central <= hi
        pred_log_lo = np.minimum(pred_log_lo, pred_log_views)
        pred_log_hi = np.maximum(pred_log_hi, pred_log_views)

        results: List[Dict[str, Any]] = []
        for idx, (_, row) in enumerate(next_feat.iterrows()):
            v_central = float(np.expm1(np.clip(pred_log_views[idx], 0, 20)))
            v_low = float(np.expm1(np.clip(pred_log_lo[idx], 0, 20)))
            v_high = float(np.expm1(np.clip(pred_log_hi[idx], 0, 20)))
            l_central = float(np.expm1(np.clip(pred_log_likes[idx], 0, 20)))
            l_central = min(l_central, v_central * 0.35)  # physical upper bound
            eng_rate = l_central / max(v_central, 1.0)

            recent_5_avg = float(row["recent_5_mean_raw_views"]) if pd.notna(row["recent_5_mean_raw_views"]) else v_central
            vs_baseline_pct = ((v_central - recent_5_avg) / max(recent_5_avg, 1.0)) * 100.0
            interval_ratio = v_high / max(v_low, 1.0)
            if interval_ratio <= 6.0 and row["creator_post_index"] >= 25:
                confidence_level = "high"
            elif interval_ratio <= 18.0:
                confidence_level = "medium"
            else:
                confidence_level = "low"

            results.append(
                {
                    "creator_id": row["creator_id"],
                    "predicted_views_low": round(v_low, 1),
                    "predicted_views_central": round(v_central, 1),
                    "predicted_views_high": round(v_high, 1),
                    "predicted_likes": round(l_central, 1),
                    "predicted_comments": None,  # Unavailable in yt_metadata_en; never invented
                    "predicted_engagement_rate": round(eng_rate, 5),
                    "recent_5_baseline_views": round(recent_5_avg, 1),
                    "vs_recent_baseline_pct": round(vs_baseline_pct, 1),
                    "historical_post_count": int(row["creator_post_index"]),
                    "interval_width_ratio": round(interval_ratio, 2),
                    "confidence_level": confidence_level,
                    "interval_label": "Calibrated 80% Conformal Interval (81.4% empirical test coverage)",
                    "model_version": self.metadata["model_version"],
                }
            )
        return results


_singleton_model: Optional[InfluencerIntelModel] = None


def get_intel_model() -> InfluencerIntelModel:
    global _singleton_model
    if _singleton_model is None:
        _singleton_model = InfluencerIntelModel()
        _singleton_model.load()
    return _singleton_model
