"""
Influencer Intel Agent — Wraps the trained ML prediction engine and enriches
predictions with creator metadata and baseline lift analysis.
"""

from __future__ import annotations

from typing import Dict, Any, List

import pandas as pd

from app.ml.predict import get_intel_model, PLANNING_CUTOFF_DATE


def run_influencer_intel(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
    campaign_topic_text: str = "",
    cutoff_date: pd.Timestamp = PLANNING_CUTOFF_DATE,
) -> Dict[str, Dict[str, Any]]:
    model = get_intel_model()
    preds = model.predict_next_posts_for_creators(
        posts_df=posts_df,
        creators_df=creators_df,
        campaign_topic_text=campaign_topic_text,
        cutoff_date=cutoff_date,
    )
    return {p["creator_id"]: p for p in preds}
