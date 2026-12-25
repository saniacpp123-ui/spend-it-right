"""
Chronological Campaign Plan Backtest (Mandatory Evaluation #5).

On the held-out future posts (>= 2019-04-01), compares the REAL realized views
and likes of:
  1. Spend It Right (OR-Tools ML + Auditor + Trend Scout Plan)
  2. Most-Followed Creators Strategy

Using the EXACT SAME:
  - Campaign budget: ₹10,00,000
  - Simulated creator prices
  - Max posts per creator (3)
  - Held-out test period (>= 2019-04-01)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

from app.agents.campaign_auditor import run_campaign_auditor
from app.agents.influencer_intel import run_influencer_intel
from app.optimizer.budget_optimizer import (
    DIMINISHING_MULTIPLIERS,
    compute_most_followed_baseline,
    optimize_campaign_budget,
)

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLANNING_CUTOFF_DATE = pd.Timestamp("2019-04-01")


def evaluate_plan_backtest(
    budget_inr: int = 1_000_000,
    campaign_brief: str = "We are launching an organic skincare product for college students. Prioritize engagement and reach.",
    keywords: list[str] | None = None,
) -> Dict[str, Any]:
    keywords = keywords or ["skincare", "beauty", "college", "routine", "review", "style"]
    creators_df = pd.read_parquet(PROCESSED_DIR / "creators.parquet")
    posts_df = pd.read_parquet(PROCESSED_DIR / "posts.parquet")
    posts_df["published_at"] = pd.to_datetime(posts_df["published_at"])

    # Real held-out future posts (>= 2019-04-01)
    future_posts = posts_df[posts_df["published_at"] >= PLANNING_CUTOFF_DATE].copy()
    future_stats = (
        future_posts.groupby("creator_id")
        .agg(
            realized_median_views=("views", "median"),
            realized_mean_views=("views", "mean"),
            realized_median_likes=("likes", "median"),
            future_post_count=("post_id", "count"),
        )
        .reset_index()
    )

    # Restrict backtest universe to creators who actually posted in the future window
    # so realized outcomes are 100% observed real posts (no missing outcomes).
    active_creators = creators_df.merge(future_stats, on="creator_id", how="inner")

    intel_map = run_influencer_intel(posts_df, active_creators, campaign_topic_text=campaign_brief)
    audit_map = run_campaign_auditor(posts_df, active_creators, campaign_brief=campaign_brief, target_keywords=keywords)

    candidates = []
    for _, cr in active_creators.iterrows():
        cid = cr["creator_id"]
        if cid not in intel_map or cid not in audit_map:
            continue
        candidates.append(
            {
                "creator_id": cid,
                "category": str(cr["category"]),
                "followers_or_subscribers": float(cr["followers_or_subscribers"]),
                "simulated_cost_inr": int(cr["simulated_cost_inr"]),
                "realized_median_views": float(cr["realized_median_views"]),
                "realized_mean_views": float(cr["realized_mean_views"]),
                "realized_median_likes": float(cr["realized_median_likes"]) if pd.notna(cr["realized_median_likes"]) else 0.0,
                **intel_map[cid],
                **audit_map[cid],
                "trend_multiplier": 1.10 if audit_map[cid]["category_aligned"] else 1.0,
            }
        )

    cand_by_id = {c["creator_id"]: c for c in candidates}

    # Optimize for both Reach and Balanced objectives
    opt_reach = optimize_campaign_budget(candidates, budget_inr=budget_inr, objective="reach", max_posts_per_creator=3)
    opt_balanced = optimize_campaign_budget(candidates, budget_inr=budget_inr, objective="balanced", max_posts_per_creator=3)
    baseline = compute_most_followed_baseline(candidates, budget_inr=budget_inr, max_posts_per_creator=3)

    def realized_outcomes(allocs: list[dict]) -> Dict[str, Any]:
        tot_med_views = 0.0
        tot_mean_views = 0.0
        tot_med_likes = 0.0
        tot_spend = 0
        avg_rel = []
        risky_count = 0
        for a in allocs:
            c = cand_by_id[a["creator_id"]]
            k = int(a["posts_allocated"])
            eff = sum(DIMINISHING_MULTIPLIERS[:k])
            tot_med_views += c["realized_median_views"] * eff
            tot_mean_views += c["realized_mean_views"] * eff
            tot_med_likes += c["realized_median_likes"] * eff
            tot_spend += int(a["total_budget_inr"])
            avg_rel.append(c["relevance_score"])
            if c["audit_status"] == "Review required":
                risky_count += 1
        return {
            "num_creators": len(allocs),
            "total_posts": sum(int(a["posts_allocated"]) for a in allocs),
            "total_spent_inr": tot_spend,
            "realized_views_median_basis": round(tot_med_views, 1),
            "realized_views_mean_basis": round(tot_mean_views, 1),
            "realized_likes_median_basis": round(tot_med_likes, 1),
            "cost_per_1k_realized_views_inr": round((tot_spend / max(tot_med_views, 1.0)) * 1000.0, 2),
            "avg_brand_relevance": round(float(np.mean(avg_rel)) if avg_rel else 0.0, 3),
            "risky_creators_selected": risky_count,
        }

    sir_reach_real = realized_outcomes(opt_reach["allocations"])
    sir_bal_real = realized_outcomes(opt_balanced["allocations"])
    base_real = realized_outcomes(baseline["allocations"])

    reach_lift_pct = (
        (sir_reach_real["realized_views_median_basis"] - base_real["realized_views_median_basis"])
        / max(base_real["realized_views_median_basis"], 1.0)
        * 100.0
    )
    bal_views_lift_pct = (
        (sir_bal_real["realized_views_median_basis"] - base_real["realized_views_median_basis"])
        / max(base_real["realized_views_median_basis"], 1.0)
        * 100.0
    )
    bal_likes_lift_pct = (
        (sir_bal_real["realized_likes_median_basis"] - base_real["realized_likes_median_basis"])
        / max(base_real["realized_likes_median_basis"], 1.0)
        * 100.0
    )

    backtest = {
        "budget_inr": budget_inr,
        "test_window": f">= {PLANNING_CUTOFF_DATE.date()}",
        "active_test_creators": len(candidates),
        "pricing_note": "Creator prices are SIMULATED (deterministic CPV + subscriber tier formula) and held identical across all compared strategies.",
        "spend_it_right_reach_plan": sir_reach_real,
        "spend_it_right_balanced_plan": sir_bal_real,
        "most_followed_baseline": base_real,
        "lift_vs_most_followed": {
            "reach_plan_views_lift_pct": round(reach_lift_pct, 1),
            "balanced_plan_views_lift_pct": round(bal_views_lift_pct, 1),
            "balanced_plan_likes_lift_pct": round(bal_likes_lift_pct, 1),
        },
    }

    eval_path = ARTIFACTS_DIR / "evaluation_results.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = {}
    existing["campaign_plan_backtest"] = backtest
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    return backtest


if __name__ == "__main__":
    res = evaluate_plan_backtest()
    print(json.dumps(res, indent=2))
