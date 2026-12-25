"""
OR-Tools Mixed-Integer Linear Programming (MILP) Budget Optimizer for Spend It Right.

Mathematical Formulation:
- For each candidate creator i and post slot k in {1, ..., max_posts_i}:
    z_{i,k} in {0, 1}  (whether the k-th sponsored post from creator i is purchased)
    Ordering constraint: z_{i,k} <= z_{i,k-1}
- Diminishing returns multiplier d_k = [1.0, 0.85, 0.72] for posts 1, 2, 3.
- Utility per post slot:
    - Reach objective:      u_{i,k} = d_k * v_i * t_i * f_i * m_i
    - Engagement objective: u_{i,k} = d_k * e_i * t_i * f_i * m_i
    - Balanced objective:   u_{i,k} = d_k * (0.5 * v_i_norm + 0.5 * e_i_norm) * t_i * f_i * m_i
  where v_i = predicted views, e_i = predicted likes, t_i = audit trust multiplier,
  f_i = brand relevance score, m_i = trend momentum multiplier.
- Constraints:
    1. Budget cap:          sum_{i,k} z_{i,k} * c_i <= B
    2. Max posts / creator: sum_k z_{i,k} <= max_posts_i (capped at 1 if Review required)
    3. Single-creator cap:  sum_k z_{i,k} * c_i <= max_share * B (when budget >= ₹3,00,000)
    4. Risk spend cap:      sum_{i in risky, k} z_{i,k} * c_i <= 0.20 * B
    5. Diversity:           sum_i z_{i,1} >= min_creators (when feasible)
    6. Exclusions:          z_{i,k} = 0 for i in excluded_creators
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Set

import numpy as np
from ortools.linear_solver import pywraplp

DIMINISHING_MULTIPLIERS = [1.0, 0.85, 0.72, 0.60]


def optimize_campaign_budget(
    candidates: List[Dict[str, Any]],
    budget_inr: int,
    objective: str = "balanced",
    max_posts_per_creator: int = 3,
    min_relevance: float = 0.25,
    excluded_creators: Optional[Set[str]] = None,
    max_risky_budget_share: float = 0.20,
) -> Dict[str, Any]:
    """
    Solve the integer budget allocation problem using Google OR-Tools CBC solver.
    """
    excluded = set(excluded_creators or [])
    budget = max(int(budget_inr), 0)

    # Filter eligible candidates
    eligible = [
        c for c in candidates
        if c["creator_id"] not in excluded
        and c["simulated_cost_inr"] <= budget
        and c["relevance_score"] >= min_relevance
    ]
    # Graceful fallback if min_relevance is too strict for small pools
    if len(eligible) < 3:
        eligible = [
            c for c in candidates
            if c["creator_id"] not in excluded and c["simulated_cost_inr"] <= budget
        ]

    if not eligible or budget < 25_000:
        return {
            "status": "infeasible",
            "budget_inr": budget,
            "total_spent_inr": 0,
            "unused_budget_inr": budget,
            "budget_utilization_pct": 0.0,
            "expected_views_central": 0.0,
            "expected_views_low": 0.0,
            "expected_views_high": 0.0,
            "expected_likes": 0.0,
            "allocations": [],
            "rejected_alternatives": [],
        }

    # Normalize views & likes for balanced objective
    max_v = max(float(c["predicted_views_central"]) for c in eligible) or 1.0
    max_e = max(float(c["predicted_likes"]) for c in eligible) or 1.0

    solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("OR-Tools CBC solver unavailable.")

    z: Dict[tuple, Any] = {}
    slot_utils: Dict[tuple, float] = {}

    for c in eligible:
        cid = c["creator_id"]
        is_risky = c["audit_status"] == "Review required"
        cap_posts = 1 if is_risky else min(max_posts_per_creator, len(DIMINISHING_MULTIPLIERS))
        v = float(c["predicted_views_central"])
        e = float(c["predicted_likes"])
        trust = float(c["trust_multiplier"])
        rel = float(c["relevance_score"])
        trend_mult = float(c.get("trend_multiplier", 1.0))

        # Uncertainty penalty: slightly discount very wide intervals to prefer reliable reach
        unc_ratio = float(c.get("interval_width_ratio", 10.0))
        unc_factor = 1.0 / (1.0 + 0.015 * max(0.0, unc_ratio - 8.0))

        if objective == "reach":
            base_val = v
        elif objective == "engagement":
            base_val = e * 25.0  # scale comparable to views
        else:  # balanced
            base_val = 0.55 * (v / max_v) * 100_000.0 + 0.45 * (e / max_e) * 100_000.0

        for k in range(cap_posts):
            var = solver.BoolVar(f"z_{cid}_{k}")
            z[(cid, k)] = var
            d_k = DIMINISHING_MULTIPLIERS[k]
            slot_utils[(cid, k)] = base_val * d_k * trust * rel * trend_mult * unc_factor
            if k > 0:
                solver.Add(var <= z[(cid, k - 1)])

    # 1. Total budget constraint
    solver.Add(
        sum(
            z[(c["creator_id"], k)] * int(c["simulated_cost_inr"])
            for c in eligible
            for k in range(1 if c["audit_status"] == "Review required" else min(max_posts_per_creator, len(DIMINISHING_MULTIPLIERS)))
        )
        <= budget
    )

    # 2. Single-creator concentration cap (max 35% of budget when budget >= ₹3,00,000)
    if budget >= 300_000:
        max_single_spend = int(budget * 0.35)
        for c in eligible:
            cid = c["creator_id"]
            cost = int(c["simulated_cost_inr"])
            if cost <= max_single_spend:
                cap_posts = 1 if c["audit_status"] == "Review required" else min(max_posts_per_creator, len(DIMINISHING_MULTIPLIERS))
                solver.Add(sum(z[(cid, k)] * cost for k in range(cap_posts)) <= max_single_spend)

    # 3. Risky creator budget cap (<= 20% of total budget)
    risky_vars = [
        z[(c["creator_id"], 0)] * int(c["simulated_cost_inr"])
        for c in eligible
        if c["audit_status"] == "Review required"
    ]
    if risky_vars:
        solver.Add(sum(risky_vars) <= int(budget * max_risky_budget_share))

    # 4. Creator diversity constraint (at least 4 creators if affordable)
    cheapest_4 = sum(sorted(int(c["simulated_cost_inr"]) for c in eligible)[:4])
    if len(eligible) >= 4 and budget >= cheapest_4:
        solver.Add(sum(z[(c["creator_id"], 0)] for c in eligible) >= 4)

    # Objective: Maximize total adjusted utility
    solver.Maximize(sum(z[key] * slot_utils[key] for key in z))

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return {
            "status": "infeasible",
            "budget_inr": budget,
            "total_spent_inr": 0,
            "unused_budget_inr": budget,
            "budget_utilization_pct": 0.0,
            "expected_views_central": 0.0,
            "expected_views_low": 0.0,
            "expected_views_high": 0.0,
            "expected_likes": 0.0,
            "allocations": [],
            "rejected_alternatives": [],
        }

    allocations: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    total_spent = 0
    total_v_central = 0.0
    total_v_low = 0.0
    total_v_high = 0.0
    total_likes = 0.0

    for c in eligible:
        cid = c["creator_id"]
        cap_posts = 1 if c["audit_status"] == "Review required" else min(max_posts_per_creator, len(DIMINISHING_MULTIPLIERS))
        posts_bought = int(round(sum(z[(cid, k)].solution_value() for k in range(cap_posts))))
        if posts_bought <= 0:
            continue

        selected_ids.add(cid)
        cost_per_post = int(c["simulated_cost_inr"])
        spend = posts_bought * cost_per_post
        eff_mult = sum(DIMINISHING_MULTIPLIERS[:posts_bought])

        exp_v_central = round(float(c["predicted_views_central"]) * eff_mult, 1)
        exp_v_low = round(float(c["predicted_views_low"]) * eff_mult, 1)
        exp_v_high = round(float(c["predicted_views_high"]) * eff_mult, 1)
        exp_likes = round(float(c["predicted_likes"]) * eff_mult, 1)

        total_spent += spend
        total_v_central += exp_v_central
        total_v_low += exp_v_low
        total_v_high += exp_v_high
        total_likes += exp_likes

        allocations.append(
            {
                "creator_id": cid,
                "category": c["category"],
                "posts_allocated": posts_bought,
                "simulated_cost_per_post_inr": cost_per_post,
                "is_cost_simulated": True,
                "total_budget_inr": spend,
                "budget_share_pct": round((spend / max(budget, 1)) * 100.0, 1),
                "expected_views_low": exp_v_low,
                "expected_views_central": exp_v_central,
                "expected_views_high": exp_v_high,
                "expected_likes": exp_likes,
                "expected_engagement_rate": c["predicted_engagement_rate"],
                "relevance_score": c["relevance_score"],
                "audit_status": c["audit_status"],
                "trust_multiplier": c["trust_multiplier"],
                "trend_multiplier": c.get("trend_multiplier", 1.0),
                "confidence_level": c["confidence_level"],
                "vs_recent_baseline_pct": c["vs_recent_baseline_pct"],
                "risk_flags": c.get("all_risk_flags", []),
            }
        )

    allocations.sort(key=lambda x: x["total_budget_inr"], reverse=True)

    # Identify top rejected alternatives (high predicted views or high subscribers not chosen)
    unselected = [c for c in candidates if c["creator_id"] not in selected_ids]
    unselected.sort(
        key=lambda c: float(c.get("followers_or_subscribers", 0)) * 0.3 + float(c["predicted_views_central"]) * 0.7,
        reverse=True,
    )
    rejected_alternatives = []
    for u in unselected[:6]:
        reasons = []
        if u["creator_id"] in excluded:
            reasons.append("Explicitly excluded by brand manager")
        if u["audit_status"] == "Review required":
            reasons.append(f"Flagged for audit review ({u['audit_status']}; trust multiplier {u['trust_multiplier']})")
        if u["relevance_score"] < 0.40:
            reasons.append(f"Lower brand relevance ({u['relevance_score']:.2f}) for this campaign")
        roi_u = float(u["predicted_views_central"]) / max(int(u["simulated_cost_inr"]), 1)
        if not reasons:
            reasons.append(
                f"Lower risk-adjusted views per ₹ (est. {roi_u:.2f} views/₹ at simulated ₹{int(u['simulated_cost_inr']):,}/post) than selected creators"
            )
        rejected_alternatives.append(
            {
                "creator_id": u["creator_id"],
                "category": u["category"],
                "simulated_cost_per_post_inr": int(u["simulated_cost_inr"]),
                "predicted_views_central": float(u["predicted_views_central"]),
                "relevance_score": float(u["relevance_score"]),
                "audit_status": u["audit_status"],
                "rejection_reason": "; ".join(reasons),
            }
        )

    return {
        "status": "optimal" if status == pywraplp.Solver.OPTIMAL else "feasible",
        "budget_inr": budget,
        "total_spent_inr": int(total_spent),
        "unused_budget_inr": int(budget - total_spent),
        "budget_utilization_pct": round((total_spent / max(budget, 1)) * 100.0, 2),
        "expected_views_low": round(total_v_low, 1),
        "expected_views_central": round(total_v_central, 1),
        "expected_views_high": round(total_v_high, 1),
        "expected_likes": round(total_likes, 1),
        "allocations": allocations,
        "rejected_alternatives": rejected_alternatives,
    }


def compute_most_followed_baseline(
    candidates: List[Dict[str, Any]],
    budget_inr: int,
    max_posts_per_creator: int = 3,
    excluded_creators: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Baseline strategy: Greedily allocate budget to the most-followed creators
    using the exact same budget, simulated prices, and max posts per creator.
    """
    excluded = set(excluded_creators or [])
    pool = [c for c in candidates if c["creator_id"] not in excluded]
    pool.sort(key=lambda c: float(c.get("followers_or_subscribers", 0)), reverse=True)

    remaining = int(budget_inr)
    allocs = []
    total_v = 0.0
    total_l = 0.0
    for c in pool:
        cost = int(c["simulated_cost_inr"])
        if cost > remaining:
            continue
        # Buy 1 post per top-followed creator first (classic naive strategy), up to max_posts_per_creator
        posts = min(1, max_posts_per_creator, remaining // cost)
        if posts <= 0:
            continue
        spend = posts * cost
        remaining -= spend
        eff = sum(DIMINISHING_MULTIPLIERS[:posts])
        v = float(c["predicted_views_central"]) * eff
        l = float(c["predicted_likes"]) * eff
        total_v += v
        total_l += l
        allocs.append(
            {
                "creator_id": c["creator_id"],
                "category": c["category"],
                "posts_allocated": posts,
                "total_budget_inr": spend,
                "expected_views_central": round(v, 1),
                "expected_likes": round(l, 1),
            }
        )

    spent = int(budget_inr) - remaining
    return {
        "strategy": "most_followed_creators",
        "budget_inr": int(budget_inr),
        "total_spent_inr": spent,
        "unused_budget_inr": remaining,
        "num_creators": len(allocs),
        "expected_views_central": round(total_v, 1),
        "expected_likes": round(total_l, 1),
        "allocations": allocs,
    }
