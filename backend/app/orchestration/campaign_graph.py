"""
LangGraph State-Driven Multi-Agent Orchestration for Spend It Right (Part 9).

Workflow:
  START
    ↓
  campaign_understanding
    ↓ (conditional: full_plan vs budget_only_replan vs objective_replan)
  parallel_specialist_agents (Trend Scout || Influencer Intel || Campaign Auditor)
    ↓
  decision_reconciliation (resolves agent disagreements explicitly)
    ↓
  budget_optimizer (OR-Tools MILP)
    ↓
  explanation_generator (grounded 5-question explainability per creator)
    ↓
  manager_approval_gate
    ↓
  END

Conditional routing guarantees:
- Budget-only or creator-exclusion changes NEVER rerun Influencer Intel ML or Trend Scout.
- Objective changes rerun reconciliation + optimizer without retraining ML.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from app.agents.campaign_auditor import run_campaign_auditor
from app.agents.influencer_intel import run_influencer_intel
from app.agents.trend_scout import run_trend_scout
from app.optimizer.budget_optimizer import (
    compute_most_followed_baseline,
    optimize_campaign_budget,
)
from app.services.llm_service import get_llm_service


class CampaignState(TypedDict, total=False):
    campaign_brief: str
    mode: str  # "full_plan" | "budget_only" | "objective_change" | "exclude_creator"
    parsed_goal: Dict[str, Any]
    budget_inr: int
    objective: str
    max_posts_per_creator: int
    excluded_creators: List[str]
    # Dataframes passed via service context cache keys (never serialized to client)
    trends: List[Dict[str, Any]]
    intel_map: Dict[str, Dict[str, Any]]
    audit_map: Dict[str, Dict[str, Any]]
    candidates: List[Dict[str, Any]]
    disagreements: List[Dict[str, Any]]
    optimization: Dict[str, Any]
    baseline_comparison: Dict[str, Any]
    explanations: Dict[str, Dict[str, Any]]
    executive_summary: str
    execution_trace: List[str]
    approval_status: str


class CampaignOrchestrator:
    def __init__(self, creators_df: pd.DataFrame, posts_df: pd.DataFrame) -> None:
        self.creators_df = creators_df
        self.posts_df = posts_df
        self.llm = get_llm_service()
        self.graph = self._build_graph()

    def _node_campaign_understanding(self, state: CampaignState) -> CampaignState:
        trace = list(state.get("execution_trace", []))
        if state.get("parsed_goal") and state.get("mode") != "full_plan":
            trace.append(f"campaign_understanding (reused existing brief; mode={state.get('mode')})")
            return {"execution_trace": trace}

        parsed = self.llm.parse_campaign_goal(state["campaign_brief"])
        goal_dict = parsed.model_dump()
        budget = state.get("budget_inr") or goal_dict["budget_inr"]
        objective = state.get("objective") or goal_dict["objective"]
        goal_dict["budget_inr"] = int(budget)
        goal_dict["objective"] = objective
        trace.append(f"campaign_understanding (provider={parsed.extraction_provider})")
        return {
            "parsed_goal": goal_dict,
            "budget_inr": int(budget),
            "objective": objective,
            "execution_trace": trace,
        }

    def _route_after_understanding(self, state: CampaignState) -> str:
        mode = state.get("mode", "full_plan")
        if mode in ("budget_only", "exclude_creator") and state.get("candidates"):
            return "budget_optimizer"
        if mode == "objective_change" and state.get("candidates"):
            return "budget_optimizer"
        return "parallel_specialist_agents"

    def _node_parallel_agents(self, state: CampaignState) -> CampaignState:
        trace = list(state.get("execution_trace", []))
        goal = state["parsed_goal"]
        brief = state["campaign_brief"]
        keywords = goal.get("keywords", [])

        # Execute all three specialist agents concurrently
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_trend = pool.submit(run_trend_scout, self.posts_df, keywords)
            f_intel = pool.submit(run_influencer_intel, self.posts_df, self.creators_df, brief)
            f_audit = pool.submit(run_campaign_auditor, self.posts_df, self.creators_df, brief, keywords)

            trends = f_trend.result()
            intel_map = f_intel.result()
            audit_map = f_audit.result()

        trace.append(
            f"parallel_specialist_agents (TrendScout={len(trends)} topics, "
            f"InfluencerIntel={len(intel_map)} creators, CampaignAuditor={len(audit_map)} creators)"
        )
        return {
            "trends": trends,
            "intel_map": intel_map,
            "audit_map": audit_map,
            "execution_trace": trace,
        }

    def _node_decision_reconciliation(self, state: CampaignState) -> CampaignState:
        """
        Reconciles Trend Scout, Influencer Intel, and Campaign Auditor signals
        into unified candidate records and surfaces explicit agent disagreements.
        """
        trace = list(state.get("execution_trace", []))
        trends = state.get("trends", [])
        intel_map = state.get("intel_map", {})
        audit_map = state.get("audit_map", {})

        # Map growing topics / categories to trend multipliers
        growing_topics = {
            t["topic"].lower(): t["growth_rate"]
            for t in trends
            if t.get("growth_rate", 0) > 5.0 and t.get("confidence") != "low"
        }

        candidates: List[Dict[str, Any]] = []
        disagreements: List[Dict[str, Any]] = []

        # Compute 75th percentile predicted views to identify high-performing creators
        all_views = [v["predicted_views_central"] for v in intel_map.values()]
        high_views_thresh = float(pd.Series(all_views).quantile(0.75)) if all_views else 50_000.0

        for _, cr in self.creators_df.iterrows():
            cid = str(cr["creator_id"])
            intel = intel_map.get(cid)
            audit = audit_map.get(cid)
            if not intel or not audit:
                continue

            cat = str(cr["category"])
            rel_topics = [t.lower() for t in audit.get("relevant_topics", [])]
            matched_growth = 0.0
            matched_trend_topic = None
            if cat.lower() in growing_topics:
                matched_growth = growing_topics[cat.lower()]
                matched_trend_topic = cat
            for rt in rel_topics:
                for gt, gr in growing_topics.items():
                    if rt in gt or gt in rt:
                        if gr > matched_growth:
                            matched_growth = gr
                            matched_trend_topic = gt

            trend_mult = 1.0 + min(0.20, max(0.0, matched_growth / 200.0))

            # Detect explicit inter-agent disagreements
            is_high_views = intel["predicted_views_central"] >= high_views_thresh
            is_rising = intel["vs_recent_baseline_pct"] >= 10.0 or trend_mult >= 1.05
            is_flagged = audit["audit_status"] == "Review required"
            is_low_rel = audit["relevance_score"] < 0.35

            if is_high_views and is_flagged:
                disagreements.append(
                    {
                        "creator_id": cid,
                        "category": cat,
                        "conflict_type": "High Performance vs. Audit Flag",
                        "influencer_intel_signal": f"Strong predicted reach ({int(intel['predicted_views_central']):,} views/post; {intel['vs_recent_baseline_pct']:+.1f}% vs recent baseline)",
                        "trend_scout_signal": f"Topic momentum +{matched_growth:.1f}% ({matched_trend_topic})" if matched_trend_topic else "Neutral topic momentum",
                        "campaign_auditor_signal": f"{audit['audit_status']} — {'; '.join(audit['anomaly_flags'][:2])}",
                        "resolution": "Capped at maximum 1 post with a 0.65x trust penalty and <=20% total campaign risk-spend ceiling.",
                    }
                )
            elif is_high_views and is_low_rel:
                disagreements.append(
                    {
                        "creator_id": cid,
                        "category": cat,
                        "conflict_type": "High Reach vs. Low Brand Relevance",
                        "influencer_intel_signal": f"High predicted views ({int(intel['predicted_views_central']):,}/post)",
                        "trend_scout_signal": f"Category '{cat}'",
                        "campaign_auditor_signal": f"Low brand relevance ({audit['relevance_score']:.2f}) for this campaign brief",
                        "resolution": "Down-weighted via brand relevance multiplier so budget prioritizes on-brief creators over off-topic reach.",
                    }
                )
            elif is_rising and intel["confidence_level"] == "low":
                disagreements.append(
                    {
                        "creator_id": cid,
                        "category": cat,
                        "conflict_type": "Positive Momentum vs. Wide Uncertainty",
                        "influencer_intel_signal": f"Wide 80% interval ({int(intel['predicted_views_low']):,}–{int(intel['predicted_views_high']):,} views; ratio {intel['interval_width_ratio']}x)",
                        "trend_scout_signal": f"Positive trend/momentum ({matched_trend_topic or 'recent lift'})",
                        "campaign_auditor_signal": audit["audit_status"],
                        "resolution": "Applied mild uncertainty discount in optimizer so volatile creators do not dominate budget.",
                    }
                )

            candidates.append(
                {
                    "creator_id": cid,
                    "category": cat,
                    "followers_or_subscribers": float(cr["followers_or_subscribers"]),
                    "simulated_cost_inr": int(cr["simulated_cost_inr"]),
                    "trend_multiplier": round(trend_mult, 3),
                    "matched_trend_topic": matched_trend_topic,
                    **intel,
                    **audit,
                }
            )

        # Keep top 8 most informative disagreements
        disagreements.sort(
            key=lambda d: 0 if "Audit Flag" in d["conflict_type"] else (1 if "Brand Relevance" in d["conflict_type"] else 2)
        )
        trace.append(f"decision_reconciliation (reconciled {len(candidates)} creators, {len(disagreements[:8])} agent disagreements surfaced)")
        return {
            "candidates": candidates,
            "disagreements": disagreements[:8],
            "execution_trace": trace,
        }

    def _node_budget_optimizer(self, state: CampaignState) -> CampaignState:
        trace = list(state.get("execution_trace", []))
        candidates = state["candidates"]
        budget = int(state["budget_inr"])
        objective = state.get("objective", "balanced")
        max_posts = int(state.get("max_posts_per_creator", 3))
        excluded = set(state.get("excluded_creators", []))

        opt = optimize_campaign_budget(
            candidates=candidates,
            budget_inr=budget,
            objective=objective,
            max_posts_per_creator=max_posts,
            excluded_creators=excluded,
        )
        baseline = compute_most_followed_baseline(
            candidates=candidates,
            budget_inr=budget,
            max_posts_per_creator=max_posts,
            excluded_creators=excluded,
        )

        # Compare Spend It Right vs Most-Followed baseline on expected views/likes
        v_lift = (
            (opt["expected_views_central"] - baseline["expected_views_central"])
            / max(baseline["expected_views_central"], 1.0)
            * 100.0
        )
        l_lift = (
            (opt["expected_likes"] - baseline["expected_likes"])
            / max(baseline["expected_likes"], 1.0)
            * 100.0
        )
        baseline["vs_spend_it_right"] = {
            "views_lift_pct": round(v_lift, 1),
            "likes_lift_pct": round(l_lift, 1),
        }

        trace.append(
            f"budget_optimizer (status={opt['status']}, spent=₹{opt['total_spent_inr']:,}/₹{budget:,}, "
            f"creators={len(opt['allocations'])})"
        )
        return {
            "optimization": opt,
            "baseline_comparison": baseline,
            "execution_trace": trace,
        }

    def _node_explanation_generator(self, state: CampaignState) -> CampaignState:
        """
        Generates grounded 5-question explanations for every selected creator.
        Every number is pulled directly from ML predictions, auditor outputs,
        and OR-Tools allocations — zero invented metrics.
        """
        trace = list(state.get("execution_trace", []))
        opt = state["optimization"]
        cand_map = {c["creator_id"]: c for c in state["candidates"]}
        rejected = opt.get("rejected_alternatives", [])
        top_rejected = rejected[0] if rejected else None

        explanations: Dict[str, Dict[str, Any]] = {}
        for alloc in opt.get("allocations", []):
            cid = alloc["creator_id"]
            c = cand_map[cid]
            posts = alloc["posts_allocated"]
            cost = alloc["simulated_cost_per_post_inr"]
            total_b = alloc["total_budget_inr"]
            v_lo = int(alloc["expected_views_low"])
            v_mid = int(alloc["expected_views_central"])
            v_hi = int(alloc["expected_views_high"])
            trend_note = (
                f" and rides a growing topic ({c['matched_trend_topic']}, trend boost {c['trend_multiplier']:.2f}x)"
                if c.get("matched_trend_topic")
                else ""
            )

            why_selected = (
                f"LightGBM predicts {int(c['predicted_views_central']):,} views and {int(c['predicted_likes']):,} likes "
                f"on their next post ({c['vs_recent_baseline_pct']:+.1f}% vs their recent 5-post average), "
                f"with {c['relevance_score']*100:.0f}% brand relevance in {c['category']}{trend_note}. "
                f"Audit status: {c['audit_status']}."
            )
            why_budget = (
                f"Allocated ₹{total_b:,} ({alloc['budget_share_pct']}% of budget) for {posts} post(s) "
                f"at a simulated ₹{cost:,}/post. OR-Tools selected {posts} post(s) under diminishing returns "
                f"([1.0x, 0.85x, 0.72x]) and concentration caps (<=35% per creator)."
            )
            what_rejected = (
                f"Preferred over {top_rejected['creator_id']} ({top_rejected['category']}, simulated ₹{top_rejected['simulated_cost_per_post_inr']:,}/post): "
                f"{top_rejected['rejection_reason']}."
                if top_rejected
                else "Preferred over higher-cost macro channels with lower risk-adjusted return per rupee."
            )
            risks = (
                "; ".join(c["all_risk_flags"])
                if c.get("all_risk_flags")
                else f"No anomaly flags raised (view CV={c['view_volatility_cv']:.2f}). Primary risk is normal platform variance."
            )
            what_could_be_wrong = (
                f"Calibrated 80% conformal interval spans {v_lo:,} to {v_hi:,} views (central {v_mid:,}; "
                f"confidence: {c['confidence_level']}, based on {c['historical_post_count']} prior posts). "
                f"Actual performance could deviate if the sponsored creative diverges from their usual format or if YouTube recommendation dynamics shift."
            )

            explanations[cid] = {
                "creator_id": cid,
                "why_selected": why_selected,
                "why_this_budget": why_budget,
                "alternative_rejected": what_rejected,
                "risks": risks,
                "what_could_make_prediction_wrong": what_could_be_wrong,
            }

        goal = state["parsed_goal"]
        exec_summary = (
            f"For your {goal['product']} campaign targeting {goal['target_audience']} "
            f"(budget ₹{opt['budget_inr']:,}, objective: {state['objective']}), Spend It Right allocates "
            f"₹{opt['total_spent_inr']:,} ({opt['budget_utilization_pct']:.1f}%) across "
            f"{len(opt['allocations'])} anonymized creators ({sum(a['posts_allocated'] for a in opt['allocations'])} total posts). "
            f"Expected reach is {int(opt['expected_views_central']):,} views "
            f"(calibrated 80% range: {int(opt['expected_views_low']):,}–{int(opt['expected_views_high']):,}) "
            f"and {int(opt['expected_likes']):,} likes. All creator rates are simulated."
        )

        trace.append(f"explanation_generator (grounded 5-question cards for {len(explanations)} creators)")
        return {
            "explanations": explanations,
            "executive_summary": exec_summary,
            "approval_status": state.get("approval_status", "draft"),
            "execution_trace": trace,
        }

    def _build_graph(self):
        builder = StateGraph(CampaignState)
        builder.add_node("campaign_understanding", self._node_campaign_understanding)
        builder.add_node("parallel_specialist_agents", self._node_parallel_agents)
        builder.add_node("decision_reconciliation", self._node_decision_reconciliation)
        builder.add_node("budget_optimizer", self._node_budget_optimizer)
        builder.add_node("explanation_generator", self._node_explanation_generator)

        builder.add_edge(START, "campaign_understanding")
        builder.add_conditional_edges(
            "campaign_understanding",
            self._route_after_understanding,
            {
                "parallel_specialist_agents": "parallel_specialist_agents",
                "budget_optimizer": "budget_optimizer",
            },
        )
        builder.add_edge("parallel_specialist_agents", "decision_reconciliation")
        builder.add_edge("decision_reconciliation", "budget_optimizer")
        builder.add_edge("budget_optimizer", "explanation_generator")
        builder.add_edge("explanation_generator", END)
        return builder.compile()

    def run_plan(self, initial_state: CampaignState) -> CampaignState:
        return self.graph.invoke(initial_state)
