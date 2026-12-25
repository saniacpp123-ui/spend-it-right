"""
Versioned REST API v1 for Spend It Right (Part 10).
All 13 required endpoints + campaign history listing, strict Pydantic validation,
consistent error handling, and zero secret/internal-path exposure.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.agents.campaign_auditor import run_campaign_auditor
from app.agents.influencer_intel import run_influencer_intel
from app.agents.trend_scout import run_trend_scout
from app.database.models import (
    AgentResult,
    Campaign,
    CampaignConstraint,
    CampaignRecommendation,
    CreatorAllocation,
    ManagerFeedback,
)
from app.database.session import db_backend_mode, get_db
from app.ml.predict import ModelArtifactError, get_intel_model
from app.schemas.api_schemas import (
    AuditRequest,
    CampaignFeedbackRequest,
    CampaignParseRequest,
    CampaignPlanRequest,
    CampaignReplanRequest,
    PredictionRequest,
)
from app.services.app_state import runtime
from app.services.instagram_api import InstagramGraphAPIAdapter
from app.services.llm_service import get_llm_service
from app.services.youtube_api import YouTubeDataAPIClient

router = APIRouter(prefix="/api/v1", tags=["Spend It Right v1"])


def _ensure_ready() -> None:
    runtime.initialize()
    if runtime.model_error or runtime.orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Trained ML model artifacts are unavailable. Predictions cannot be generated.",
        )


def _format_plan_response(campaign_id: str, version: int, state: Dict[str, Any]) -> Dict[str, Any]:
    opt = state["optimization"]
    return {
        "campaign_id": campaign_id,
        "version": version,
        "approval_status": state.get("approval_status", "draft"),
        "parsed_goal": state["parsed_goal"],
        "budget_inr": state["budget_inr"],
        "objective": state["objective"],
        "max_posts_per_creator": state.get("max_posts_per_creator", 3),
        "excluded_creators": state.get("excluded_creators", []),
        "executive_summary": state["executive_summary"],
        "recommendation": opt,
        "baseline_comparison": state["baseline_comparison"],
        "explanations": state["explanations"],
        "intelligence": {
            "trend_scout": state.get("trends", []),
            "agent_disagreements": state.get("disagreements", []),
            "candidates_evaluated": len(state.get("candidates", [])),
            "flagged_creators_count": sum(
                1 for c in state.get("candidates", []) if c.get("audit_status") == "Review required"
            ),
            "top_candidates_preview": [
                {
                    "creator_id": c["creator_id"],
                    "category": c["category"],
                    "simulated_cost_inr": c["simulated_cost_inr"],
                    "predicted_views_low": c["predicted_views_low"],
                    "predicted_views_central": c["predicted_views_central"],
                    "predicted_views_high": c["predicted_views_high"],
                    "predicted_likes": c["predicted_likes"],
                    "relevance_score": c["relevance_score"],
                    "audit_status": c["audit_status"],
                    "confidence_level": c["confidence_level"],
                    "vs_recent_baseline_pct": c["vs_recent_baseline_pct"],
                }
                for c in sorted(
                    state.get("candidates", []),
                    key=lambda x: x["predicted_views_central"] * x["relevance_score"] * x["trust_multiplier"],
                    reverse=True,
                )[:15]
            ],
        },
        "execution_trace": state.get("execution_trace", []),
        "pricing_disclaimer": "All creator sponsorship rates (simulated_cost_inr) are simulated for planning and clearly labelled.",
    }


def _persist_plan(
    db: Session,
    campaign_id: str,
    version: int,
    state: Dict[str, Any],
    is_new: bool,
) -> None:
    goal = state["parsed_goal"]
    opt = state["optimization"]
    payload = _format_plan_response(campaign_id, version, state)

    if is_new:
        db.add(
            Campaign(
                campaign_id=campaign_id,
                raw_brief=state["campaign_brief"],
                product=goal["product"],
                target_audience=goal["target_audience"],
                objective=state["objective"],
                budget_inr=int(state["budget_inr"]),
                approval_status=state.get("approval_status", "draft"),
            )
        )
        db.add(
            CampaignConstraint(
                campaign_id=campaign_id,
                max_posts_per_creator=int(state.get("max_posts_per_creator", 3)),
                excluded_creators=state.get("excluded_creators", []),
                restrictions=goal.get("restrictions", []),
                keywords=goal.get("keywords", []),
            )
        )
        db.add(
            AgentResult(
                campaign_id=campaign_id,
                agent_name="trend_scout",
                payload_json={"topics": state.get("trends", [])},
            )
        )
        db.add(
            AgentResult(
                campaign_id=campaign_id,
                agent_name="decision_reconciliation",
                payload_json={"disagreements": state.get("disagreements", [])},
            )
        )
    else:
        camp = db.query(Campaign).filter_by(campaign_id=campaign_id).first()
        if camp:
            camp.budget_inr = int(state["budget_inr"])
            camp.objective = state["objective"]
            camp.approval_status = state.get("approval_status", "draft")
        cons = db.query(CampaignConstraint).filter_by(campaign_id=campaign_id).first()
        if cons:
            cons.max_posts_per_creator = int(state.get("max_posts_per_creator", 3))
            cons.excluded_creators = state.get("excluded_creators", [])

    db.add(
        CampaignRecommendation(
            campaign_id=campaign_id,
            version=version,
            total_spent_inr=int(opt["total_spent_inr"]),
            unused_budget_inr=int(opt["unused_budget_inr"]),
            expected_views_low=float(opt["expected_views_low"]),
            expected_views_central=float(opt["expected_views_central"]),
            expected_views_high=float(opt["expected_views_high"]),
            expected_likes=float(opt["expected_likes"]),
            executive_summary=state["executive_summary"],
            full_plan_json=payload,
        )
    )
    for alloc in opt.get("allocations", []):
        db.add(
            CreatorAllocation(
                campaign_id=campaign_id,
                recommendation_version=version,
                creator_id=alloc["creator_id"],
                posts_allocated=int(alloc["posts_allocated"]),
                simulated_cost_per_post_inr=int(alloc["simulated_cost_per_post_inr"]),
                total_budget_inr=int(alloc["total_budget_inr"]),
                expected_views_central=float(alloc["expected_views_central"]),
                expected_likes=float(alloc["expected_likes"]),
                audit_status=alloc["audit_status"],
                relevance_score=float(alloc["relevance_score"]),
            )
        )
    db.commit()


@router.get("/health")
def health_check() -> Dict[str, Any]:
    runtime.initialize()
    llm = get_llm_service()
    return {
        "status": "healthy" if runtime.model_error is None else "degraded",
        "service": "spend-it-right-api",
        "version": "1.0.0",
        "database_mode": db_backend_mode,
        "ml_model_loaded": runtime.model_error is None,
        "llm_provider": llm.active_provider_info(),
        "creators_loaded": int(len(runtime.creators_df)) if runtime.creators_df is not None else 0,
    }


@router.get("/creators")
def list_creators(
    category: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    runtime.initialize()
    df = runtime.creators_df.copy()
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    df = df.sort_values("pre_cutoff_median_views", ascending=False).head(limit)
    items = []
    for _, r in df.iterrows():
        items.append(
            {
                "creator_id": str(r["creator_id"]),
                "platform": str(r["platform"]),
                "category": str(r["category"]),
                "followers_or_subscribers": int(r["followers_or_subscribers"]),
                "subscribers_snapshot_date": str(r["subscribers_snapshot_date"]),
                "pre_cutoff_posts": int(r["pre_cutoff_posts"]),
                "pre_cutoff_median_views": round(float(r["pre_cutoff_median_views"]), 1),
                "simulated_cost_inr": int(r["simulated_cost_inr"]),
                "is_cost_simulated": True,
                "data_source": str(r["data_source"]),
            }
        )
    return {
        "total_available": int(len(runtime.creators_df)),
        "returned": len(items),
        "anonymized": True,
        "creators": items,
    }


@router.post("/campaigns/parse")
def parse_campaign(req: CampaignParseRequest) -> Dict[str, Any]:
    llm = get_llm_service()
    parsed = llm.parse_campaign_goal(req.brief)
    return parsed.model_dump()


@router.post("/campaigns/plan")
def create_campaign_plan(req: CampaignPlanRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    _ensure_ready()
    campaign_id = f"cmp_{uuid.uuid4().hex[:10]}"
    initial_state: Dict[str, Any] = {
        "campaign_brief": req.brief,
        "mode": "full_plan",
        "max_posts_per_creator": req.max_posts_per_creator,
        "excluded_creators": list(req.excluded_creators),
        "execution_trace": [],
        "approval_status": "draft",
    }
    if req.budget_inr is not None:
        initial_state["budget_inr"] = int(req.budget_inr)
    if req.objective is not None:
        initial_state["objective"] = req.objective

    result_state = runtime.orchestrator.run_plan(initial_state)
    runtime.campaign_state_cache[campaign_id] = {"version": 1, "state": result_state}
    _persist_plan(db, campaign_id, 1, result_state, is_new=True)
    return _format_plan_response(campaign_id, 1, result_state)


@router.get("/campaigns")
def list_campaigns(db: Session = Depends(get_db)) -> Dict[str, Any]:
    runtime.initialize()
    camps = db.query(Campaign).order_by(Campaign.updated_at.desc()).limit(25).all()
    return {
        "campaigns": [
            {
                "campaign_id": c.campaign_id,
                "product": c.product,
                "target_audience": c.target_audience,
                "objective": c.objective,
                "budget_inr": c.budget_inr,
                "approval_status": c.approval_status,
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in camps
        ]
    }


@router.get("/campaigns/{campaign_id}")
def get_campaign(campaign_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    runtime.initialize()
    rec = (
        db.query(CampaignRecommendation)
        .filter_by(campaign_id=campaign_id)
        .order_by(CampaignRecommendation.version.desc())
        .first()
    )
    if not rec:
        raise HTTPException(status_code=404, detail=f"Campaign '{campaign_id}' not found.")
    feedback_rows = (
        db.query(ManagerFeedback)
        .filter_by(campaign_id=campaign_id)
        .order_by(ManagerFeedback.created_at.asc())
        .all()
    )
    payload = dict(rec.full_plan_json)
    payload["feedback_history"] = [
        {
            "feedback": f.feedback_text,
            "action": f.parsed_action,
            "response": f.response_summary,
            "created_at": f.created_at.isoformat() if f.created_at else None,
        }
        for f in feedback_rows
    ]
    return payload


def _load_or_rebuild_state(campaign_id: str, db: Session) -> tuple[int, Dict[str, Any]]:
    cached = runtime.campaign_state_cache.get(campaign_id)
    if cached:
        return int(cached["version"]), dict(cached["state"])
    camp = db.query(Campaign).filter_by(campaign_id=campaign_id).first()
    if not camp:
        raise HTTPException(status_code=404, detail=f"Campaign '{campaign_id}' not found.")
    cons = db.query(CampaignConstraint).filter_by(campaign_id=campaign_id).first()
    rec = (
        db.query(CampaignRecommendation)
        .filter_by(campaign_id=campaign_id)
        .order_by(CampaignRecommendation.version.desc())
        .first()
    )
    version = rec.version if rec else 1
    rebuilt = runtime.orchestrator.run_plan(
        {
            "campaign_brief": camp.raw_brief,
            "mode": "full_plan",
            "budget_inr": camp.budget_inr,
            "objective": camp.objective,
            "max_posts_per_creator": cons.max_posts_per_creator if cons else 3,
            "excluded_creators": list(cons.excluded_creators) if cons else [],
            "approval_status": camp.approval_status,
            "execution_trace": [],
        }
    )
    runtime.campaign_state_cache[campaign_id] = {"version": version, "state": rebuilt}
    return version, rebuilt


@router.post("/campaigns/{campaign_id}/replan")
def replan_campaign(
    campaign_id: str,
    req: CampaignReplanRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    _ensure_ready()
    version, state = _load_or_rebuild_state(campaign_id, db)

    if req.approve is True:
        state["approval_status"] = "approved"
        new_version = version + 1
        runtime.campaign_state_cache[campaign_id] = {"version": new_version, "state": state}
        _persist_plan(db, campaign_id, new_version, state, is_new=False)
        return _format_plan_response(campaign_id, new_version, state)

    mode = "budget_only"
    if req.budget_inr is not None:
        state["budget_inr"] = int(req.budget_inr)
    if req.objective is not None and req.objective != state.get("objective"):
        state["objective"] = req.objective
        mode = "objective_change"
    if req.max_posts_per_creator is not None:
        state["max_posts_per_creator"] = int(req.max_posts_per_creator)
    if req.excluded_creators is not None:
        state["excluded_creators"] = list(dict.fromkeys(req.excluded_creators))
        if mode == "budget_only":
            mode = "exclude_creator"

    state["mode"] = mode
    state["approval_status"] = "draft"
    state["execution_trace"] = []

    updated_state = runtime.orchestrator.run_plan(state)
    new_version = version + 1
    runtime.campaign_state_cache[campaign_id] = {"version": new_version, "state": updated_state}
    _persist_plan(db, campaign_id, new_version, updated_state, is_new=False)
    return _format_plan_response(campaign_id, new_version, updated_state)


@router.post("/campaigns/{campaign_id}/feedback")
def apply_manager_feedback(
    campaign_id: str,
    req: CampaignFeedbackRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    _ensure_ready()
    version, state = _load_or_rebuild_state(campaign_id, db)
    llm = get_llm_service()
    parsed = llm.parse_manager_feedback(req.feedback)

    assistant_reply = parsed.summary
    plan_changed = False

    if parsed.action_type == "approve":
        state["approval_status"] = "approved"
        plan_changed = True
        assistant_reply = (
            f"Campaign plan v{version + 1} is now approved for ₹{state['optimization']['total_spent_inr']:,} "
            f"across {len(state['optimization']['allocations'])} creators."
        )
    elif parsed.action_type == "explain_creator" and parsed.target_creator_id:
        cid = parsed.target_creator_id.upper()
        cand = next((c for c in state.get("candidates", []) if c["creator_id"] == cid), None)
        if not cand:
            assistant_reply = f"Creator {cid} was not found in the active dataset."
        else:
            sel = next((a for a in state["optimization"]["allocations"] if a["creator_id"] == cid), None)
            if sel:
                exp = state["explanations"].get(cid, {})
                assistant_reply = (
                    f"{cid} IS selected for {sel['posts_allocated']} post(s) (₹{sel['total_budget_inr']:,}). "
                    f"{exp.get('why_selected', '')} {exp.get('risks', '')}"
                )
            else:
                reasons = []
                if cid in state.get("excluded_creators", []):
                    reasons.append("explicitly excluded by manager")
                if cand["audit_status"] == "Review required":
                    reasons.append(f"audit status '{cand['audit_status']}' ({'; '.join(cand.get('anomaly_flags', []))})")
                if cand["relevance_score"] < 0.40:
                    reasons.append(f"low brand relevance ({cand['relevance_score']:.2f}) for this brief")
                roi = cand["predicted_views_central"] / max(cand["simulated_cost_inr"], 1)
                reasons.append(
                    f"predicted {int(cand['predicted_views_central']):,} views/post at simulated ₹{cand['simulated_cost_inr']:,} "
                    f"({roi:.2f} views/₹), which ranked below selected creators under current constraints"
                )
                assistant_reply = f"{cid} ({cand['category']}) was NOT selected because: " + "; ".join(reasons) + "."
    else:
        mode = "budget_only"
        if parsed.new_budget_inr is not None:
            state["budget_inr"] = int(parsed.new_budget_inr)
            plan_changed = True
        if parsed.new_objective:
            state["objective"] = parsed.new_objective
            mode = "objective_change"
            plan_changed = True
        if parsed.exclude_creator_ids:
            excl = list(dict.fromkeys(state.get("excluded_creators", []) + parsed.exclude_creator_ids))
            state["excluded_creators"] = excl
            if mode == "budget_only":
                mode = "exclude_creator"
            plan_changed = True

        if plan_changed or parsed.requires_auditor_rerun:
            state["mode"] = "full_plan" if parsed.requires_auditor_rerun else mode
            state["approval_status"] = "draft"
            state["execution_trace"] = []
            state = runtime.orchestrator.run_plan(state)
            plan_changed = True
            opt = state["optimization"]
            assistant_reply = (
                f"{parsed.summary} Updated allocation: ₹{opt['total_spent_inr']:,} across "
                f"{len(opt['allocations'])} creators, expected {int(opt['expected_views_central']):,} views "
                f"(80% range {int(opt['expected_views_low']):,}–{int(opt['expected_views_high']):,})."
            )

    new_version = version + 1 if plan_changed else version
    if plan_changed:
        runtime.campaign_state_cache[campaign_id] = {"version": new_version, "state": state}
        _persist_plan(db, campaign_id, new_version, state, is_new=False)

    db.add(
        ManagerFeedback(
            campaign_id=campaign_id,
            feedback_text=req.feedback,
            parsed_action=parsed.action_type,
            response_summary=assistant_reply,
        )
    )
    db.commit()

    resp = _format_plan_response(campaign_id, new_version, state)
    resp["feedback_result"] = {
        "parsed_action": parsed.action_type,
        "plan_updated": plan_changed,
        "ml_retrained": False,
        "assistant_reply": assistant_reply,
    }
    return resp


@router.post("/predictions")
def run_predictions(req: PredictionRequest) -> Dict[str, Any]:
    _ensure_ready()
    df = runtime.creators_df
    if req.creator_ids:
        df = df[df["creator_id"].isin(req.creator_ids)]
        if df.empty:
            raise HTTPException(status_code=404, detail="No matching creators found.")
    preds = run_influencer_intel(runtime.posts_df, df, campaign_topic_text=req.campaign_topic)
    return {
        "model_version": get_intel_model().metadata["model_version"],
        "count": len(preds),
        "predictions": list(preds.values()),
    }


@router.get("/trends")
def get_trends(
    keywords: Optional[str] = Query(None, description="Comma-separated campaign keywords"),
    top_k: int = Query(12, ge=3, le=30),
) -> Dict[str, Any]:
    runtime.initialize()
    kw_list = [k.strip() for k in keywords.split(",") if k.strip()] if keywords else None
    topics = run_trend_scout(runtime.posts_df, campaign_keywords=kw_list, top_k=top_k)
    return {
        "data_derived": True,
        "planning_cutoff_date": "2019-04-01",
        "count": len(topics),
        "trends": topics,
    }


@router.post("/audit")
def run_audit(req: AuditRequest) -> Dict[str, Any]:
    runtime.initialize()
    df = runtime.creators_df
    if req.creator_ids:
        df = df[df["creator_id"].isin(req.creator_ids)]
        if df.empty:
            raise HTTPException(status_code=404, detail="No matching creators found.")
    res = run_campaign_auditor(
        runtime.posts_df, df, campaign_brief=req.campaign_brief, target_keywords=req.keywords
    )
    return {
        "count": len(res),
        "disclaimer": "Audit flags indicate statistical engagement anomalies or topical mismatch requiring human review, never proof of fraud.",
        "results": list(res.values()),
    }


@router.get("/models/status")
def get_models_status() -> Dict[str, Any]:
    runtime.initialize()
    if runtime.model_error:
        return {"loaded": False, "error": "Trained ML model artifacts unavailable."}
    meta = get_intel_model().metadata
    return {
        "loaded": True,
        "model_version": meta["model_version"],
        "selected_model": meta["selected_model"],
        "secondary_model": meta["secondary_model"],
        "trained_at": meta["trained_at"],
        "dataset_version": meta["dataset_version"],
        "train_split": meta["train_split"],
        "test_split": meta["test_split"],
        "num_train_rows": meta["num_train_rows"],
        "num_test_rows": meta["num_test_rows"],
        "num_features": meta["num_features"],
        "leakage_audit": meta["leakage_audit"],
        "llm_service": get_llm_service().active_provider_info(),
    }


@router.get("/models/metrics")
def get_models_metrics() -> Dict[str, Any]:
    runtime.initialize()
    if not runtime.evaluation_results:
        raise HTTPException(status_code=404, detail="Evaluation metrics not found.")
    return runtime.evaluation_results


@router.get("/data/sources")
def get_data_sources() -> Dict[str, Any]:
    runtime.initialize()
    yt = YouTubeDataAPIClient()
    ig = InstagramGraphAPIAdapter()
    return {
        "primary_dataset": runtime.dataset_summary,
        "official_api_integrations": {
            "youtube_data_api_v3": {
                "configured": yt.is_configured,
                "endpoints": ["GET /youtube/v3/videos", "GET /youtube/v3/channels"],
                "quota_aware": True,
                "batch_size": 50,
            },
            "instagram_graph_api": {
                "configured": ig.is_configured,
                "optional": True,
                "scope": "Authenticated Instagram Professional accounts with granted insights permissions only",
            },
        },
    }
