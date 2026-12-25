"""
Strict Pydantic Request/Response Schemas for Spend It Right REST API v1.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CampaignParseRequest(BaseModel):
    brief: str = Field(..., min_length=5, max_length=2000, description="Natural-language campaign goal")


class CampaignPlanRequest(BaseModel):
    brief: str = Field(..., min_length=5, max_length=2000)
    budget_inr: Optional[int] = Field(None, ge=25_000, le=50_000_000)
    objective: Optional[str] = Field(None, pattern="^(reach|engagement|balanced)$")
    max_posts_per_creator: int = Field(3, ge=1, le=4)
    excluded_creators: List[str] = Field(default_factory=list)


class CampaignReplanRequest(BaseModel):
    budget_inr: Optional[int] = Field(None, ge=25_000, le=50_000_000)
    objective: Optional[str] = Field(None, pattern="^(reach|engagement|balanced)$")
    max_posts_per_creator: Optional[int] = Field(None, ge=1, le=4)
    excluded_creators: Optional[List[str]] = None
    approve: Optional[bool] = None


class CampaignFeedbackRequest(BaseModel):
    feedback: str = Field(..., min_length=2, max_length=1000)


class PredictionRequest(BaseModel):
    creator_ids: Optional[List[str]] = None
    campaign_topic: str = ""


class AuditRequest(BaseModel):
    campaign_brief: str = Field(..., min_length=5)
    keywords: List[str] = Field(default_factory=list)
    creator_ids: Optional[List[str]] = None
