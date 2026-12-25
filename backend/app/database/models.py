"""
SQLAlchemy ORM Models (Part 11) — 10 Tables for PostgreSQL (with SQLite local fallback).
"""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Creator(Base):
    __tablename__ = "creators"

    creator_id = Column(String(32), primary_key=True)
    platform = Column(String(32), nullable=False, default="youtube")
    category = Column(String(64), nullable=False)
    followers_or_subscribers = Column(Float, nullable=True)
    subscribers_snapshot_date = Column(String(32), nullable=True)
    channel_created_at = Column(String(64), nullable=True)
    simulated_cost_inr = Column(Integer, nullable=False)
    is_cost_simulated = Column(Boolean, nullable=False, default=True)
    data_source = Column(String(128), nullable=False)
    retrieved_at = Column(DateTime, default=utcnow)


class Post(Base):
    __tablename__ = "posts"

    post_id = Column(String(64), primary_key=True)
    creator_id = Column(String(32), ForeignKey("creators.creator_id"), nullable=False, index=True)
    platform = Column(String(32), nullable=False, default="youtube")
    published_at = Column(DateTime, nullable=False, index=True)
    title = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    category = Column(String(64), nullable=True)
    views = Column(Float, nullable=False)
    likes = Column(Float, nullable=True)
    comments = Column(Float, nullable=True)
    duration = Column(Float, nullable=True)
    observed_at = Column(DateTime, nullable=True)
    data_source = Column(String(128), nullable=False)


class Campaign(Base):
    __tablename__ = "campaigns"

    campaign_id = Column(String(64), primary_key=True)
    raw_brief = Column(Text, nullable=False)
    product = Column(String(256), nullable=False)
    target_audience = Column(String(256), nullable=False)
    objective = Column(String(32), nullable=False, default="balanced")
    budget_inr = Column(Integer, nullable=False)
    approval_status = Column(String(32), nullable=False, default="draft")
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class CampaignConstraint(Base):
    __tablename__ = "campaign_constraints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=False, index=True)
    max_posts_per_creator = Column(Integer, nullable=False, default=3)
    excluded_creators = Column(JSON, nullable=False, default=list)
    restrictions = Column(JSON, nullable=False, default=list)
    keywords = Column(JSON, nullable=False, default=list)


class CampaignRecommendation(Base):
    __tablename__ = "campaign_recommendations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=False, index=True)
    version = Column(Integer, nullable=False, default=1)
    total_spent_inr = Column(Integer, nullable=False)
    unused_budget_inr = Column(Integer, nullable=False)
    expected_views_low = Column(Float, nullable=False)
    expected_views_central = Column(Float, nullable=False)
    expected_views_high = Column(Float, nullable=False)
    expected_likes = Column(Float, nullable=False)
    executive_summary = Column(Text, nullable=False)
    full_plan_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class CreatorAllocation(Base):
    __tablename__ = "creator_allocations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=False, index=True)
    recommendation_version = Column(Integer, nullable=False, default=1)
    creator_id = Column(String(32), nullable=False)
    posts_allocated = Column(Integer, nullable=False)
    simulated_cost_per_post_inr = Column(Integer, nullable=False)
    total_budget_inr = Column(Integer, nullable=False)
    expected_views_central = Column(Float, nullable=False)
    expected_likes = Column(Float, nullable=False)
    audit_status = Column(String(64), nullable=False)
    relevance_score = Column(Float, nullable=False)


class AgentResult(Base):
    __tablename__ = "agent_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=False, index=True)
    agent_name = Column(String(64), nullable=False)
    payload_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class ManagerFeedback(Base):
    __tablename__ = "manager_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=False, index=True)
    feedback_text = Column(Text, nullable=False)
    parsed_action = Column(String(64), nullable=False)
    response_summary = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class DataSourceRecord(Base):
    __tablename__ = "data_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), nullable=False, unique=True)
    source_type = Column(String(64), nullable=False)
    license = Column(String(128), nullable=False)
    record_count = Column(Integer, nullable=False)
    metadata_json = Column(JSON, nullable=False)
    updated_at = Column(DateTime, default=utcnow)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    version = Column(String(64), primary_key=True)
    algorithm = Column(String(64), nullable=False)
    dataset_version = Column(String(64), nullable=False)
    metrics_json = Column(JSON, nullable=False)
    trained_at = Column(String(64), nullable=False)
