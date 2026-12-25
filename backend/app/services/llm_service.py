"""
Free LLM Provider Abstraction for Spend It Right.

Architecture:
  LLMService
    ├── GeminiProvider       (Google AI Studio free tier, e.g., gemini-2.5-flash-lite / gemini-3.5-flash-lite)
    ├── OpenRouterProvider   (OpenRouter :free models, e.g., nvidia/nemotron-3-ultra:free, openrouter/free)
    ├── GroqProvider         (Groq free tier, e.g., qwen/qwen3.8-27b)
    └── LocalFallbackProvider (Deterministic rule-based NLP + grounded template explainer; 0 cost, 0 invented numbers)

STRICT RULES:
1. Never hardcode provider-specific model IDs in business logic (configured via env vars).
2. Never expose API keys in logs or API responses.
3. Never silently switch to paid models — all fallbacks remain strictly free.
4. NEVER use the LLM to invent views, likes, comments, prices, or evaluation metrics.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger("spend_it_right.llm")


class ParsedCampaignGoal(BaseModel):
    product: str = Field(..., description="Product or service being promoted")
    target_audience: str = Field(..., description="Primary target audience")
    objective: str = Field("balanced", description="One of: reach, engagement, balanced")
    budget_inr: int = Field(1_000_000, ge=25_000, description="Campaign budget in INR")
    keywords: List[str] = Field(default_factory=list, description="Topical keywords for relevance and trend matching")
    restrictions: List[str] = Field(default_factory=list, description="Brand safety or category restrictions")
    clarification_needed: Optional[str] = Field(None, description="Only set if missing info would materially change the plan")
    extraction_provider: str = Field("local_fallback")


class ParsedManagerFeedback(BaseModel):
    action_type: str = Field(
        ...,
        description="One of: budget_change, objective_change, exclude_creator, explain_creator, approve, general_replan",
    )
    new_budget_inr: Optional[int] = None
    new_objective: Optional[str] = None
    exclude_creator_ids: List[str] = Field(default_factory=list)
    target_creator_id: Optional[str] = None
    summary: str = ""
    requires_ml_rerun: bool = False
    requires_auditor_rerun: bool = False
    extraction_provider: str = Field("local_fallback")


class BaseLLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        pass

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
        pass


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def complete_json(self, system_prompt: str, user_prompt: str, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
        if not self.is_configured():
            return None
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        return self._post_with_retry(url, headers={"x-goog-api-key": self.api_key}, payload=payload, timeout=timeout)

    def _post_with_retry(self, url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Optional[Dict[str, Any]]:
        for attempt in range(3):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        time.sleep(0.5 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return json.loads(text)
            except Exception as exc:
                logger.warning("GeminiProvider attempt %d failed: %s", attempt + 1, type(exc).__name__)
                time.sleep(0.3 * (attempt + 1))
        return None


class OpenRouterProvider(BaseLLMProvider):
    name = "openrouter"

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        # Free-only default model (never silently switches to paid)
        model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
        if model != "openrouter/free" and not model.endswith(":free") and os.getenv("ALLOW_PAID_LLM", "false").lower() != "true":
            logger.warning("Configured OpenRouter model '%s' is not marked :free; enforcing openrouter/free.", model)
            model = "openrouter/free"
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def complete_json(self, system_prompt: str, user_prompt: str, timeout: float = 20.0) -> Optional[Dict[str, Any]]:
        if not self.is_configured():
            return None
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://spend-it-right.encode2027.app",
            "X-Title": "Spend It Right",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt + "\nReturn ONLY valid JSON."},
                {"role": "user", "content": user_prompt},
            ],
        }
        for attempt in range(3):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        time.sleep(0.6 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    return _extract_json_block(content)
            except Exception as exc:
                logger.warning("OpenRouterProvider attempt %d failed: %s", attempt + 1, type(exc).__name__)
                time.sleep(0.3 * (attempt + 1))
        return None


class GroqProvider(BaseLLMProvider):
    name = "groq"

    def __init__(self) -> None:
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def complete_json(self, system_prompt: str, user_prompt: str, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
        if not self.is_configured():
            return None
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt + "\nReturn ONLY valid JSON."},
                {"role": "user", "content": user_prompt},
            ],
        }
        for attempt in range(3):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        time.sleep(0.5 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    return _extract_json_block(content)
            except Exception as exc:
                logger.warning("GroqProvider attempt %d failed: %s", attempt + 1, type(exc).__name__)
                time.sleep(0.3 * (attempt + 1))
        return None


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    return None


def _parse_inr_budget(text: str) -> Optional[int]:
    """Parse Indian & standard budget formats: '₹10 lakh', '6L', '₹10,00,000', '800000'."""
    t = text.lower().replace(",", "")
    m_lakh = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l\b)", t)
    if m_lakh:
        return int(round(float(m_lakh.group(1)) * 100_000))
    m_cr = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crore|crores|cr\b)", t)
    if m_cr:
        return int(round(float(m_cr.group(1)) * 10_000_000))
    m_k = re.search(r"(?:₹|rs\.?|inr)\s*(\d+(?:\.\d+)?)\s*k\b", t)
    if m_k:
        return int(round(float(m_k.group(1)) * 1_000))
    m_num = re.search(r"(?:₹|rs\.?|inr)\s*(\d{5,9})", t)
    if m_num:
        return int(m_num.group(1))
    m_plain = re.search(r"\b(\d{6,9})\b", t)
    if m_plain:
        return int(m_plain.group(1))
    return None


class LocalFallbackProvider:
    """
    Zero-cost deterministic structured parser and grounded explainer.
    Always available even when no external LLM API keys are configured.
    """
    name = "local_fallback"

    def parse_campaign_goal(self, brief: str) -> ParsedCampaignGoal:
        lower = brief.lower()
        budget = _parse_inr_budget(brief) or 1_000_000

        # Objective detection
        has_reach = any(w in lower for w in ["reach", "awareness", "views", "eyeballs", "impressions", "visibility"])
        has_eng = any(w in lower for w in ["engagement", "likes", "community", "interaction", "comments", "conversion"])
        if has_reach and has_eng:
            objective = "balanced"
        elif has_eng:
            objective = "engagement"
        elif has_reach:
            objective = "reach"
        else:
            objective = "balanced"

        # Product extraction
        prod_match = re.search(
            r"(?:launching|promoting|marketing|campaign for|selling)\s+(?:an?\s+)?([^.,;]+?)(?:\s+for\s+|\s+with\s+|\s+budget|\.|,|$)",
            brief,
            re.IGNORECASE,
        )
        product = prod_match.group(1).strip() if prod_match else "Consumer Product"

        # Target audience extraction
        aud_match = re.search(
            r"\bfor\s+([^.,;]+?)(?:\.|,|with\s+₹|we\s+have|budget|prioritize|$)",
            brief,
            re.IGNORECASE,
        )
        audience = aud_match.group(1).strip() if aud_match else "Young Adult Consumers"

        # Keywords extraction
        domain_terms = [
            "skincare", "sunscreen", "organic", "beauty", "makeup", "fashion", "style",
            "college", "student", "tech", "gadget", "fitness", "wellness", "food", "recipe",
            "travel", "gaming", "music", "education", "review", "tutorial", "routine", "haul",
        ]
        keywords = [w for w in domain_terms if w in lower]
        if not keywords:
            words = re.findall(r"[a-z]{4,}", lower)
            stop = {"launching", "product", "have", "lakh", "budget", "prioritize", "want", "with", "that", "this", "campaign", "creators"}
            keywords = list(dict.fromkeys([w for w in words if w not in stop]))[:6]

        restrictions = []
        if "no politics" in lower or "avoid politics" in lower or "brand safe" in lower:
            restrictions.append("Exclude News & Politics channels")
        if "avoid" in lower or "no " in lower:
            avoid_m = re.search(r"(?:avoid|exclude|no)\s+([a-z\s]{3,30})", lower)
            if avoid_m:
                restrictions.append(f"Avoid {avoid_m.group(1).strip()}")
        if not restrictions:
            restrictions.append("Cap allocation to creators flagged 'Review required' at <=20% of budget")

        return ParsedCampaignGoal(
            product=product,
            target_audience=audience,
            objective=objective,
            budget_inr=max(25_000, budget),
            keywords=keywords,
            restrictions=restrictions,
            clarification_needed=None,
            extraction_provider=self.name,
        )

    def parse_feedback(self, feedback: str) -> ParsedManagerFeedback:
        lower = feedback.lower()
        creator_refs = re.findall(r"\bCR-\d{3}\b", feedback.upper())
        new_budget = _parse_inr_budget(feedback)

        if any(w in lower for w in ["approve", "confirm plan", "lock it", "looks good, approve"]):
            return ParsedManagerFeedback(
                action_type="approve",
                summary="Brand manager approved the current campaign plan.",
                extraction_provider=self.name,
            )

        if creator_refs and any(w in lower for w in ["why not", "why was", "explain", "tell me about", "rejected"]):
            return ParsedManagerFeedback(
                action_type="explain_creator",
                target_creator_id=creator_refs[0],
                summary=f"Explain recommendation decision for {creator_refs[0]}.",
                extraction_provider=self.name,
            )

        if creator_refs and any(w in lower for w in ["remove", "exclude", "drop", "cut", "skip", "replace", "don't use", "do not use"]):
            return ParsedManagerFeedback(
                action_type="exclude_creator",
                exclude_creator_ids=creator_refs,
                new_budget_inr=new_budget,
                summary=f"Exclude {', '.join(creator_refs)} and re-optimize budget allocation.",
                requires_ml_rerun=False,
                requires_auditor_rerun=False,
                extraction_provider=self.name,
            )

        new_obj = None
        if any(w in lower for w in ["prioritize engagement", "focus on engagement", "maximize engagement", "more engagement"]):
            new_obj = "engagement"
        elif any(w in lower for w in ["prioritize reach", "maximize reach", "more views", "focus on reach"]):
            new_obj = "reach"
        elif "balanced" in lower:
            new_obj = "balanced"

        if new_obj and not new_budget:
            return ParsedManagerFeedback(
                action_type="objective_change",
                new_objective=new_obj,
                summary=f"Switch campaign objective to '{new_obj}' and re-optimize allocation.",
                requires_ml_rerun=False,
                requires_auditor_rerun=False,
                extraction_provider=self.name,
            )

        if new_budget is not None:
            return ParsedManagerFeedback(
                action_type="budget_change",
                new_budget_inr=max(25_000, new_budget),
                new_objective=new_obj,
                summary=f"Update campaign budget to ₹{new_budget:,} and re-optimize using existing ML predictions.",
                requires_ml_rerun=False,
                requires_auditor_rerun=False,
                extraction_provider=self.name,
            )

        return ParsedManagerFeedback(
            action_type="general_replan",
            new_objective=new_obj,
            exclude_creator_ids=creator_refs,
            summary="Re-evaluate plan based on manager feedback.",
            requires_ml_rerun=False,
            requires_auditor_rerun=True,
            extraction_provider=self.name,
        )


class LLMService:
    """
    Unified LLM facade with ordered free-tier provider chain + deterministic fallback.
    """

    def __init__(self) -> None:
        preferred = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
        all_providers: Dict[str, BaseLLMProvider] = {
            "gemini": GeminiProvider(),
            "openrouter": OpenRouterProvider(),
            "groq": GroqProvider(),
        }
        order = [preferred] + [k for k in ["gemini", "openrouter", "groq"] if k != preferred]
        self.providers: List[BaseLLMProvider] = [all_providers[k] for k in order if k in all_providers]
        self.fallback = LocalFallbackProvider()

    def active_provider_info(self) -> Dict[str, Any]:
        configured = [
            {"provider": p.name, "model": getattr(p, "model", "default")}
            for p in self.providers
            if p.is_configured()
        ]
        return {
            "configured_remote_providers": configured,
            "active_provider": configured[0]["provider"] if configured else self.fallback.name,
            "active_model": configured[0]["model"] if configured else "deterministic-grounded-v1",
            "paid_fallback_blocked": os.getenv("ALLOW_PAID_LLM", "false").lower() != "true",
        }

    def parse_campaign_goal(self, brief: str) -> ParsedCampaignGoal:
        sys_prompt = (
            "You are Spend It Right's campaign intake parser. Extract structured fields from the brand manager's "
            "brief as JSON with keys: product (str), target_audience (str), objective ('reach'|'engagement'|'balanced'), "
            "budget_inr (int, default 1000000 if unstated; 1 lakh = 100000), keywords (list of 3-6 strings), "
            "restrictions (list of strings), clarification_needed (str or null). Never invent creator metrics."
        )
        for p in self.providers:
            if not p.is_configured():
                continue
            raw = p.complete_json(sys_prompt, brief)
            if raw:
                try:
                    raw["extraction_provider"] = p.name
                    return ParsedCampaignGoal(**raw)
                except Exception as exc:
                    logger.warning("Pydantic validation failed for %s: %s", p.name, exc)
        return self.fallback.parse_campaign_goal(brief)

    def parse_manager_feedback(self, feedback: str) -> ParsedManagerFeedback:
        sys_prompt = (
            "Convert a brand manager's campaign feedback into structured JSON with keys: "
            "action_type ('budget_change'|'objective_change'|'exclude_creator'|'explain_creator'|'approve'|'general_replan'), "
            "new_budget_inr (int or null, 1 lakh = 100000), new_objective ('reach'|'engagement'|'balanced' or null), "
            "exclude_creator_ids (list of strings like 'CR-001'), target_creator_id (str or null), summary (str), "
            "requires_ml_rerun (bool, false for budget/exclusion changes), requires_auditor_rerun (bool)."
        )
        for p in self.providers:
            if not p.is_configured():
                continue
            raw = p.complete_json(sys_prompt, feedback)
            if raw:
                try:
                    raw["extraction_provider"] = p.name
                    return ParsedManagerFeedback(**raw)
                except Exception as exc:
                    logger.warning("Feedback validation failed for %s: %s", p.name, exc)
        return self.fallback.parse_feedback(feedback)


_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
