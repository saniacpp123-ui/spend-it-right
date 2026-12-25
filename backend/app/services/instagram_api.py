"""
Optional Instagram Graph API Adapter (Part 3B).

Only accesses metrics permitted by an authenticated Instagram Professional
account with granted insights permissions (instagram_basic, instagram_manage_insights).
Never scrapes public Instagram pages or assumes access to private third-party insights.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


class InstagramGraphAPIAdapter:
    def __init__(self, access_token: Optional[str] = None, ig_user_id: Optional[str] = None) -> None:
        self.access_token = (access_token or os.getenv("INSTAGRAM_ACCESS_TOKEN", "")).strip()
        self.ig_user_id = (ig_user_id or os.getenv("INSTAGRAM_IG_USER_ID", "")).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.access_token and self.ig_user_id)

    def fetch_authorized_media(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Fetch recent media metrics for the authenticated Professional account only."""
        if not self.is_configured:
            raise RuntimeError(
                "Instagram Graph API is optional and not configured. "
                "Set INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_IG_USER_ID for an authorized Professional account."
            )
        url = f"{GRAPH_API_BASE}/{self.ig_user_id}/media"
        params = {
            "fields": "id,caption,media_type,timestamp,like_count,comments_count",
            "limit": min(limit, 50),
            "access_token": self.access_token,
        }
        observed_at = datetime.now(timezone.utc).isoformat()
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        results = []
        for item in data.get("data", []):
            results.append(
                {
                    "post_id": item.get("id"),
                    "creator_id": self.ig_user_id,
                    "platform": "instagram",
                    "published_at": item.get("timestamp"),
                    "title": (item.get("caption") or "")[:120],
                    "description": item.get("caption") or "",
                    "likes": item.get("like_count"),
                    "comments": item.get("comments_count"),
                    "observed_at": observed_at,
                    "data_source": "instagram_graph_api",
                }
            )
        return results
