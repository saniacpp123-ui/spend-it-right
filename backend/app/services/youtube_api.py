"""
Official YouTube Data API v3 Client (Part 3B).

Implements quota-aware collection for:
  - GET /youtube/v3/videos   (batched up to 50 video IDs per 1 quota unit)
  - GET /youtube/v3/channels (batched up to 50 channel IDs per 1 quota unit)

Features: API key auth via YOUTUBE_API_KEY env var, pagination, batching,
daily quota budget guard, retry with exponential backoff, in-memory TTL cache,
and sanitized request logging (never logs API keys).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger("spend_it_right.youtube_api")
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"


class YouTubeDataAPIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        daily_quota_limit: int = 9_500,
        cache_ttl_seconds: int = 3600,
    ) -> None:
        self.api_key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
        self.daily_quota_limit = daily_quota_limit
        self.quota_used = 0
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: Dict[str, tuple[float, Any]] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if not entry:
            return None
        ts, val = entry
        if time.time() - ts <= self.cache_ttl_seconds:
            return val
        self._cache.pop(key, None)
        return None

    def _request_with_backoff(self, endpoint: str, params: Dict[str, Any], quota_cost: int = 1) -> Dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("YOUTUBE_API_KEY is not configured.")
        if self.quota_used + quota_cost > self.daily_quota_limit:
            raise RuntimeError(f"YouTube API quota guard reached ({self.quota_used}/{self.daily_quota_limit}).")

        cache_key = f"{endpoint}:{sorted(params.items())}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        full_params = {**params, "key": self.api_key}
        url = f"{YOUTUBE_API_BASE}/{endpoint}"
        for attempt in range(4):
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.get(url, params=full_params)
                    if resp.status_code in (429, 500, 503):
                        time.sleep(0.5 * (2 ** attempt))
                        continue
                    resp.raise_for_status()
                    self.quota_used += quota_cost
                    data = resp.json()
                    self._cache[cache_key] = (time.time(), data)
                    logger.info("YouTube API GET /%s ok (quota_used=%d)", endpoint, self.quota_used)
                    return data
            except httpx.HTTPError as exc:
                logger.warning("YouTube API /%s attempt %d error: %s", endpoint, attempt + 1, type(exc).__name__)
                if attempt == 3:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        return {}

    def fetch_videos_batch(self, video_ids: List[str]) -> List[Dict[str, Any]]:
        """Batch-fetch up to 50 known video IDs per call (1 quota unit per batch)."""
        items: List[Dict[str, Any]] = []
        observed_at = datetime.now(timezone.utc).isoformat()
        for i in range(0, len(video_ids), 50):
            batch = video_ids[i : i + 50]
            data = self._request_with_backoff(
                "videos",
                {"part": "snippet,contentDetails,statistics", "id": ",".join(batch), "maxResults": 50},
                quota_cost=1,
            )
            for item in data.get("items", []):
                snip = item.get("snippet", {})
                stats = item.get("statistics", {})
                items.append(
                    {
                        "post_id": item.get("id"),
                        "creator_id": snip.get("channelId"),
                        "platform": "youtube",
                        "published_at": snip.get("publishedAt"),
                        "title": snip.get("title", ""),
                        "description": snip.get("description", ""),
                        "category": snip.get("categoryId", ""),
                        "views": int(stats.get("viewCount", 0)),
                        "likes": int(stats.get("likeCount", 0)) if "likeCount" in stats else None,
                        "comments": int(stats.get("commentCount", 0)) if "commentCount" in stats else None,
                        "observed_at": observed_at,
                        "data_source": "youtube_data_api_v3",
                    }
                )
        return items

    def fetch_channels_batch(self, channel_ids: List[str]) -> List[Dict[str, Any]]:
        """Batch-fetch up to 50 known channel IDs per call (1 quota unit per batch)."""
        items: List[Dict[str, Any]] = []
        retrieved_at = datetime.now(timezone.utc).isoformat()
        for i in range(0, len(channel_ids), 50):
            batch = channel_ids[i : i + 50]
            data = self._request_with_backoff(
                "channels",
                {"part": "snippet,statistics", "id": ",".join(batch), "maxResults": 50},
                quota_cost=1,
            )
            for item in data.get("items", []):
                snip = item.get("snippet", {})
                stats = item.get("statistics", {})
                items.append(
                    {
                        "creator_id": item.get("id"),
                        "platform": "youtube",
                        "followers_or_subscribers": int(stats.get("subscriberCount", 0)),
                        "channel_created_at": snip.get("publishedAt"),
                        "data_source": "youtube_data_api_v3",
                        "retrieved_at": retrieved_at,
                    }
                )
        return items
