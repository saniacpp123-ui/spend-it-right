"""
Singleton runtime state loader for Spend It Right backend.
Loads processed parquet tables, offline-trained ML artifacts, and seeds
PostgreSQL/SQLite metadata tables once at startup (never per request).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from app.database.models import Creator, DataSourceRecord, ModelVersionRecord
from app.database.session import SessionLocal, init_db
from app.ml.predict import ModelArtifactError, get_intel_model
from app.orchestration.campaign_graph import CampaignOrchestrator

logger = logging.getLogger("spend_it_right.state")

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


class RuntimeContext:
    def __init__(self) -> None:
        self.creators_df: Optional[pd.DataFrame] = None
        self.posts_df: Optional[pd.DataFrame] = None
        self.dataset_summary: Dict[str, Any] = {}
        self.evaluation_results: Dict[str, Any] = {}
        self.orchestrator: Optional[CampaignOrchestrator] = None
        self.model_error: Optional[str] = None
        # In-memory cache of campaign states (also persisted to DB) for fast replanning
        self.campaign_state_cache: Dict[str, Dict[str, Any]] = {}
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        init_db()

        self.creators_df = pd.read_parquet(PROCESSED_DIR / "creators.parquet")
        self.posts_df = pd.read_parquet(PROCESSED_DIR / "posts.parquet")

        summary_path = PROCESSED_DIR / "dataset_summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                self.dataset_summary = json.load(f)

        eval_path = ARTIFACTS_DIR / "evaluation_results.json"
        if eval_path.exists():
            with open(eval_path, "r", encoding="utf-8") as f:
                self.evaluation_results = json.load(f)

        try:
            model = get_intel_model()
            self.model_error = None
            self.orchestrator = CampaignOrchestrator(self.creators_df, self.posts_df)
            self._seed_database_metadata(model.metadata)
        except ModelArtifactError as exc:
            self.model_error = str(exc)
            logger.error("ML artifact load failed: %s", exc)

        self._initialized = True

    def _seed_database_metadata(self, model_meta: Dict[str, Any]) -> None:
        db = SessionLocal()
        try:
            # Seed creators if table is empty
            if db.query(Creator).count() == 0 and self.creators_df is not None:
                for _, row in self.creators_df.iterrows():
                    db.add(
                        Creator(
                            creator_id=str(row["creator_id"]),
                            platform=str(row["platform"]),
                            category=str(row["category"]),
                            followers_or_subscribers=float(row["followers_or_subscribers"]),
                            subscribers_snapshot_date=str(row["subscribers_snapshot_date"]),
                            channel_created_at=str(row["channel_created_at"]),
                            simulated_cost_inr=int(row["simulated_cost_inr"]),
                            is_cost_simulated=True,
                            data_source=str(row["data_source"]),
                        )
                    )

            # Seed data_sources
            ds_name = "YouNiverse (EPFL DLAB)"
            if db.query(DataSourceRecord).filter_by(name=ds_name).first() is None:
                db.add(
                    DataSourceRecord(
                        name=ds_name,
                        source_type="public_academic_dataset",
                        license="Open Academic Research Dataset (Zenodo DOI: 10.5281/zenodo.4650046)",
                        record_count=int(self.dataset_summary.get("num_posts", 0)),
                        metadata_json=self.dataset_summary,
                    )
                )

            # Seed model_versions
            ver = model_meta.get("model_version", "influencer-intel-v1.0.0")
            if db.query(ModelVersionRecord).filter_by(version=ver).first() is None:
                db.add(
                    ModelVersionRecord(
                        version=ver,
                        algorithm=model_meta.get("selected_model", "lightgbm"),
                        dataset_version=model_meta.get("dataset_version", "YouNiverse-EN-2017-2019-v1"),
                        metrics_json=self.evaluation_results.get("models", {}).get(
                            model_meta.get("selected_model", "lightgbm"), {}
                        ),
                        trained_at=model_meta.get("trained_at", ""),
                    )
                )
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("DB metadata seed skipped: %s", exc)
        finally:
            db.close()


runtime = RuntimeContext()
