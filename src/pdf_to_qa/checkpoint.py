"""Atomic JSON checkpoint helpers paired with SQLite state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pdf_to_qa.database import PipelineDB, utc_now
from pdf_to_qa.utils.safety import atomic_write_json


def save_stage_checkpoint(
    db: PipelineDB,
    checkpoints_dir: Path,
    document_id: str,
    stage: str,
    summary: dict[str, Any],
) -> None:
    payload = {
        "document_id": document_id,
        "stage": stage,
        "updated_at": utc_now(),
        **summary,
    }
    atomic_write_json(checkpoints_dir / "pipeline_state.json", payload)
    atomic_write_json(checkpoints_dir / "stage_manifests" / f"{stage}.json", payload)
    db.record_checkpoint(document_id, stage, payload)
