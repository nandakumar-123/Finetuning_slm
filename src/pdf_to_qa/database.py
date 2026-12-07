"""Authoritative SQLite state store with idempotent work-item tracking and resume."""

from __future__ import annotations

import datetime
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    page_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    width REAL NOT NULL,
    height REAL NOT NULL,
    rotation INTEGER NOT NULL,
    native_char_count INTEGER NOT NULL,
    embedded_image_count INTEGER NOT NULL,
    needs_ocr INTEGER NOT NULL DEFAULT 0,
    has_tables INTEGER NOT NULL DEFAULT 0,
    has_charts INTEGER NOT NULL DEFAULT 0,
    has_maps INTEGER NOT NULL DEFAULT 0,
    has_gantt INTEGER NOT NULL DEFAULT 0,
    has_handwriting INTEGER NOT NULL DEFAULT 0,
    inventory_json TEXT NOT NULL,
    extraction_status TEXT NOT NULL DEFAULT 'pending',
    UNIQUE(document_id, page_number),
    FOREIGN KEY(document_id) REFERENCES documents(document_id)
);

CREATE TABLE IF NOT EXISTS page_regions (
    region_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    region_type TEXT NOT NULL,
    bbox_json TEXT NOT NULL,
    confidence REAL,
    extraction_status TEXT NOT NULL DEFAULT 'pending',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    asset_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    sha256 TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS elements (
    element_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    element_type TEXT NOT NULL,
    content_original TEXT NOT NULL,
    content_normalized TEXT,
    model_description TEXT,
    source_method TEXT NOT NULL,
    bbox_json TEXT,
    section_id TEXT,
    heading_path TEXT,
    parent_element_id TEXT,
    confidence REAL,
    asset_path TEXT,
    extraction_status TEXT NOT NULL DEFAULT 'complete',
    verification_status TEXT NOT NULL DEFAULT 'verified',
    verification_reason TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS tables (
    table_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    caption TEXT,
    num_rows INTEGER NOT NULL,
    num_cols INTEGER NOT NULL,
    headers_json TEXT NOT NULL,
    markdown_text TEXT NOT NULL,
    structured_json TEXT NOT NULL,
    asset_path TEXT,
    parent_table_id TEXT,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS table_cells (
    cell_id TEXT PRIMARY KEY,
    table_id TEXT NOT NULL,
    row_idx INTEGER NOT NULL,
    col_idx INTEGER NOT NULL,
    row_span INTEGER NOT NULL DEFAULT 1,
    col_span INTEGER NOT NULL DEFAULT 1,
    is_header INTEGER NOT NULL DEFAULT 0,
    text_original TEXT NOT NULL,
    bbox_json TEXT
);

CREATE TABLE IF NOT EXISTS handwriting_regions (
    region_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    asset_path TEXT NOT NULL,
    recognized_text TEXT,
    source_method TEXT NOT NULL,
    bbox_json TEXT NOT NULL,
    confidence REAL,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS maps (
    map_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    title TEXT,
    scale_text TEXT,
    north_arrow_detected INTEGER NOT NULL DEFAULT 0,
    asset_path TEXT,
    structured_json TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS map_features (
    feature_id TEXT PRIMARY KEY,
    map_id TEXT NOT NULL,
    feature_type TEXT NOT NULL,
    label TEXT,
    bbox_json TEXT,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS charts (
    chart_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    title TEXT,
    chart_type TEXT,
    asset_path TEXT,
    structured_json TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS chart_axes (
    axis_id TEXT PRIMARY KEY,
    chart_id TEXT NOT NULL,
    axis_name TEXT NOT NULL,
    title TEXT,
    unit TEXT,
    scale_type TEXT,
    ticks_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS chart_series (
    series_id TEXT PRIMARY KEY,
    chart_id TEXT NOT NULL,
    series_name TEXT,
    style_desc TEXT,
    values_json TEXT NOT NULL DEFAULT '[]',
    is_estimated INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS gantt_schedules (
    schedule_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    title TEXT,
    asset_path TEXT,
    calibration_status TEXT NOT NULL DEFAULT 'needs_review',
    structured_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gantt_activities (
    activity_id TEXT PRIMARY KEY,
    schedule_id TEXT NOT NULL,
    activity_name TEXT NOT NULL,
    duration_value REAL,
    duration_unit TEXT,
    bar_bbox_json TEXT,
    start_tick TEXT,
    end_tick TEXT,
    start_value TEXT,
    end_value TEXT,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS timeline_ticks (
    tick_id TEXT PRIMARY KEY,
    schedule_id TEXT NOT NULL,
    label TEXT NOT NULL,
    x_pixel REAL NOT NULL,
    tick_order INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS milestones (
    milestone_id TEXT PRIMARY KEY,
    schedule_id TEXT NOT NULL,
    label TEXT,
    x_pixel REAL,
    time_value TEXT,
    verification_status TEXT NOT NULL DEFAULT 'needs_review'
);

CREATE TABLE IF NOT EXISTS relationships (
    relationship_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relationship_type TEXT NOT NULL,
    evidence TEXT NOT NULL,
    confidence REAL NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'needs_review',
    decision_reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_type TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    page_numbers_json TEXT NOT NULL,
    source_element_ids_json TEXT NOT NULL,
    related_ids_json TEXT NOT NULL DEFAULT '[]',
    parent_chunk_id TEXT,
    token_count INTEGER NOT NULL,
    content TEXT NOT NULL,
    config_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    fact_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    relation TEXT NOT NULL,
    object TEXT NOT NULL,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    date_time TEXT,
    numeric_value TEXT,
    unit TEXT,
    source_chunk_ids_json TEXT NOT NULL,
    source_element_ids_json TEXT NOT NULL,
    source_pages_json TEXT NOT NULL,
    is_estimated INTEGER NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'verified',
    confidence_note TEXT
);

CREATE TABLE IF NOT EXISTS question_intents (
    intent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    evidence_group_id TEXT NOT NULL,
    intent_type TEXT NOT NULL,
    description TEXT NOT NULL,
    required_fact_ids_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'not_attempted'
);

CREATE TABLE IF NOT EXISTS evidence_coverage (
    evidence_group_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_ids_json TEXT NOT NULL,
    page_numbers_json TEXT NOT NULL,
    total_intents INTEGER NOT NULL DEFAULT 0,
    covered_intents INTEGER NOT NULL DEFAULT 0,
    rounds_completed INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    stop_reason TEXT
);

CREATE TABLE IF NOT EXISTS qa_candidates (
    qa_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    intent_id TEXT,
    evidence_group_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    intent_type TEXT NOT NULL,
    perspective TEXT NOT NULL,
    source_fact_ids_json TEXT NOT NULL,
    source_element_ids_json TEXT NOT NULL,
    source_pages_json TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    duplicate_of_qa_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_evaluations (
    eval_id TEXT PRIMARY KEY,
    qa_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    status TEXT NOT NULL,
    deterministic_ok INTEGER NOT NULL,
    judge_status TEXT,
    reason TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    FOREIGN KEY(qa_id) REFERENCES qa_candidates(qa_id)
);

CREATE TABLE IF NOT EXISTS generalization_tests (
    test_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    question TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    gold_pages_json TEXT NOT NULL,
    gold_element_ids_json TEXT NOT NULL,
    intent_type TEXT NOT NULL,
    modality TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    hop_type TEXT NOT NULL,
    should_abstain INTEGER NOT NULL DEFAULT 0,
    predicted_answer TEXT,
    evaluation_status TEXT
);

CREATE TABLE IF NOT EXISTS stage_runs (
    run_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS work_items (
    work_item_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    source_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    output_ref TEXT,
    error_info TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS errors (
    error_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    work_item_id TEXT,
    error_message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    export_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    export_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_elements_doc_page ON elements(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_work_items_stage_status ON work_items(document_id, stage, status);
CREATE INDEX IF NOT EXISTS idx_qa_eval_status ON qa_evaluations(document_id, status);
"""


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def derive_stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


class PipelineDB:
    """Thread-safe / crash-safe SQLite wrapper for pipeline state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        res = self.conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or res[0] != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {res}")

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def register_document(
        self,
        document_id: str,
        file_path: str,
        sha256: str,
        file_size_bytes: int,
        page_count: int,
        metadata: dict[str, Any],
        config_hash: str,
    ) -> None:
        existing = self.conn.execute("SELECT document_id, sha256 FROM documents").fetchall()
        for row in existing:
            if row["sha256"] != sha256:
                raise RuntimeError(
                    f"Database already holds a different PDF ({row['document_id']}). "
                    "Refusing to mix state from different documents."
                )
        with self.transaction():
            self.conn.execute(
                """
                INSERT OR IGNORE INTO documents
                (document_id, file_path, sha256, file_size_bytes, page_count, metadata_json, config_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    file_path,
                    sha256,
                    file_size_bytes,
                    page_count,
                    json.dumps(metadata, ensure_ascii=False),
                    config_hash,
                    utc_now(),
                ),
            )

    def recover_running_work_items(self, document_id: str) -> int:
        """Reset any work items left in 'running' state after an unexpected crash."""
        with self.transaction():
            cur = self.conn.execute(
                """
                UPDATE work_items
                SET status = 'pending', updated_at = ?
                WHERE document_id = ? AND status = 'running'
                """,
                (utc_now(), document_id),
            )
            return cur.rowcount

    def is_work_item_completed(
        self, work_item_id: str, input_hash: str, config_hash: str
    ) -> bool:
        row = self.conn.execute(
            "SELECT status, input_hash, config_hash FROM work_items WHERE work_item_id = ?",
            (work_item_id,),
        ).fetchone()
        if not row:
            return False
        return (
            row["status"] == "completed"
            and row["input_hash"] == input_hash
            and row["config_hash"] == config_hash
        )

    def start_work_item(
        self,
        work_item_id: str,
        document_id: str,
        stage: str,
        source_id: str,
        input_hash: str,
        config_hash: str,
    ) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO work_items
                (work_item_id, document_id, stage, source_id, input_hash, config_hash, status, attempt_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'running', 1, ?)
                ON CONFLICT(work_item_id) DO UPDATE SET
                    input_hash = excluded.input_hash,
                    config_hash = excluded.config_hash,
                    status = 'running',
                    attempt_count = work_items.attempt_count + 1,
                    updated_at = excluded.updated_at
                """,
                (work_item_id, document_id, stage, source_id, input_hash, config_hash, utc_now()),
            )

    def complete_work_item(self, work_item_id: str, output_ref: str = "") -> None:
        with self.transaction():
            self.conn.execute(
                """
                UPDATE work_items
                SET status = 'completed', output_ref = ?, error_info = NULL, updated_at = ?
                WHERE work_item_id = ?
                """,
                (output_ref, utc_now(), work_item_id),
            )

    def fail_work_item(
        self, work_item_id: str, document_id: str, stage: str, error_msg: str
    ) -> None:
        with self.transaction():
            self.conn.execute(
                """
                UPDATE work_items
                SET status = 'failed', error_info = ?, updated_at = ?
                WHERE work_item_id = ?
                """,
                (error_msg, utc_now(), work_item_id),
            )
            self.conn.execute(
                """
                INSERT INTO errors (error_id, document_id, stage, work_item_id, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (derive_stable_id("ERR", work_item_id, utc_now()), document_id, stage, work_item_id, error_msg, utc_now()),
            )

    def record_checkpoint(self, document_id: str, stage: str, state: dict[str, Any]) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO checkpoints (checkpoint_id, document_id, stage, state_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (derive_stable_id("CKP", stage, utc_now()), document_id, stage, json.dumps(state), utc_now()),
            )
