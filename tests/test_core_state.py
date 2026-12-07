"""Unit tests for config, safety guards, atomic writes, SQLite state, and resume logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pdf_to_qa.checkpoint import save_stage_checkpoint
from pdf_to_qa.config import load_config
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import (
    MemorySafetyError,
    atomic_write_json,
    atomic_write_jsonl,
    check_memory_safe,
    sha256_text,
)


def test_load_config() -> None:
    cfg = load_config("config/pipeline.yaml")
    assert cfg.execution.cpu_only is True
    assert cfg.execution.load_one_model_at_a_time is True
    assert cfg.paths.input_pdf.name == "vehicle-architecture-engineering-intelligence i&t.pdf"


def test_atomic_writes(tmp_path: Path) -> None:
    jpath = tmp_path / "sub" / "test.json"
    atomic_write_json(jpath, {"a": 1, "b": "ok"})
    assert json.loads(jpath.read_text(encoding="utf-8")) == {"a": 1, "b": "ok"}

    lpath = tmp_path / "items.jsonl"
    n = atomic_write_jsonl(lpath, [{"q": "hi"}, {"q": "there"}])
    assert n == 2
    assert len(lpath.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_memory_guard() -> None:
    status = check_memory_safe(min_free_ram_mb=1, max_ram_percent=99.9, context="test")
    assert status["available_mb"] > 0
    with pytest.raises(MemorySafetyError):
        check_memory_safe(min_free_ram_mb=999_999_999, max_ram_percent=99.9, context="force_fail")


def test_sqlite_work_items_and_resume(tmp_path: Path) -> None:
    db = PipelineDB(tmp_path / "pipeline.sqlite3")
    doc_id = derive_stable_id("DOC", "hash123")
    db.register_document(doc_id, "test.pdf", "hash123", 1024, 5, {"title": "Test"}, "cfg1")

    # Refuse different PDF hash
    with pytest.raises(RuntimeError):
        db.register_document("DOC_other", "other.pdf", "hash999", 500, 1, {}, "cfg1")

    wid = derive_stable_id("WI", doc_id, "extract", "p1")
    ihash = sha256_text("page1")
    assert not db.is_work_item_completed(wid, ihash, "cfg1")

    db.start_work_item(wid, doc_id, "extract", "p1", ihash, "cfg1")
    # Simulate crash while running -> recovery resets to pending
    recovered = db.recover_running_work_items(doc_id)
    assert recovered == 1
    assert not db.is_work_item_completed(wid, ihash, "cfg1")

    # Complete work item -> idempotent check returns True
    db.start_work_item(wid, doc_id, "extract", "p1", ihash, "cfg1")
    db.complete_work_item(wid, "data/extracted/p1.json")
    assert db.is_work_item_completed(wid, ihash, "cfg1")
    # Changed config hash invalidates reuse
    assert not db.is_work_item_completed(wid, ihash, "cfg2")

    save_stage_checkpoint(db, tmp_path / "checkpoints", doc_id, "extract", {"pages": 1})
    assert (tmp_path / "checkpoints" / "pipeline_state.json").exists()
    db.close()
