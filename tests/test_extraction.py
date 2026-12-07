"""Integration tests for Phase 0-4 PDF inventory, native text, tables, and verification."""

from __future__ import annotations

from pathlib import Path

from pdf_to_qa.config import load_config
from pdf_to_qa.database import PipelineDB
from pdf_to_qa.extraction.inventory import run_preflight_and_inventory
from pdf_to_qa.extraction.pdf_text import extract_native_text_pages
from pdf_to_qa.extraction.tables import extract_tables
from pdf_to_qa.verification.verify import normalize_element_text, run_verification


def test_normalize_element_text() -> None:
    res = normalize_element_text("Battery capacity is 82.5 kWh as of 2026-04-16.")
    assert res["numbers"][0]["value"] == "82.5"
    assert res["numbers"][0]["unit"] == "kWh"
    assert res["dates"] == ["2026-04-16"]


def test_inventory_and_native_extraction(tmp_path: Path) -> None:
    cfg = load_config("config/pipeline.yaml")
    cfg.paths.output_dir = tmp_path / "data"
    db = PipelineDB(tmp_path / "pipeline.sqlite3")

    doc_id, page_count = run_preflight_and_inventory(cfg, db)
    assert page_count == 68
    assert doc_id.startswith("DOC_")

    pages_done = extract_native_text_pages(cfg, db, doc_id)
    assert pages_done == 68

    # Idempotency check: running again skips completed work items
    pages_done_2 = extract_native_text_pages(cfg, db, doc_id)
    assert pages_done_2 == 68

    tbl_count = extract_tables(cfg, db, doc_id)
    assert tbl_count >= 0

    ver_counts = run_verification(cfg, db, doc_id)
    assert ver_counts["verified"] > 0
    db.close()
