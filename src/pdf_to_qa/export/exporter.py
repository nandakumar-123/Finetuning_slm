"""Phase 11 & 17: Grouped train/validation SFT export and final quality report."""

from __future__ import annotations

import json
import random
from typing import Any

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id, utc_now
from pdf_to_qa.utils.safety import atomic_write_json, atomic_write_jsonl


def export_sft_datasets_and_report(
    cfg: PipelineConfig, db: PipelineDB, doc_id: str
) -> dict[str, Any]:
    """Export leakage-free grouped 85/15 train/val SFT JSONL and final quality report."""
    approved = db.conn.execute(
        """
        SELECT c.qa_id, c.stage, c.evidence_group_id, c.question, c.answer,
               c.intent_type, c.perspective, c.source_fact_ids_json,
               c.source_element_ids_json, c.source_pages_json
        FROM qa_candidates c
        JOIN qa_evaluations e ON c.qa_id = e.qa_id
        WHERE c.document_id = ? AND e.status = 'PASS' AND c.is_duplicate = 0
        ORDER BY c.evidence_group_id, c.qa_id
        """,
        (doc_id,),
    ).fetchall()

    # Group by evidence_group_id to prevent leakage across train/validation
    groups: dict[str, list[dict[str, Any]]] = {}
    master_records: list[dict[str, Any]] = []
    for row in approved:
        rec = {
            "qa_id": row["qa_id"],
            "stage": row["stage"],
            "evidence_group_id": row["evidence_group_id"],
            "question": row["question"],
            "answer": row["answer"],
            "intent_type": row["intent_type"],
            "perspective": row["perspective"],
            "source_fact_ids": json.loads(row["source_fact_ids_json"]),
            "source_element_ids": json.loads(row["source_element_ids_json"]),
            "source_pages": json.loads(row["source_pages_json"]),
            "messages": [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["answer"]},
            ],
        }
        master_records.append(rec)
        groups.setdefault(row["evidence_group_id"], []).append({"messages": rec["messages"]})

    group_keys = sorted(groups.keys())
    rng = random.Random(cfg.dataset.random_seed)
    rng.shuffle(group_keys)

    split_idx = int(len(group_keys) * cfg.dataset.train_fraction)
    if len(group_keys) > 1 and split_idx == len(group_keys):
        split_idx -= 1

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for i, gk in enumerate(group_keys):
        if i < split_idx:
            train_records.extend(groups[gk])
        else:
            val_records.extend(groups[gk])

    final_dir = cfg.paths.output_dir / "final"
    n_master = atomic_write_jsonl(final_dir / "approved_qa.jsonl", master_records)
    n_train = atomic_write_jsonl(final_dir / "train.jsonl", train_records)
    n_val = atomic_write_jsonl(final_dir / "validation.jsonl", val_records)

    doc_row = db.conn.execute("SELECT * FROM documents WHERE document_id = ?", (doc_id,)).fetchone()
    el_count = db.conn.execute("SELECT COUNT(*) FROM elements WHERE document_id = ?", (doc_id,)).fetchone()[0]
    chunk_count = db.conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_id,)).fetchone()[0]
    fact_count = db.conn.execute("SELECT COUNT(*) FROM facts WHERE document_id = ?", (doc_id,)).fetchone()[0]
    cand_count = db.conn.execute("SELECT COUNT(*) FROM qa_candidates WHERE document_id = ?", (doc_id,)).fetchone()[0]

    report = {
        "document_id": doc_id,
        "input_pdf_sha256": doc_row["sha256"] if doc_row else None,
        "page_count": doc_row["page_count"] if doc_row else 0,
        "elements_extracted": el_count,
        "chunks_created": chunk_count,
        "facts_extracted": fact_count,
        "qa_candidates_generated": cand_count,
        "approved_qa_total": n_master,
        "train_count": n_train,
        "validation_count": n_val,
        "generated_at": utc_now(),
    }
    atomic_write_json(cfg.paths.reports_dir / "final_quality_report.json", report)

    with db.transaction():
        for etype, fpath, cnt in [
            ("approved_qa", final_dir / "approved_qa.jsonl", n_master),
            ("train", final_dir / "train.jsonl", n_train),
            ("validation", final_dir / "validation.jsonl", n_val),
        ]:
            db.conn.execute(
                "INSERT INTO exports (export_id, document_id, export_type, file_path, record_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (derive_stable_id("EXP", doc_id, etype, utc_now()), doc_id, etype, fpath.as_posix(), cnt, utc_now()),
            )
    return report
