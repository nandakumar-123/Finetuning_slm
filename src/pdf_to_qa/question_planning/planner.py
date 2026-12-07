"""Phase 8.3: Question intent planning and evidence coverage matrix."""

from __future__ import annotations

import json
from typing import Any

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json


def build_question_intents(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> int:
    """Build supported question intents per chunk/evidence group from extracted facts & elements."""
    chunks = db.conn.execute(
        "SELECT chunk_id, chunk_type, page_numbers_json, content FROM chunks WHERE document_id = ? ORDER BY rowid",
        (doc_id,),
    ).fetchall()

    total_intents = 0
    with db.transaction():
        for ch in chunks:
            cid = ch["chunk_id"]
            pages = json.loads(ch["page_numbers_json"])
            eg_id = derive_stable_id("EG", doc_id, cid)

            facts = db.conn.execute(
                "SELECT fact_id, subject, relation, object, numeric_value, date_time FROM facts WHERE document_id = ? AND source_chunk_ids_json LIKE ?",
                (doc_id, f'%"{cid}"%'),
            ).fetchall()

            intents: list[dict[str, Any]] = []
            # Direct intent for explicit statements
            intents.append(
                {
                    "intent_type": "what",
                    "description": f"Direct factual statement(s) in {cid}",
                    "fact_ids": [f["fact_id"] for f in facts[:3]],
                }
            )
            # Attribute intent if numbers/dates/tables exist
            if ch["chunk_type"] == "table" or any(f["numeric_value"] or f["date_time"] for f in facts):
                intents.append(
                    {
                        "intent_type": "attribute",
                        "description": f"Exact values, units, dates, or table entries in {cid}",
                        "fact_ids": [f["fact_id"] for f in facts if f["numeric_value"] or f["date_time"]][:3],
                    }
                )
            # Combined intent if >=2 facts exist
            if len(facts) >= 2:
                intents.append(
                    {
                        "intent_type": "combined",
                        "description": f"Synthesize multiple related facts in {cid}",
                        "fact_ids": [f["fact_id"] for f in facts[:4]],
                    }
                )
                intents.append(
                    {
                        "intent_type": "indirect",
                        "description": f"Explicitly stated relationships or conditions in {cid}",
                        "fact_ids": [f["fact_id"] for f in facts[:3]],
                    }
                )

            for it in intents:
                iid = derive_stable_id("INT", doc_id, eg_id, it["intent_type"], it["description"])
                db.conn.execute(
                    """
                    INSERT OR IGNORE INTO question_intents (
                        intent_id, document_id, evidence_group_id, intent_type,
                        description, required_fact_ids_json, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 'not_attempted')
                    """,
                    (iid, doc_id, eg_id, it["intent_type"], it["description"], json.dumps(it["fact_ids"])),
                )
                total_intents += 1

            db.conn.execute(
                """
                INSERT OR IGNORE INTO evidence_coverage (
                    evidence_group_id, document_id, chunk_ids_json, page_numbers_json,
                    total_intents, covered_intents, rounds_completed, status
                ) VALUES (?, ?, ?, ?, ?, 0, 0, 'pending')
                """,
                (eg_id, doc_id, json.dumps([cid]), json.dumps(pages), len(intents)),
            )

    atomic_write_json(
        cfg.paths.output_dir / "question_intents" / "intent_summary.json",
        {"total_chunks": len(chunks), "total_intents": total_intents},
    )
    return total_intents
