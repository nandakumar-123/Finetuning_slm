"""Phase 7: Atomic S-R-O fact extraction from verified chunks using Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.models.qwen_runner import QwenRunner
from pdf_to_qa.utils.safety import atomic_write_jsonl, sha256_text


def extract_atomic_facts(
    cfg: PipelineConfig,
    db: PipelineDB,
    doc_id: str,
    qwen: QwenRunner,
    prompt_path: Path = Path("config/prompts/fact_extraction.txt"),
) -> int:
    """Extract atomic Subject-Relation-Object facts per chunk with idempotent work items."""
    template = prompt_path.read_text(encoding="utf-8")
    prompt_ver = sha256_text(template)[:12]
    cfg_hash = f"{cfg.config_hash()}:{prompt_ver}"

    chunks = db.conn.execute(
        "SELECT chunk_id, page_numbers_json, source_element_ids_json, content FROM chunks WHERE document_id = ? ORDER BY rowid",
        (doc_id,),
    ).fetchall()

    total_facts = db.conn.execute(
        "SELECT COUNT(*) FROM facts WHERE document_id = ?", (doc_id,)
    ).fetchone()[0]
    pending_chunks = [
        ch for ch in chunks
        if not db.is_work_item_completed(
            derive_stable_id("WI", doc_id, "facts", ch["chunk_id"]),
            sha256_text(ch["content"]),
            cfg_hash,
        )
    ]
    if pending_chunks:
        qwen.load()
    try:
        for idx, ch in enumerate(pending_chunks, start=1):
            cid = ch["chunk_id"]
            wid = derive_stable_id("WI", doc_id, "facts", cid)
            ihash = sha256_text(ch["content"])

            db.start_work_item(wid, doc_id, "facts", cid, ihash, cfg_hash)
            try:
                pages = json.loads(ch["page_numbers_json"])
                el_ids = json.loads(ch["source_element_ids_json"])
                evidence = (
                    f"[Chunk={cid} | Pages={pages} | Elements={el_ids}]\n"
                    f"{ch['content']}"
                )
                prompt = template.replace("{evidence_text}", evidence)
                parsed = qwen.generate_json(prompt, max_new_tokens=450)
                raw_facts = (parsed or {}).get("facts", [])
                if not isinstance(raw_facts, list):
                    raw_facts = []

                chunk_fact_count = 0
                with db.transaction():
                    for f_idx, f in enumerate(raw_facts):
                        if not isinstance(f, dict):
                            continue
                        subj = str(f.get("subject", "")).strip()
                        rel = str(f.get("relation", "")).strip()
                        obj = str(f.get("object", "")).strip()
                        if not (subj and rel and obj):
                            continue
                        fact_id = derive_stable_id("FACT", doc_id, cid, f_idx, subj, rel, obj)
                        is_est = 1 if f.get("is_estimated") else 0
                        vstatus = "needs_review" if is_est else "verified"
                        rec = {
                            "fact_id": fact_id,
                            "subject": subj,
                            "relation": rel,
                            "object": obj,
                            "attributes": f.get("attributes") or {},
                            "date_time": f.get("date_time"),
                            "numeric_value": f.get("numeric_value"),
                            "unit": f.get("unit"),
                            "source_chunk_ids": [cid],
                            "source_element_ids": el_ids,
                            "source_pages": pages,
                            "is_estimated": bool(is_est),
                            "verification_status": vstatus,
                            "confidence_note": str(f.get("confidence_note") or ""),
                        }
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO facts (
                                fact_id, document_id, subject, relation, object,
                                attributes_json, date_time, numeric_value, unit,
                                source_chunk_ids_json, source_element_ids_json, source_pages_json,
                                is_estimated, verification_status, confidence_note
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                fact_id,
                                doc_id,
                                subj,
                                rel,
                                obj,
                                json.dumps(rec["attributes"], ensure_ascii=False),
                                rec["date_time"],
                                rec["numeric_value"],
                                rec["unit"],
                                json.dumps([cid]),
                                json.dumps(el_ids),
                                json.dumps(pages),
                                is_est,
                                vstatus,
                                rec["confidence_note"],
                            ),
                        )
                        chunk_fact_count += 1
                        total_facts += 1

                db.complete_work_item(wid, cid)
                print(
                    f"[Facts] Chunk {idx}/{len(pending_chunks)} ({cid}) -> {chunk_fact_count} facts extracted (Total: {total_facts})",
                    flush=True,
                )
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "facts", str(exc))
                raise
    finally:
        qwen.unload()

    all_rows = db.conn.execute(
        "SELECT * FROM facts WHERE document_id = ? ORDER BY rowid", (doc_id,)
    ).fetchall()
    all_facts = [
        {
            "fact_id": r["fact_id"],
            "subject": r["subject"],
            "relation": r["relation"],
            "object": r["object"],
            "attributes": json.loads(r["attributes_json"]),
            "date_time": r["date_time"],
            "numeric_value": r["numeric_value"],
            "unit": r["unit"],
            "source_chunk_ids": json.loads(r["source_chunk_ids_json"]),
            "source_element_ids": json.loads(r["source_element_ids_json"]),
            "source_pages": json.loads(r["source_pages_json"]),
            "is_estimated": bool(r["is_estimated"]),
            "verification_status": r["verification_status"],
            "confidence_note": r["confidence_note"],
        }
        for r in all_rows
    ]
    atomic_write_jsonl(cfg.paths.output_dir / "facts" / "facts.jsonl", all_facts)
    return len(all_facts)
