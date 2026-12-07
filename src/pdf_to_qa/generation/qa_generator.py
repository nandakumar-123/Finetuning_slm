"""Phase 8: Five-stage Q&A generation with live per-chunk and total terminal progress."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id, utc_now
from pdf_to_qa.models.qwen_runner import QwenRunner
from pdf_to_qa.utils.safety import atomic_write_jsonl, sha256_text

STAGE_PROMPTS: dict[str, Path] = {
    "direct": Path("config/prompts/direct_qa.txt"),
    "indirect": Path("config/prompts/indirect_qa.txt"),
    "attribute": Path("config/prompts/attribute_qa.txt"),
    "combined": Path("config/prompts/combined_qa.txt"),
    "cross_page": Path("config/prompts/cross_page_qa.txt"),
}

_PLACEHOLDERS = {"...", "string", "n/a", "none", "null", "question", "answer"}


def _is_valid_qa_text(q: str, a: str) -> bool:
    ql, al = q.lower().strip(), a.lower().strip()
    if len(ql) < 8 or len(al) < 8:
        return False
    if ql in _PLACEHOLDERS or al in _PLACEHOLDERS:
        return False
    if "..." in ql and len(ql) < 12:
        return False
    return True


def generate_qa_candidates(
    cfg: PipelineConfig,
    db: PipelineDB,
    doc_id: str,
    qwen: QwenRunner,
) -> dict[str, int]:
    """Generate five-stage Q&A candidates per chunk/evidence group with live terminal counters."""
    chunks = db.conn.execute(
        "SELECT chunk_id, page_numbers_json, source_element_ids_json, content FROM chunks WHERE document_id = ? ORDER BY rowid",
        (doc_id,),
    ).fetchall()

    stage_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in STAGE_PROMPTS}
    total_generated = int(
        db.conn.execute("SELECT COUNT(*) FROM qa_candidates WHERE document_id = ?", (doc_id,)).fetchone()[0]
    )
    total_chunks = len(chunks)

    print(f"\n=== Starting 5-Stage Q&A Generation ({total_chunks} chunks, existing={total_generated}) ===", flush=True)
    qwen.load()
    try:
        for idx, ch in enumerate(chunks, start=1):
            cid = ch["chunk_id"]
            pages = json.loads(ch["page_numbers_json"])
            el_ids = json.loads(ch["source_element_ids_json"])
            eg_id = derive_stable_id("EG", doc_id, cid)

            facts = db.conn.execute(
                "SELECT fact_id, subject, relation, object FROM facts WHERE document_id = ? AND source_chunk_ids_json LIKE ?",
                (doc_id, f'%"{cid}"%'),
            ).fetchall()
            fact_lines = "\n".join(
                f"- {f['fact_id']}: {f['subject']} | {f['relation']} | {f['object']}"
                for f in facts
            )
            evidence_block = (
                f"[Chunk={cid} | Pages={pages} | Elements={el_ids}]\n"
                f"Text:\n{ch['content']}\n\nVerified Facts:\n{fact_lines or 'None'}"
            )

            chunk_generated = 0
            stages_for_chunk = ["direct", "attribute", "indirect"]
            if len(facts) >= 1:
                stages_for_chunk.append("combined")

            chunk_base_qas: list[tuple[str, str]] = []
            for stage in stages_for_chunk:
                if cfg.generation.max_total_candidates and total_generated >= cfg.generation.max_total_candidates:
                    break

                template = STAGE_PROMPTS[stage].read_text(encoding="utf-8")
                prompt_ver = sha256_text(template)[:12]
                cfg_hash = f"{cfg.config_hash()}:{prompt_ver}"
                wid = derive_stable_id("WI", doc_id, f"qa_{stage}", cid)
                ihash = sha256_text(evidence_block)

                if db.is_work_item_completed(wid, ihash, cfg_hash):
                    continue

                db.start_work_item(wid, doc_id, f"qa_{stage}", cid, ihash, cfg_hash)
                try:
                    base_prompt = (
                        template.replace("{evidence_text}", evidence_block)
                        .replace("{target_intents}", stage)
                    )
                    seen_qs_in_stage: list[str] = []
                    no_new_rounds = 0
                    stage_target = 12 if stage == "direct" else 8
                    max_rounds = 4 if stage == "direct" else 3

                    for round_idx in range(max_rounds):
                        if round_idx == 0:
                            prompt = base_prompt
                        else:
                            if len(seen_qs_in_stage) >= stage_target or no_new_rounds >= cfg.generation.no_new_candidate_rounds_to_stop:
                                break
                            existing_str = "\n".join(f"- {sq}" for sq in seen_qs_in_stage)
                            prompt = (
                                f"{base_prompt}\n\n"
                                f"Already generated for this chunk:\n{existing_str}\n\n"
                                f"Generate MORE distinct, non-duplicate questions (ending with ?) and complete-sentence answers "
                                f"covering other facts, intents, or user perspectives (beginner, plain_language, formal_technical) "
                                f"from the same evidence. Do not repeat the questions above."
                            )

                        parsed = qwen.generate_json(prompt, max_new_tokens=cfg.models.qwen.max_new_tokens)
                        pairs = (parsed or {}).get("qa_pairs", [])
                        if not isinstance(pairs, list):
                            pairs = []

                        added_this_round = 0
                        with db.transaction():
                            for p_idx, item in enumerate(pairs):
                                if not isinstance(item, dict):
                                    continue
                                q = str(item.get("question", "")).strip()
                                a = str(item.get("answer", "")).strip()
                                if not _is_valid_qa_text(q, a) or q in seen_qs_in_stage:
                                    continue
                                seen_qs_in_stage.append(q)
                                chunk_base_qas.append((q, a))
                                qa_id = derive_stable_id("QA", doc_id, cid, stage, round_idx, p_idx, q[:60])
                                itype = str(item.get("intent_type") or stage)
                                persp = str(item.get("perspective") or "plain_language")
                                f_ids = [f["fact_id"] for f in facts]
                                db.conn.execute(
                                    """
                                    INSERT OR IGNORE INTO qa_candidates (
                                        qa_id, document_id, stage, intent_id, evidence_group_id,
                                        question, answer, intent_type, perspective,
                                        source_fact_ids_json, source_element_ids_json, source_pages_json,
                                        prompt_version, model_revision, created_at
                                    ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        qa_id,
                                        doc_id,
                                        stage,
                                        eg_id,
                                        q,
                                        a,
                                        itype,
                                        persp,
                                        json.dumps(f_ids),
                                        json.dumps(el_ids),
                                        json.dumps(pages),
                                        prompt_ver,
                                        qwen.revision,
                                        utc_now(),
                                    ),
                                )
                                added_this_round += 1
                                chunk_generated += 1
                                total_generated += 1

                        if added_this_round == 0:
                            no_new_rounds += 1
                        else:
                            no_new_rounds = 0

                    db.complete_work_item(wid, cid)
                except Exception as exc:
                    db.fail_work_item(wid, doc_id, f"qa_{stage}", str(exc))
                    raise

            # Perspective / wording variants for top base questions in this chunk
            persp_path = Path("config/prompts/perspective_qa.txt")
            if chunk_base_qas and persp_path.exists():
                p_template = persp_path.read_text(encoding="utf-8")
                p_ver = sha256_text(p_template)[:12]
                p_wid = derive_stable_id("WI", doc_id, "qa_perspective", cid)
                p_ihash = sha256_text(evidence_block)
                if not db.is_work_item_completed(p_wid, p_ihash, f"{cfg.config_hash()}:{p_ver}"):
                    db.start_work_item(p_wid, doc_id, "qa_perspective", cid, p_ihash, f"{cfg.config_hash()}:{p_ver}")
                    try:
                        for b_idx, (bq, ba) in enumerate(chunk_base_qas[:6]):
                            p_prompt = (
                                p_template.replace("{max_variants}", str(cfg.generation.max_paraphrase_variants_per_intent))
                                .replace("{intent_description}", f"Q: {bq}\nA: {ba}")
                                .replace("{evidence_text}", evidence_block)
                            )
                            p_parsed = qwen.generate_json(p_prompt, max_new_tokens=cfg.models.qwen.max_new_tokens)
                            variants = (p_parsed or {}).get("variants", []) if isinstance(p_parsed, dict) else []
                            with db.transaction():
                                for v_idx, v in enumerate(variants):
                                    if not isinstance(v, dict):
                                        continue
                                    vq = str(v.get("question", "")).strip()
                                    va = str(v.get("answer", "")).strip()
                                    if not _is_valid_qa_text(vq, va):
                                        continue
                                    qa_id = derive_stable_id("QA", doc_id, cid, "perspective", b_idx, v_idx, vq[:60])
                                    persp = str(v.get("perspective") or "conversational")
                                    db.conn.execute(
                                        """
                                        INSERT OR IGNORE INTO qa_candidates (
                                            qa_id, document_id, stage, intent_id, evidence_group_id,
                                            question, answer, intent_type, perspective,
                                            source_fact_ids_json, source_element_ids_json, source_pages_json,
                                            prompt_version, model_revision, created_at
                                        ) VALUES (?, ?, 'perspective', NULL, ?, ?, ?, 'paraphrase', ?, ?, ?, ?, ?, ?, ?)
                                        """,
                                        (
                                            qa_id,
                                            doc_id,
                                            eg_id,
                                            vq,
                                            va,
                                            persp,
                                            json.dumps([f["fact_id"] for f in facts]),
                                            json.dumps(el_ids),
                                            json.dumps(pages),
                                            p_ver,
                                            qwen.revision,
                                            utc_now(),
                                        ),
                                    )
                                    chunk_generated += 1
                                    total_generated += 1
                        db.complete_work_item(p_wid, cid)
                    except Exception as exc:
                        db.fail_work_item(p_wid, doc_id, "qa_perspective", str(exc))
                        raise

            print(
                f"[Q&A Gen] Chunk {idx}/{total_chunks} ({cid}, p.{pages}) | "
                f"Generated in chunk: {chunk_generated} | Total Q&A generated: {total_generated}",
                flush=True,
            )

        # Cross-page Q&A pass using verified/candidate cross-page relationships
        rel_rows = db.conn.execute(
            """
            SELECT r.relationship_id, e1.page_number AS p1, e1.content_original AS c1, e1.element_id AS id1,
                   e2.page_number AS p2, e2.content_original AS c2, e2.element_id AS id2
            FROM relationships r
            JOIN elements e1 ON r.source_id = e1.element_id
            JOIN elements e2 ON r.target_id = e2.element_id
            WHERE r.document_id = ? AND r.relationship_type = 'cross_page_candidate'
            LIMIT 25
            """,
            (doc_id,),
        ).fetchall()

        cp_template = STAGE_PROMPTS["cross_page"].read_text(encoding="utf-8")
        cp_ver = sha256_text(cp_template)[:12]
        for r_idx, rr in enumerate(rel_rows, start=1):
            wid = derive_stable_id("WI", doc_id, "qa_cross_page", rr["relationship_id"])
            ev = (
                f"[Page {rr['p1']} | {rr['id1']}]: {rr['c1']}\n\n"
                f"[Page {rr['p2']} | {rr['id2']}]: {rr['c2']}"
            )
            ihash = sha256_text(ev)
            if db.is_work_item_completed(wid, ihash, f"{cfg.config_hash()}:{cp_ver}"):
                continue
            db.start_work_item(wid, doc_id, "qa_cross_page", rr["relationship_id"], ihash, f"{cfg.config_hash()}:{cp_ver}")
            parsed = qwen.generate_json(cp_template.replace("{evidence_text}", ev), max_new_tokens=400)
            pairs = (parsed or {}).get("qa_pairs", []) if isinstance(parsed, dict) else []
            cp_count = 0
            with db.transaction():
                for p_idx, item in enumerate(pairs):
                    if not isinstance(item, dict):
                        continue
                    q = str(item.get("question", "")).strip()
                    a = str(item.get("answer", "")).strip()
                    if not (q and a):
                        continue
                    qa_id = derive_stable_id("QA", doc_id, rr["relationship_id"], p_idx, q[:60])
                    pages = sorted({int(rr["p1"]), int(rr["p2"])})
                    el_ids = [rr["id1"], rr["id2"]]
                    rec = {
                        "qa_id": qa_id,
                        "chunk_id": rr["relationship_id"],
                        "stage": "cross_page",
                        "evidence_group_id": rr["relationship_id"],
                        "question": q,
                        "answer": a,
                        "intent_type": "cross_page",
                        "perspective": str(item.get("perspective") or "intermediate"),
                        "source_fact_ids": [],
                        "source_element_ids": el_ids,
                        "source_pages": pages,
                        "prompt_version": cp_ver,
                        "model_revision": qwen.revision,
                    }
                    stage_buckets["cross_page"].append(rec)
                    db.conn.execute(
                        """
                        INSERT OR IGNORE INTO qa_candidates (
                            qa_id, document_id, stage, intent_id, evidence_group_id,
                            question, answer, intent_type, perspective,
                            source_fact_ids_json, source_element_ids_json, source_pages_json,
                            prompt_version, model_revision, created_at
                        ) VALUES (?, ?, 'cross_page', NULL, ?, ?, ?, 'cross_page', ?, '[]', ?, ?, ?, ?, ?)
                        """,
                        (qa_id, doc_id, rr["relationship_id"], q, a, rec["perspective"], json.dumps(el_ids), json.dumps(pages), cp_ver, qwen.revision, utc_now()),
                    )
                    cp_count += 1
                    total_generated += 1
            db.complete_work_item(wid, rr["relationship_id"])
            print(
                f"[Q&A Gen] Cross-Page Pair {r_idx}/{len(rel_rows)} (p.{rr['p1']}<->p.{rr['p2']}) | "
                f"Generated: {cp_count} | Total Q&A generated: {total_generated}",
                flush=True,
            )
    finally:
        qwen.unload()

    for stage_name in STAGE_PROMPTS:
        rows = db.conn.execute(
            """
            SELECT qa_id, stage, evidence_group_id, question, answer, intent_type, perspective,
                   source_fact_ids_json, source_element_ids_json, source_pages_json,
                   prompt_version, model_revision
            FROM qa_candidates WHERE document_id = ? AND stage = ? ORDER BY rowid
            """,
            (doc_id, stage_name),
        ).fetchall()
        items = [
            {
                "qa_id": r["qa_id"],
                "stage": r["stage"],
                "evidence_group_id": r["evidence_group_id"],
                "question": r["question"],
                "answer": r["answer"],
                "intent_type": r["intent_type"],
                "perspective": r["perspective"],
                "source_fact_ids": json.loads(r["source_fact_ids_json"]),
                "source_element_ids": json.loads(r["source_element_ids_json"]),
                "source_pages": json.loads(r["source_pages_json"]),
                "prompt_version": r["prompt_version"],
                "model_revision": r["model_revision"],
            }
            for r in rows
        ]
        stage_buckets[stage_name] = items
        atomic_write_jsonl(cfg.paths.output_dir / "qa_candidates" / f"{stage_name}.jsonl", items)

    return {s: len(v) for s, v in stage_buckets.items()}
