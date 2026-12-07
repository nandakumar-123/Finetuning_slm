"""Phase 9: Deterministic validation, Qwen judging, deduplication & live progress."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id, utc_now
from pdf_to_qa.models.qwen_runner import QwenRunner
from pdf_to_qa.utils.safety import atomic_write_jsonl

NORM_RE = re.compile(r"[^a-z0-9\s]")


def _normalize_q(text: str) -> str:
    return " ".join(NORM_RE.sub("", text.lower()).split())


def _deterministic_check(row: dict[str, Any], require_complete: bool = True) -> tuple[bool, str]:
    q = (row["question"] or "").strip()
    a = (row["answer"] or "").strip()
    if len(q) < 8 or len(a) < 8:
        return False, "too_short"
    if require_complete and len(a.split()) < 4:
        return False, "incomplete_fragment_answer"
    pages = json.loads(row["source_pages_json"])
    els = json.loads(row["source_element_ids_json"])
    if not pages or not els:
        return False, "missing_provenance"
    return True, "ok"


def validate_and_judge_qa(
    cfg: PipelineConfig,
    db: PipelineDB,
    doc_id: str,
    qwen: QwenRunner,
    judge_prompt_path: Path = Path("config/prompts/qa_judge.txt"),
) -> dict[str, int]:
    """Validate, judge, and deduplicate Q&A candidates with live terminal progress."""
    judge_template = judge_prompt_path.read_text(encoding="utf-8")
    candidates = db.conn.execute(
        """
        SELECT qa_id, stage, evidence_group_id, question, answer, intent_type, perspective,
               source_fact_ids_json, source_element_ids_json, source_pages_json
        FROM qa_candidates
        WHERE document_id = ?
        ORDER BY rowid
        """,
        (doc_id,),
    ).fetchall()

    counts = {"PASS": 0, "REJECT": 0, "REVIEW": 0, "INSUFFICIENT_EVIDENCE": 0, "DUPLICATE": 0}
    seen_norm_q: dict[str, str] = {}

    # Load already-evaluated records so interrupted runs resume cleanly
    existing_evals = db.conn.execute(
        """
        SELECT e.qa_id, e.status, c.question, c.is_duplicate
        FROM qa_evaluations e
        JOIN qa_candidates c ON e.qa_id = c.qa_id
        WHERE e.document_id = ?
        """,
        (doc_id,),
    ).fetchall()
    evaluated_ids: set[str] = set()
    for ev in existing_evals:
        evaluated_ids.add(ev["qa_id"])
        st = ev["status"]
        if st in counts:
            counts[st] += 1
        if ev["is_duplicate"]:
            counts["DUPLICATE"] += 1
        else:
            seen_norm_q[_normalize_q(ev["question"])] = ev["qa_id"]

    pending_candidates = [c for c in candidates if c["qa_id"] not in evaluated_ids]
    total = len(pending_candidates)
    print(
        f"\n=== Starting Q&A Validation & Judging ({total} pending, {len(evaluated_ids)} already evaluated) ===",
        flush=True,
    )

    if pending_candidates:
        qwen.load()
    try:
        # First pass: handle duplicates and deterministic failures immediately without LLM calls
        llm_queue: list[dict[str, Any]] = []
        for idx, cand in enumerate(pending_candidates, start=1):
            qa_id = cand["qa_id"]
            norm_q = _normalize_q(cand["question"])

            if norm_q in seen_norm_q:
                with db.transaction():
                    db.conn.execute(
                        "UPDATE qa_candidates SET is_duplicate = 1, duplicate_of_qa_id = ? WHERE qa_id = ?",
                        (seen_norm_q[norm_q], qa_id),
                    )
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO qa_evaluations (
                            eval_id, qa_id, document_id, status, deterministic_ok, judge_status, reason, evaluated_at
                        ) VALUES (?, ?, ?, 'REJECT', 1, 'REJECT', 'normalized_duplicate', ?)
                        """,
                        (derive_stable_id("EVAL", qa_id), qa_id, doc_id, utc_now()),
                    )
                counts["DUPLICATE"] += 1
                counts["REJECT"] += 1
                continue

            seen_norm_q[norm_q] = qa_id
            det_ok, det_reason = _deterministic_check(dict(cand), cfg.generation.require_complete_sentence)
            if not det_ok:
                with db.transaction():
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO qa_evaluations (
                            eval_id, qa_id, document_id, status, deterministic_ok, judge_status, reason, evaluated_at
                        ) VALUES (?, ?, ?, 'REJECT', 0, 'SKIPPED', ?, ?)
                        """,
                        (derive_stable_id("EVAL", qa_id), qa_id, doc_id, f"deterministic_fail:{det_reason}", utc_now()),
                    )
                counts["REJECT"] += 1
                continue
            llm_queue.append(dict(cand))

        # Second pass: batch-judge 5 Q&As per API call (grouped by chunk/evidence_group_id)
        batch_size = 5
        processed_llm = 0
        for b_start in range(0, len(llm_queue), batch_size):
            batch = llm_queue[b_start : b_start + batch_size]
            # Load combined evidence for this batch
            all_el_ids: list[str] = []
            for c_item in batch:
                all_el_ids.extend(json.loads(c_item["source_element_ids_json"]))
            all_el_ids = list(dict.fromkeys(all_el_ids))
            placeholders = ",".join("?" for _ in all_el_ids)
            el_rows = db.conn.execute(
                f"SELECT element_id, page_number, content_original, model_description FROM elements WHERE element_id IN ({placeholders})",
                all_el_ids,
            ).fetchall()
            ev_text = "\n".join(
                f"[{r['element_id']} p.{r['page_number']}]: {r['content_original'] or r['model_description'] or ''}"
                for r in el_rows
            )

            items_block = "\n".join(
                f"{i + 1}. ID={c_item['qa_id']}\n   Q: {c_item['question']}\n   A: {c_item['answer']}"
                for i, c_item in enumerate(batch)
            )
            batch_prompt = (
                "You are a strict evidence-grounded Q&A judge. Evaluate each Q&A pair below against ONLY the Evidence.\n"
                "Allowed statuses: PASS, REJECT, REVIEW, INSUFFICIENT_EVIDENCE.\n"
                "Mark REJECT if the question is vague/meaningless without context (e.g. 'What is that?') or trivial boilerplate not useful for training.\n"
                "Output ONLY valid JSON:\n"
                '{"results": [{"qa_id": "QA_...", "status": "PASS|REJECT|REVIEW|INSUFFICIENT_EVIDENCE", "reason": "string"}]}\n\n'
                f"Evidence:\n{ev_text}\n\n"
                f"Candidates:\n{items_block}"
            )
            batch_resp = qwen.generate_json(batch_prompt, max_new_tokens=500) or {}
            verdicts_map: dict[str, dict[str, Any]] = {}
            for v in batch_resp.get("results", []) if isinstance(batch_resp, dict) else []:
                if isinstance(v, dict) and v.get("qa_id"):
                    verdicts_map[str(v["qa_id"])] = v

            for cand in batch:
                qa_id = cand["qa_id"]
                v = verdicts_map.get(qa_id, {})
                raw_status = str(v.get("status", "REVIEW")).upper()
                if raw_status not in ("PASS", "REJECT", "REVIEW", "INSUFFICIENT_EVIDENCE"):
                    raw_status = "REVIEW"
                status = raw_status
                judge_status = raw_status
                reason = str(v.get("reason") or "judge_evaluated")

                # Up to 2 repair attempts if REJECT/REVIEW/INSUFFICIENT_EVIDENCE
                cur_q, cur_a = cand["question"], cand["answer"]
                for repair_attempt in range(1, 3):
                    if status == "PASS":
                        break
                    print(
                        f"[Q&A Repair] Attempt {repair_attempt}/2 ({qa_id}) | Reason: {reason}",
                        flush=True,
                    )
                    repair_prompt = (
                        f"Fix this Q&A pair so it is 100% grounded in the Evidence below.\n"
                        f"Rejection/Review Reason: {reason}\n\n"
                        f"Evidence:\n{ev_text}\n\n"
                        f"Original Question: {cur_q}\nOriginal Answer: {cur_a}\n\n"
                        f"Output ONLY valid JSON: {{\"question\": \"...\", \"answer\": \"...\"}}"
                    )
                    repaired = qwen.generate_json(repair_prompt, max_new_tokens=300) or {}
                    rq = str(repaired.get("question", "")).strip()
                    ra = str(repaired.get("answer", "")).strip()
                    if not (rq and ra):
                        break
                    cur_q, cur_a = rq, ra
                    rejudge_prompt = (
                        judge_template.replace("{evidence_text}", ev_text)
                        .replace("{question}", cur_q)
                        .replace("{answer}", cur_a)
                    )
                    rejudged = qwen.generate_json(rejudge_prompt, max_new_tokens=200) or {}
                    r_status = str(rejudged.get("status", "REVIEW")).upper()
                    if r_status not in ("PASS", "REJECT", "REVIEW", "INSUFFICIENT_EVIDENCE"):
                        r_status = "REVIEW"
                    status = r_status
                    judge_status = r_status
                    reason = str(rejudged.get("reason") or reason)
                    print(
                        f"[Q&A Repair] Result ({qa_id}) -> {status} ({reason})",
                        flush=True,
                    )
                    if status == "PASS":
                        with db.transaction():
                            db.conn.execute(
                                "UPDATE qa_candidates SET question = ?, answer = ? WHERE qa_id = ?",
                                (cur_q, cur_a, qa_id),
                            )
                        break

                with db.transaction():
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO qa_evaluations (
                            eval_id, qa_id, document_id, status, deterministic_ok, judge_status, reason, evaluated_at
                        ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                        """,
                        (derive_stable_id("EVAL", qa_id), qa_id, doc_id, status, judge_status, reason, utc_now()),
                    )
                counts[status] += 1
                processed_llm += 1

            print(
                f"[Q&A Val] Batch {min(b_start + batch_size, len(llm_queue))}/{len(llm_queue)} | "
                f"PASS: {counts['PASS']} | REVIEW: {counts['REVIEW']} | "
                f"REJECT: {counts['REJECT']} (Dup: {counts['DUPLICATE']}) | "
                f"INSUFF: {counts['INSUFFICIENT_EVIDENCE']}",
                flush=True,
            )
    finally:
        qwen.unload()

    # Export all evaluation buckets from SQLite so resumed runs include prior evaluations
    for status_name, fname in [
        ("PASS", "pass.jsonl"),
        ("REJECT", "reject.jsonl"),
        ("REVIEW", "review.jsonl"),
        ("INSUFFICIENT_EVIDENCE", "insufficient_evidence.jsonl"),
    ]:
        rows = db.conn.execute(
            """
            SELECT c.qa_id, c.stage, c.evidence_group_id, c.question, c.answer,
                   c.intent_type, c.perspective, c.source_pages_json, e.status, e.reason
            FROM qa_candidates c
            JOIN qa_evaluations e ON c.qa_id = e.qa_id
            WHERE c.document_id = ? AND e.status = ?
            ORDER BY c.rowid
            """,
            (doc_id, status_name),
        ).fetchall()
        atomic_write_jsonl(
            cfg.paths.output_dir / "evaluation" / fname,
            [dict(r) for r in rows],
        )
    return counts
