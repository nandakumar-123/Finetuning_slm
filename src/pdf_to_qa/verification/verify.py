"""Phase 4: Deterministic text, date, and numeric verification."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from dateutil import parser as date_parser

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB
from pdf_to_qa.utils.safety import atomic_write_json

NUM_UNIT_RE = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(kW|MW|V|A|Ah|kWh|kg|mm|cm|m|km|ms|s|Hz|%|bar|psi|Nm|rpm|W)\b")
DATE_CANDIDATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")


def normalize_element_text(text: str) -> dict[str, Any]:
    """Extract normalized numbers (Decimal) and dates without overwriting original text."""
    numbers: list[dict[str, str]] = []
    for val_str, unit in NUM_UNIT_RE.findall(text):
        clean_num = val_str.replace(",", "")
        try:
            dec = str(Decimal(clean_num))
            numbers.append({"value": dec, "unit": unit, "raw": f"{val_str} {unit}"})
        except InvalidOperation:
            pass

    dates: list[str] = []
    for d_str in DATE_CANDIDATE_RE.findall(text):
        try:
            dt = date_parser.parse(d_str, fuzzy=False)
            dates.append(dt.date().isoformat())
        except Exception:
            pass

    normalized = " ".join(text.split())
    return {
        "normalized_text": normalized,
        "numbers": numbers,
        "dates": dates,
    }


def run_verification(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> dict[str, int]:
    """Verify extracted elements deterministically without altering content_original."""
    rows = db.conn.execute(
        "SELECT element_id, element_type, content_original, confidence, verification_status FROM elements WHERE document_id = ?",
        (doc_id,),
    ).fetchall()

    counts = {"verified": 0, "needs_review": 0, "rejected": 0}
    verified_records: list[dict[str, Any]] = []

    with db.transaction():
        for row in rows:
            el_id = row["element_id"]
            orig = row["content_original"] or ""
            meta = normalize_element_text(orig)
            vstatus = row["verification_status"] or "verified"
            reason = "deterministic_ok"

            if row["element_type"] == "ocr_block" and (row["confidence"] or 0.0) < 0.85:
                vstatus = "needs_review"
                reason = "low_ocr_confidence"
            elif row["element_type"] == "image":
                vstatus = "needs_review"
                reason = "visual_annotation"
            elif not orig.strip():
                vstatus = "needs_review"
                reason = "empty_content"

            counts[vstatus] = counts.get(vstatus, 0) + 1
            db.conn.execute(
                """
                UPDATE elements
                SET content_normalized = ?, verification_status = ?, verification_reason = ?
                WHERE element_id = ?
                """,
                (meta["normalized_text"], vstatus, reason, el_id),
            )
            verified_records.append(
                {
                    "element_id": el_id,
                    "verification_status": vstatus,
                    "reason": reason,
                    "numbers": meta["numbers"],
                    "dates": meta["dates"],
                }
            )

    atomic_write_json(cfg.paths.output_dir / "verified" / "verification_summary.json", counts)
    return counts
