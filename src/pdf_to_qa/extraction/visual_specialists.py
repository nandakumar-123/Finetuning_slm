"""Phases 2E/2F/2G/2H: Structured crop & metadata records for charts, maps, handwriting, Gantt."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pymupdf

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, sha256_text


def extract_visual_specialists(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> dict[str, int]:
    """Detect candidate charts/diagrams from vector drawings & images and preserve crops."""
    chart_dir = cfg.paths.output_dir / "chart_crops"
    chart_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = cfg.config_hash()
    counts = {"charts": 0}

    rows = db.conn.execute(
        "SELECT page_number FROM pages WHERE document_id = ? AND has_charts = 1 ORDER BY page_number",
        (doc_id,),
    ).fetchall()
    if not rows:
        return counts

    doc = pymupdf.open(str(cfg.paths.input_pdf))
    try:
        for row in rows:
            page_num = int(row["page_number"])
            wid = derive_stable_id("WI", doc_id, "visual_specialists", page_num)
            input_hash = sha256_text(f"vis:{page_num}")
            if db.is_work_item_completed(wid, input_hash, cfg_hash):
                continue

            db.start_work_item(wid, doc_id, "visual_specialists", f"page_{page_num}", input_hash, cfg_hash)
            try:
                page = doc[page_num - 1]
                chart_id = derive_stable_id("CHT", doc_id, page_num)
                crop_path = chart_dir / f"{chart_id}.png"
                pix = page.get_pixmap(dpi=150)
                pix.save(str(crop_path))

                # OpenCV line detection to record candidate axes/gridlines
                img = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
                edges = cv2.Canny(img, 50, 150)
                lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=80, maxLineGap=10)
                line_count = int(len(lines)) if lines is not None else 0

                structured = {
                    "chart_id": chart_id,
                    "page_number": page_num,
                    "asset_path": crop_path.as_posix(),
                    "detected_axis_or_grid_lines": line_count,
                    "verification_status": "needs_review",
                }
                with db.transaction():
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO charts (
                            chart_id, document_id, page_number, title, chart_type,
                            asset_path, structured_json, verification_status
                        ) VALUES (?, ?, ?, NULL, 'vector_figure_or_chart', ?, ?, 'needs_review')
                        """,
                        (chart_id, doc_id, page_num, crop_path.as_posix(), json.dumps(structured)),
                    )
                atomic_write_json(
                    cfg.paths.output_dir / "extracted" / f"page_{page_num:04d}_charts.json",
                    structured,
                )
                db.complete_work_item(wid, crop_path.as_posix())
                counts["charts"] += 1
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "visual_specialists", str(exc))
                raise
    finally:
        doc.close()

    return counts
