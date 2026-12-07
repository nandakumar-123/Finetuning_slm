"""Phase 2D: Scanned page rendering, OpenCV preprocessing, and PaddleOCR."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, check_memory_safe, release_memory, sha256_text


def _preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=7)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def extract_scanned_pages_ocr(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> int:
    """Run PaddleOCR on pages flagged as needing OCR, one page at a time."""
    rows = db.conn.execute(
        "SELECT page_number FROM pages WHERE document_id = ? AND needs_ocr = 1 ORDER BY page_number",
        (doc_id,),
    ).fetchall()
    if not rows:
        return 0

    check_memory_safe(
        min_free_ram_mb=cfg.execution.min_free_ram_mb,
        max_ram_percent=cfg.execution.max_ram_percent,
        context="paddleocr_load",
    )
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["FLAGS_use_mkldnn"] = "0"
    # Import torch first on Windows to avoid OpenMP shm.dll load-order conflict
    import torch  # noqa: F401
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        lang="en",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    page_img_dir = cfg.paths.output_dir / "page_images"
    page_img_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = cfg.config_hash()
    processed = 0

    doc = pymupdf.open(str(cfg.paths.input_pdf))
    try:
        for row in rows:
            page_num = int(row["page_number"])
            wid = derive_stable_id("WI", doc_id, "ocr", page_num)
            input_hash = sha256_text(f"ocr:{page_num}")
            if db.is_work_item_completed(wid, input_hash, cfg_hash):
                processed += 1
                continue

            check_memory_safe(
                min_free_ram_mb=cfg.execution.min_free_ram_mb,
                max_ram_percent=cfg.execution.max_ram_percent,
                context=f"ocr_page_{page_num}",
            )
            db.start_work_item(wid, doc_id, "ocr", f"page_{page_num}", input_hash, cfg_hash)
            try:
                page = doc[page_num - 1]
                pix = page.get_pixmap(dpi=180)
                img_path = page_img_dir / f"page_{page_num:04d}.png"
                pix.save(str(img_path))

                img_bgr = cv2.imread(str(img_path))
                prepped = _preprocess_for_ocr(img_bgr)
                result = ocr.predict(prepped) if hasattr(ocr, "predict") else ocr.ocr(prepped)

                ocr_blocks: list[dict[str, Any]] = []
                # Handle both PaddleOCR 3.x predict() dict output and 2.x list output
                if isinstance(result, list) and result:
                    first = result[0]
                    if isinstance(first, dict) and "rec_texts" in first:
                        texts = first.get("rec_texts", [])
                        scores = first.get("rec_scores", [])
                        polys = first.get("dt_polys", [])
                        for i, txt in enumerate(texts):
                            conf = float(scores[i]) if i < len(scores) else 0.0
                            poly = polys[i].tolist() if i < len(polys) and hasattr(polys[i], "tolist") else []
                            ocr_blocks.append({"text": str(txt), "confidence": conf, "poly": poly})
                    elif isinstance(first, list):
                        for item in first:
                            if len(item) >= 2 and isinstance(item[1], (list, tuple)):
                                ocr_blocks.append(
                                    {"text": str(item[1][0]), "confidence": float(item[1][1]), "poly": item[0]}
                                )

                with db.transaction():
                    for b_idx, blk in enumerate(ocr_blocks):
                        txt = blk["text"].strip()
                        if not txt:
                            continue
                        conf = blk["confidence"]
                        vstatus = "verified" if conf >= 0.85 else "needs_review"
                        el_id = derive_stable_id("EL", doc_id, page_num, "ocr", b_idx, txt[:30])
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO elements (
                                element_id, document_id, page_number, element_type,
                                content_original, source_method, bbox_json, confidence,
                                asset_path, extraction_status, verification_status
                            ) VALUES (?, ?, ?, 'ocr_block', ?, 'paddleocr', ?, ?, ?, 'complete', ?)
                            """,
                            (
                                el_id,
                                doc_id,
                                page_num,
                                txt,
                                json.dumps(blk["poly"]),
                                conf,
                                img_path.as_posix(),
                                vstatus,
                            ),
                        )

                out_file = cfg.paths.output_dir / "extracted" / f"page_{page_num:04d}_ocr.json"
                atomic_write_json(out_file, {"page_number": page_num, "ocr_blocks": ocr_blocks})
                db.complete_work_item(wid, str(out_file))
                processed += 1
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "ocr", str(exc))
                raise
    finally:
        doc.close()
        release_memory(ocr)

    return processed
