"""Phase 2A: Native PDF text extraction with PyMuPDF preserving structure & coordinates."""

from __future__ import annotations

import json
import re
from statistics import median
from typing import Any

import pymupdf

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, sha256_text

LIST_PREFIX_RE = re.compile(r"^(?:[\u2022\-\*]|\d+[\.\)]|[a-zA-Z][\.\)])\s+")


def _classify_block(
    text: str,
    avg_font_size: float,
    body_font_size: float,
    bbox: list[float],
    page_height: float,
    is_bold: bool,
) -> str:
    y0, y1 = bbox[1], bbox[3]
    if y1 < page_height * 0.06 and len(text) < 100:
        return "header"
    if y0 > page_height * 0.93 and len(text) < 100:
        return "footer"
    if LIST_PREFIX_RE.match(text):
        return "list"
    if (avg_font_size >= body_font_size * 1.18 or (is_bold and avg_font_size >= body_font_size * 1.05)) and len(text) < 160:
        return "heading"
    return "paragraph"


def extract_native_text_pages(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> int:
    """Extract structured native text elements page-by-page with idempotent work items."""
    pdf_path = cfg.paths.input_pdf
    cfg_hash = cfg.config_hash()
    extracted_count = 0

    doc = pymupdf.open(str(pdf_path))
    try:
        current_heading = "Document Root"
        current_section_id = derive_stable_id("SEC", doc_id, current_heading)

        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            wid = derive_stable_id("WI", doc_id, "native_text", page_num)
            page_dict = page.get_text("dict", sort=True)
            input_hash = sha256_text(f"{page_num}:{len(page_dict.get('blocks', []))}")

            if db.is_work_item_completed(wid, input_hash, cfg_hash):
                extracted_count += 1
                continue

            db.start_work_item(wid, doc_id, "native_text", f"page_{page_num}", input_hash, cfg_hash)
            try:
                font_sizes: list[float] = []
                raw_blocks: list[dict[str, Any]] = []
                for blk in page_dict.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    lines_text: list[str] = []
                    blk_sizes: list[float] = []
                    bold_flags: list[bool] = []
                    for line in blk.get("lines", []):
                        spans_text: list[str] = []
                        for span in line.get("spans", []):
                            stxt = span.get("text", "")
                            if stxt.strip():
                                spans_text.append(stxt)
                                sz = float(span.get("size", 10.0))
                                blk_sizes.append(sz)
                                font_sizes.append(sz)
                                bold_flags.append(bool(span.get("flags", 0) & 16))
                        if spans_text:
                            lines_text.append(" ".join(spans_text).strip())
                    full_text = " ".join(lines_text).strip()
                    if not full_text:
                        continue
                    raw_blocks.append(
                        {
                            "text": full_text,
                            "bbox": [round(float(v), 2) for v in blk.get("bbox", [0, 0, 0, 0])],
                            "avg_size": sum(blk_sizes) / len(blk_sizes) if blk_sizes else 10.0,
                            "is_bold": (sum(bold_flags) / len(bold_flags) > 0.5) if bold_flags else False,
                        }
                    )

                body_size = median(font_sizes) if font_sizes else 10.0
                page_elements: list[dict[str, Any]] = []

                with db.transaction():
                    for b_idx, blk in enumerate(raw_blocks):
                        etype = _classify_block(
                            blk["text"],
                            blk["avg_size"],
                            body_size,
                            blk["bbox"],
                            float(page.rect.height),
                            blk["is_bold"],
                        )
                        if etype == "heading":
                            current_heading = blk["text"]
                            current_section_id = derive_stable_id("SEC", doc_id, current_heading)

                        el_id = derive_stable_id("EL", doc_id, page_num, "native", b_idx, blk["text"][:40])
                        rec = {
                            "element_id": el_id,
                            "document_id": doc_id,
                            "page_number": page_num,
                            "element_type": etype,
                            "content_original": blk["text"],
                            "source_method": "pymupdf",
                            "bbox": blk["bbox"],
                            "section_id": current_section_id,
                            "heading_path": current_heading,
                            "extraction_status": "complete",
                            "verification_status": "verified",
                        }
                        page_elements.append(rec)
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO elements (
                                element_id, document_id, page_number, element_type,
                                content_original, source_method, bbox_json, section_id,
                                heading_path, extraction_status, verification_status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete', 'verified')
                            """,
                            (
                                el_id,
                                doc_id,
                                page_num,
                                etype,
                                blk["text"],
                                "pymupdf",
                                json.dumps(blk["bbox"]),
                                current_section_id,
                                current_heading,
                            ),
                        )

                out_file = cfg.paths.output_dir / "extracted" / f"page_{page_num:04d}_native.json"
                atomic_write_json(out_file, {"page_number": page_num, "elements": page_elements})
                db.complete_work_item(wid, str(out_file))
                extracted_count += 1
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "native_text", str(exc))
                raise
    finally:
        doc.close()

    return extracted_count
