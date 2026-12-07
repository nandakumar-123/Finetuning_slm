"""Phase 2B: Table extraction with PyMuPDF + table crop preservation."""

from __future__ import annotations

import json
from typing import Any

import pymupdf

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, sha256_text


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    norm_rows = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(c.replace("\n", " ").strip() for c in norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = [
        "| " + " | ".join(c.replace("\n", " ").strip() for c in r) + " |"
        for r in norm_rows[1:]
    ]
    return "\n".join([header, sep, *body])


def extract_tables(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> int:
    """Extract tables per page using PyMuPDF find_tables() and save table crops."""
    pdf_path = cfg.paths.input_pdf
    cfg_hash = cfg.config_hash()
    crops_dir = cfg.paths.output_dir / "table_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    total_tables = 0

    doc = pymupdf.open(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            wid = derive_stable_id("WI", doc_id, "tables", page_num)
            input_hash = sha256_text(f"tables:{page_num}")
            if db.is_work_item_completed(wid, input_hash, cfg_hash):
                continue

            db.start_work_item(wid, doc_id, "tables", f"page_{page_num}", input_hash, cfg_hash)
            try:
                finder = page.find_tables()
                tables_list = finder.tables if finder else []
                page_records: list[dict[str, Any]] = []

                with db.transaction():
                    for t_idx, tbl in enumerate(tables_list):
                        raw_rows = tbl.extract() or []
                        clean_rows = [[(c or "").strip() for c in row] for row in raw_rows]
                        if not clean_rows:
                            continue

                        table_id = derive_stable_id("TBL", doc_id, page_num, t_idx)
                        bbox = [round(float(v), 2) for v in tbl.bbox]
                        crop_path = crops_dir / f"{table_id}.png"
                        pix = page.get_pixmap(clip=pymupdf.Rect(tbl.bbox), dpi=150)
                        pix.save(str(crop_path))

                        headers = clean_rows[0] if clean_rows else []
                        md = _table_to_markdown(clean_rows)
                        structured = {
                            "table_id": table_id,
                            "page_number": page_num,
                            "bbox": bbox,
                            "num_rows": len(clean_rows),
                            "num_cols": max((len(r) for r in clean_rows), default=0),
                            "headers": headers,
                            "rows": clean_rows,
                            "asset_path": crop_path.as_posix(),
                        }
                        page_records.append(structured)

                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO tables (
                                table_id, document_id, page_number, caption, num_rows, num_cols,
                                headers_json, markdown_text, structured_json, asset_path, verification_status
                            ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, 'verified')
                            """,
                            (
                                table_id,
                                doc_id,
                                page_num,
                                structured["num_rows"],
                                structured["num_cols"],
                                json.dumps(headers, ensure_ascii=False),
                                md,
                                json.dumps(structured, ensure_ascii=False),
                                crop_path.as_posix(),
                            ),
                        )

                        for r_idx, row in enumerate(clean_rows):
                            for c_idx, cell_text in enumerate(row):
                                cell_id = derive_stable_id("CELL", table_id, r_idx, c_idx)
                                db.conn.execute(
                                    """
                                    INSERT OR REPLACE INTO table_cells (
                                        cell_id, table_id, row_idx, col_idx, is_header, text_original
                                    ) VALUES (?, ?, ?, ?, ?, ?)
                                    """,
                                    (cell_id, table_id, r_idx, c_idx, 1 if r_idx == 0 else 0, cell_text),
                                )

                        el_id = derive_stable_id("EL", doc_id, page_num, "table", t_idx)
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO elements (
                                element_id, document_id, page_number, element_type,
                                content_original, source_method, bbox_json, asset_path,
                                extraction_status, verification_status
                            ) VALUES (?, ?, ?, 'table', ?, 'pymupdf_table', ?, ?, 'complete', 'verified')
                            """,
                            (
                                el_id,
                                doc_id,
                                page_num,
                                md,
                                json.dumps(bbox),
                                crop_path.as_posix(),
                            ),
                        )
                        total_tables += 1

                out_file = cfg.paths.output_dir / "extracted" / f"page_{page_num:04d}_tables.json"
                atomic_write_json(out_file, {"page_number": page_num, "tables": page_records})
                db.complete_work_item(wid, str(out_file))
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "tables", str(exc))
                raise
    finally:
        doc.close()

    return total_tables
