"""Phase 0 (Preflight) and Phase 1 (PDF Inventory) using PyMuPDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import check_memory_safe, sha256_file


def run_preflight_and_inventory(cfg: PipelineConfig, db: PipelineDB) -> tuple[str, int]:
    """Validate PDF, register document identity, and build per-page inventory."""
    pdf_path = cfg.paths.input_pdf
    if not pdf_path.exists():
        raise FileNotFoundError(f"Input PDF not found: {pdf_path}")

    check_memory_safe(
        min_free_ram_mb=cfg.execution.min_free_ram_mb,
        max_ram_percent=cfg.execution.max_ram_percent,
        context="preflight",
    )

    pdf_hash = sha256_file(pdf_path)
    doc_id = derive_stable_id("DOC", pdf_hash)
    file_size = pdf_path.stat().st_size

    doc = pymupdf.open(str(pdf_path))
    try:
        page_count = len(doc)
        metadata = {k: str(v) for k, v in (doc.metadata or {}).items()}
        db.register_document(
            document_id=doc_id,
            file_path=str(pdf_path),
            sha256=pdf_hash,
            file_size_bytes=file_size,
            page_count=page_count,
            metadata=metadata,
            config_hash=cfg.config_hash(),
        )

        with db.transaction():
            for idx in range(page_count):
                page = doc[idx]
                page_num = idx + 1
                page_id = derive_stable_id("PAGE", doc_id, page_num)
                text = page.get_text("text") or ""
                char_count = len(text.strip())
                images = page.get_images(full=True)
                drawings = page.get_drawings()
                try:
                    tables = page.find_tables()
                    table_count = len(tables.tables) if tables else 0
                except Exception:
                    table_count = 0

                needs_ocr = 1 if (char_count < 30 and (len(images) > 0 or len(drawings) > 5)) else 0
                has_tables = 1 if table_count > 0 else 0
                has_charts = 1 if (len(drawings) > 25 and len(images) >= 0) else 0

                inv = {
                    "page_number": page_num,
                    "width": round(page.rect.width, 2),
                    "height": round(page.rect.height, 2),
                    "rotation": page.rotation,
                    "native_char_count": char_count,
                    "embedded_image_count": len(images),
                    "drawing_count": len(drawings),
                    "detected_table_count": table_count,
                    "needs_ocr": bool(needs_ocr),
                }
                db.conn.execute(
                    """
                    INSERT INTO pages (
                        page_id, document_id, page_number, width, height, rotation,
                        native_char_count, embedded_image_count, needs_ocr, has_tables,
                        has_charts, inventory_json, extraction_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'inventoried')
                    ON CONFLICT(document_id, page_number) DO UPDATE SET
                        native_char_count = excluded.native_char_count,
                        embedded_image_count = excluded.embedded_image_count,
                        needs_ocr = excluded.needs_ocr,
                        has_tables = excluded.has_tables,
                        has_charts = excluded.has_charts,
                        inventory_json = excluded.inventory_json
                    """,
                    (
                        page_id,
                        doc_id,
                        page_num,
                        float(page.rect.width),
                        float(page.rect.height),
                        int(page.rotation),
                        char_count,
                        len(images),
                        needs_ocr,
                        has_tables,
                        has_charts,
                        json.dumps(inv),
                    ),
                )
    finally:
        doc.close()

    return doc_id, page_count
