"""Phase 2C: Embedded image & diagram extraction + resumable SmolVLM2-256M annotation."""

from __future__ import annotations

from typing import Any

import pymupdf
from PIL import Image

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import (
    atomic_write_json,
    check_memory_safe,
    release_memory,
    sha256_file,
    sha256_text,
)


def extract_images_and_diagrams(
    cfg: PipelineConfig,
    db: PipelineDB,
    doc_id: str,
    run_vlm: bool = True,
) -> int:
    """Extract embedded images with PyMuPDF and resumably annotate with SmolVLM2."""
    img_dir = cfg.paths.output_dir / "extracted_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = cfg.config_hash()
    extracted_count = 0

    doc = pymupdf.open(str(cfg.paths.input_pdf))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            wid = derive_stable_id("WI", doc_id, "images", page_num)
            imgs = page.get_images(full=True)
            input_hash = sha256_text(f"images:{page_num}:{len(imgs)}")
            if db.is_work_item_completed(wid, input_hash, cfg_hash):
                continue

            db.start_work_item(wid, doc_id, "images", f"page_{page_num}", input_hash, cfg_hash)
            try:
                page_recs: list[dict[str, Any]] = []
                with db.transaction():
                    seen_xrefs: set[int] = set()
                    for img_idx, img_info in enumerate(imgs):
                        xref = img_info[0]
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)
                        base = doc.extract_image(xref)
                        if not base or not base.get("image"):
                            continue
                        ext = base.get("ext", "png")
                        el_id = derive_stable_id("IMG", doc_id, page_num, xref, img_idx)
                        out_img = img_dir / f"{el_id}.{ext}"
                        out_img.write_bytes(base["image"])

                        w, h = int(base.get("width", 0)), int(base.get("height", 0))
                        if w < 40 or h < 40:
                            continue

                        asset_id = derive_stable_id("AST", doc_id, el_id)
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO assets (
                                asset_id, document_id, page_number, asset_type, file_path,
                                width, height, sha256
                            ) VALUES (?, ?, ?, 'image', ?, ?, ?, ?)
                            """,
                            (asset_id, doc_id, page_num, out_img.as_posix(), w, h, sha256_file(out_img)),
                        )
                        rec = {
                            "element_id": el_id,
                            "page_number": page_num,
                            "asset_path": out_img.as_posix(),
                            "width": w,
                            "height": h,
                        }
                        page_recs.append(rec)
                        extracted_count += 1

                        db.conn.execute(
                            """
                            INSERT OR IGNORE INTO elements (
                                element_id, document_id, page_number, element_type,
                                content_original, model_description, source_method,
                                asset_path, extraction_status, verification_status
                            ) VALUES (?, ?, ?, 'image', '', NULL, 'pymupdf_image', ?, 'complete', 'needs_review')
                            """,
                            (el_id, doc_id, page_num, out_img.as_posix()),
                        )

                out_file = cfg.paths.output_dir / "extracted" / f"page_{page_num:04d}_images.json"
                atomic_write_json(out_file, {"page_number": page_num, "images": page_recs})
                db.complete_work_item(wid, str(out_file))
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "images", str(exc))
                raise
    finally:
        doc.close()

    # Resumable SmolVLM2 annotation: query all unannotated images from SQLite
    if run_vlm and cfg.models.vision.path.exists():
        _annotate_pending_images_with_smolvlm(cfg, db, doc_id)

    total_imgs = db.conn.execute(
        "SELECT COUNT(*) FROM elements WHERE document_id = ? AND element_type = 'image'",
        (doc_id,),
    ).fetchone()[0]
    return int(total_imgs)


def _annotate_pending_images_with_smolvlm(
    cfg: PipelineConfig, db: PipelineDB, doc_id: str
) -> None:
    pending = db.conn.execute(
        """
        SELECT element_id, page_number, asset_path
        FROM elements
        WHERE document_id = ? AND element_type = 'image' AND model_description IS NULL
        ORDER BY page_number, rowid
        """,
        (doc_id,),
    ).fetchall()
    if not pending:
        return

    check_memory_safe(
        min_free_ram_mb=cfg.execution.min_free_ram_mb,
        max_ram_percent=cfg.execution.max_ram_percent,
        context="smolvlm_load",
    )
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = str(cfg.models.vision.path)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.float32,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    max_side = cfg.models.vision.max_image_size
    cfg_hash = cfg.config_hash()

    try:
        for idx, row in enumerate(pending, start=1):
            el_id = row["element_id"]
            wid = derive_stable_id("WI", doc_id, "vlm_image", el_id)
            ihash = sha256_text(f"{el_id}:{row['asset_path']}")
            if db.is_work_item_completed(wid, ihash, cfg_hash):
                continue

            check_memory_safe(
                min_free_ram_mb=cfg.execution.min_free_ram_mb,
                max_ram_percent=cfg.execution.max_ram_percent,
                context=f"smolvlm_{el_id}",
            )
            db.start_work_item(wid, doc_id, "vlm_image", el_id, ihash, cfg_hash)
            try:
                img = Image.open(row["asset_path"]).convert("RGB")
                img.thumbnail((max_side, max_side))
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": (
                                    "Describe ONLY what is visibly shown in this technical diagram or figure: "
                                    "labels, components, connections, axes, or unreadable areas. Do not guess."
                                ),
                            },
                        ],
                    }
                ]
                prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = processor(text=prompt, images=[img], return_tensors="pt")
                with torch.no_grad():
                    out_ids = model.generate(**inputs, max_new_tokens=cfg.models.vision.max_new_tokens)
                gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
                desc = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

                with db.transaction():
                    db.conn.execute(
                        """
                        UPDATE elements
                        SET model_description = ?, verification_status = 'needs_review',
                            verification_reason = 'vlm_annotation_requires_review'
                        WHERE element_id = ?
                        """,
                        (desc, el_id),
                    )
                db.complete_work_item(wid, row["asset_path"])
                print(
                    f"[Images VLM] Annotated {idx}/{len(pending)} ({el_id}, p.{row['page_number']})",
                    flush=True,
                )
            except Exception as exc:
                db.fail_work_item(wid, doc_id, "vlm_image", str(exc))
                raise
    finally:
        release_memory(model, processor)
