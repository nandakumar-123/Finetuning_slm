"""Phase 6: Hybrid structure-aware chunking with spaCy sentence splitting & Qwen tokenizer."""

from __future__ import annotations

import json
from typing import Any

import spacy

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, atomic_write_jsonl


class TokenCounter:
    """Count tokens using the local Qwen2.5-0.5B-Instruct tokenizer (fallback to word estimate in unit tests)."""

    def __init__(self, model_path: Any) -> None:
        self._tokenizer = None
        if model_path and (model_path / "tokenizer.json").exists():
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    def count(self, text: str) -> int:
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        return max(1, int(len(text.split()) * 1.3))


def build_hybrid_chunks(cfg: PipelineConfig, db: PipelineDB, doc_id: str) -> int:
    """Group verified elements into structure-aware chunks (target ~500 Qwen tokens)."""
    rows = db.conn.execute(
        """
        SELECT element_id, page_number, element_type, content_original, model_description,
               heading_path, verification_status
        FROM elements
        WHERE document_id = ? AND verification_status != 'rejected'
          AND element_type NOT IN ('header', 'footer')
        ORDER BY page_number, rowid
        """,
        (doc_id,),
    ).fetchall()

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    tok_counter = TokenCounter(cfg.models.qwen.path)

    target_tokens = cfg.chunking.target_tokens
    overlap_tokens = cfg.chunking.overlap_tokens
    config_ver = f"t{target_tokens}_o{overlap_tokens}"

    chunks: list[dict[str, Any]] = []
    buf_texts: list[str] = []
    buf_el_ids: list[str] = []
    buf_pages: list[int] = []
    buf_heading = "Document Root"
    buf_tokens = 0

    def flush_buffer(chunk_type: str = "narrative") -> None:
        nonlocal buf_texts, buf_el_ids, buf_pages, buf_tokens
        if not buf_texts:
            return
        content = "\n".join(buf_texts).strip()
        if not content:
            buf_texts, buf_el_ids, buf_pages, buf_tokens = [], [], [], 0
            return
        pages_sorted = sorted(set(buf_pages))
        cid = derive_stable_id("CHK", doc_id, len(chunks), pages_sorted[0], content[:40])
        chunks.append(
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "chunk_type": chunk_type,
                "heading_path": buf_heading,
                "page_numbers": pages_sorted,
                "source_element_ids": list(dict.fromkeys(buf_el_ids)),
                "related_ids": [],
                "parent_chunk_id": None,
                "token_count": tok_counter.count(content),
                "content": content,
                "config_version": config_ver,
            }
        )
        # Keep overlap from tail if narrative
        if chunk_type == "narrative" and overlap_tokens > 0 and len(buf_texts) > 1:
            tail = buf_texts[-1]
            if tok_counter.count(tail) <= overlap_tokens * 2:
                buf_texts = [tail]
                buf_el_ids = [buf_el_ids[-1]]
                buf_pages = [buf_pages[-1]]
                buf_tokens = tok_counter.count(tail)
                return
        buf_texts, buf_el_ids, buf_pages, buf_tokens = [], [], [], 0

    for row in rows:
        etype = row["element_type"]
        heading = row["heading_path"] or "Document Root"
        text = (row["content_original"] or "").strip()
        if etype == "image" and row["model_description"]:
            text = f"[Visual Figure p.{row['page_number']}]: {row['model_description']}"
        if not text:
            continue

        # Keep tables and images as dedicated structured chunks (split oversized tables by row groups, repeating headers)
        if etype in ("table", "image"):
            flush_buffer("narrative")
            if etype == "table" and tok_counter.count(text) > target_tokens:
                lines = [ln for ln in text.splitlines() if ln.strip()]
                if len(lines) > 3 and lines[1].strip().startswith("|") and "---" in lines[1]:
                    hdr = "\n".join(lines[:2])
                    grp_rows: list[str] = []
                    for r_ln in lines[2:]:
                        cand = hdr + "\n" + "\n".join(grp_rows + [r_ln])
                        if grp_rows and tok_counter.count(cand) > target_tokens:
                            grp_text = hdr + "\n" + "\n".join(grp_rows)
                            cid = derive_stable_id("CHK", doc_id, len(chunks), row["page_number"], "table_grp", row["element_id"])
                            chunks.append(
                                {
                                    "chunk_id": cid,
                                    "document_id": doc_id,
                                    "chunk_type": "table",
                                    "heading_path": heading,
                                    "page_numbers": [int(row["page_number"])],
                                    "source_element_ids": [row["element_id"]],
                                    "related_ids": [],
                                    "parent_chunk_id": None,
                                    "token_count": tok_counter.count(grp_text),
                                    "content": grp_text,
                                    "config_version": config_ver,
                                }
                            )
                            grp_rows = [r_ln]
                        else:
                            grp_rows.append(r_ln)
                    if grp_rows:
                        grp_text = hdr + "\n" + "\n".join(grp_rows)
                        cid = derive_stable_id("CHK", doc_id, len(chunks), row["page_number"], "table_grp", row["element_id"])
                        chunks.append(
                            {
                                "chunk_id": cid,
                                "document_id": doc_id,
                                "chunk_type": "table",
                                "heading_path": heading,
                                "page_numbers": [int(row["page_number"])],
                                "source_element_ids": [row["element_id"]],
                                "related_ids": [],
                                "parent_chunk_id": None,
                                "token_count": tok_counter.count(grp_text),
                                "content": grp_text,
                                "config_version": config_ver,
                            }
                        )
                    continue

            cid = derive_stable_id("CHK", doc_id, len(chunks), row["page_number"], etype, row["element_id"])
            chunks.append(
                {
                    "chunk_id": cid,
                    "document_id": doc_id,
                    "chunk_type": etype,
                    "heading_path": heading,
                    "page_numbers": [int(row["page_number"])],
                    "source_element_ids": [row["element_id"]],
                    "related_ids": [],
                    "parent_chunk_id": None,
                    "token_count": tok_counter.count(text),
                    "content": text,
                    "config_version": config_ver,
                }
            )
            continue

        # Flush on major heading boundary if buffer already substantial
        if etype == "heading" and heading != buf_heading and buf_tokens >= target_tokens // 3:
            flush_buffer("narrative")
        buf_heading = heading

        # Split oversized paragraphs at sentence boundaries
        el_tokens = tok_counter.count(text)
        if el_tokens > target_tokens:
            doc_sp = nlp(text)
            for sent in doc_sp.sents:
                stxt = sent.text.strip()
                if not stxt:
                    continue
                stok = tok_counter.count(stxt)
                if buf_tokens + stok > target_tokens and buf_texts:
                    flush_buffer("narrative")
                buf_texts.append(stxt)
                buf_el_ids.append(row["element_id"])
                buf_pages.append(int(row["page_number"]))
                buf_tokens += stok
        else:
            if buf_tokens + el_tokens > target_tokens and buf_texts:
                flush_buffer("narrative")
            buf_texts.append(text)
            buf_el_ids.append(row["element_id"])
            buf_pages.append(int(row["page_number"]))
            buf_tokens += el_tokens

    flush_buffer("narrative")

    with db.transaction():
        for ch in chunks:
            db.conn.execute(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, document_id, chunk_type, heading_path, page_numbers_json,
                    source_element_ids_json, related_ids_json, parent_chunk_id,
                    token_count, content, config_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch["chunk_id"],
                    doc_id,
                    ch["chunk_type"],
                    ch["heading_path"],
                    json.dumps(ch["page_numbers"]),
                    json.dumps(ch["source_element_ids"]),
                    json.dumps(ch["related_ids"]),
                    ch["parent_chunk_id"],
                    ch["token_count"],
                    ch["content"],
                    ch["config_version"],
                ),
            )

    # Chunk validation: detect incomplete trailing sentences, missing headings, and tiny chunks
    val_warnings = {"incomplete_sentence": 0, "missing_heading": 0, "tiny_chunk": 0}
    for ch in chunks:
        c_txt = ch["content"].rstrip()
        if ch["chunk_type"] == "narrative" and c_txt and c_txt[-1] not in ".?!:|":
            val_warnings["incomplete_sentence"] += 1
        if ch["heading_path"] == "Document Root":
            val_warnings["missing_heading"] += 1
        if ch["token_count"] < 15:
            val_warnings["tiny_chunk"] += 1

    atomic_write_jsonl(cfg.paths.output_dir / "chunks" / "chunks.jsonl", chunks)
    atomic_write_json(
        cfg.paths.output_dir / "chunks" / "chunk_stats.json",
        {
            "total_chunks": len(chunks),
            "avg_tokens": round(sum(c["token_count"] for c in chunks) / max(1, len(chunks)), 1),
            "validation_warnings": val_warnings,
        },
    )
    return len(chunks)
