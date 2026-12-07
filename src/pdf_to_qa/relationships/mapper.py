"""Phase 5: Relationship mapping and cross-page linking using NetworkX and BGE embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from pdf_to_qa.config import PipelineConfig
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.utils.safety import atomic_write_json, check_memory_safe, release_memory


def build_relationships(
    cfg: PipelineConfig,
    db: PipelineDB,
    doc_id: str,
    use_bge: bool = True,
) -> dict[str, int]:
    """Build structural, caption/table, and candidate cross-page BGE relationships."""
    rows = db.conn.execute(
        """
        SELECT element_id, page_number, element_type, content_original, section_id, heading_path
        FROM elements
        WHERE document_id = ? AND verification_status != 'rejected'
        ORDER BY page_number, rowid
        """,
        (doc_id,),
    ).fetchall()

    g = nx.DiGraph()
    rels: list[dict[str, Any]] = []

    def add_rel(src: str, tgt: str, rtype: str, evidence: str, conf: float, status: str, reason: str) -> None:
        rid = derive_stable_id("REL", doc_id, src, tgt, rtype)
        g.add_edge(src, tgt, relationship_type=rtype, confidence=conf)
        rels.append(
            {
                "relationship_id": rid,
                "source_id": src,
                "target_id": tgt,
                "relationship_type": rtype,
                "evidence": evidence,
                "confidence": conf,
                "verification_status": status,
                "decision_reason": reason,
            }
        )

    # 1. Structural heading -> content & adjacent caption -> table/image links
    last_heading_by_sec: dict[str, str] = {}
    for idx, row in enumerate(rows):
        el_id = row["element_id"]
        g.add_node(el_id, page=row["page_number"], type=row["element_type"])
        if row["element_type"] == "heading" and row["section_id"]:
            last_heading_by_sec[row["section_id"]] = el_id
        elif row["section_id"] in last_heading_by_sec:
            add_rel(
                last_heading_by_sec[row["section_id"]],
                el_id,
                "section_contains",
                f"Same section_id {row['section_id']}",
                0.95,
                "verified",
                "heading_section_hierarchy",
            )

        if row["element_type"] in ("table", "image") and idx > 0:
            prev = rows[idx - 1]
            if prev["page_number"] == row["page_number"] and prev["element_type"] in ("paragraph", "heading"):
                add_rel(
                    prev["element_id"],
                    el_id,
                    "preceding_context",
                    "Adjacent element on same page",
                    0.8,
                    "verified",
                    "page_proximity",
                )

    # 2. Cross-page candidate similarity via local BGE-small-en-v1.5 (loaded one-at-a-time)
    para_rows = [r for r in rows if r["element_type"] in ("paragraph", "heading") and len(r["content_original"] or "") > 40]
    if use_bge and len(para_rows) > 1 and cfg.models.embeddings.path.exists():
        check_memory_safe(
            min_free_ram_mb=cfg.execution.min_free_ram_mb,
            max_ram_percent=cfg.execution.max_ram_percent,
            context="bge_load",
        )
        from sentence_transformers import SentenceTransformer

        embed_model = SentenceTransformer(str(cfg.models.embeddings.path), device="cpu")
        try:
            texts = [r["content_original"] for r in para_rows]
            embs = embed_model.encode(
                texts,
                batch_size=cfg.execution.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embs_np = np.asarray(embs, dtype=np.float32)
            # Persist embeddings to disk instead of keeping them in RAM
            emb_path = cfg.paths.output_dir / "relationships" / "element_embeddings.npy"
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(emb_path), embs_np)

            sim_matrix = embs_np @ embs_np.T
            for i in range(len(para_rows)):
                p_i = para_rows[i]["page_number"]
                # Top-2 cross-page candidates above 0.78 cosine similarity
                scores = sim_matrix[i]
                top_idx = np.argsort(scores)[::-1]
                added = 0
                for j in top_idx:
                    if i == j or para_rows[j]["page_number"] == p_i:
                        continue
                    score = float(scores[j])
                    if score < 0.78:
                        break
                    add_rel(
                        para_rows[i]["element_id"],
                        para_rows[j]["element_id"],
                        "cross_page_candidate",
                        f"BGE cosine similarity={score:.3f} (pages {p_i}->{para_rows[j]['page_number']})",
                        score,
                        "needs_review",
                        "bge_similarity_candidate_only",
                    )
                    added += 1
                    if added >= 2:
                        break
        finally:
            release_memory(embed_model)

    with db.transaction():
        for rel in rels:
            db.conn.execute(
                """
                INSERT OR REPLACE INTO relationships (
                    relationship_id, document_id, source_id, target_id,
                    relationship_type, evidence, confidence, verification_status, decision_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel["relationship_id"],
                    doc_id,
                    rel["source_id"],
                    rel["target_id"],
                    rel["relationship_type"],
                    rel["evidence"],
                    rel["confidence"],
                    rel["verification_status"],
                    rel["decision_reason"],
                ),
            )

    atomic_write_json(
        cfg.paths.output_dir / "relationships" / "relationship_graph_summary.json",
        {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "total_relationships": len(rels)},
    )
    return {"nodes": g.number_of_nodes(), "relationships": len(rels)}
