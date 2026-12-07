"""End-to-end unit tests for chunking, facts, Q&A generation, judging, and SFT export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pdf_to_qa.chunking.chunker import build_hybrid_chunks
from pdf_to_qa.config import load_config
from pdf_to_qa.database import PipelineDB, derive_stable_id
from pdf_to_qa.evaluation.judge import validate_and_judge_qa
from pdf_to_qa.export.exporter import export_sft_datasets_and_report
from pdf_to_qa.facts.extractor import extract_atomic_facts
from pdf_to_qa.generation.qa_generator import generate_qa_candidates
from pdf_to_qa.models.qwen_runner import parse_or_repair_json
from pdf_to_qa.question_planning.planner import build_question_intents
from pdf_to_qa.relationships.mapper import build_relationships


class MockQwenRunner:
    """Deterministic mock QwenRunner for fast offline unit testing."""

    revision = "mock_v1"

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def generate_json(self, prompt_text: str, max_new_tokens: int | None = None) -> dict[str, Any]:
        if "Extract atomic Subject-Relation-Object" in prompt_text:
            return {
                "facts": [
                    {
                        "subject": "Vehicle Architecture",
                        "relation": "uses",
                        "object": "800V battery pack",
                        "numeric_value": "800",
                        "unit": "V",
                        "is_estimated": False,
                    },
                    {
                        "subject": "Thermal Management",
                        "relation": "cools",
                        "object": "800V battery pack",
                        "is_estimated": False,
                    },
                ]
            }
        if "Candidates:" in prompt_text:
            import re
            ids = re.findall(r"ID=(QA_[a-f0-9]+)", prompt_text)
            return {
                "results": [
                    {"qa_id": qid, "status": "PASS", "reason": "Supported by mock evidence"}
                    for qid in ids
                ]
            }
        if "strict evidence-grounded Q&A judge" in prompt_text:
            return {
                "status": "PASS",
                "supported_by_evidence": True,
                "complete_answer": True,
                "numeric_unit_accurate": True,
                "reason": "Supported by mock evidence",
            }
        return {
            "qa_pairs": [
                {
                    "question": "What voltage does the Vehicle Architecture battery pack use?",
                    "answer": "The Vehicle Architecture uses an 800V battery pack.",
                    "intent_type": "what",
                    "perspective": "formal_technical",
                }
            ]
        }


def test_json_repair() -> None:
    raw = '```json\n{"a": 1, "b": [1, 2,],}\n```'
    assert parse_or_repair_json(raw) == {"a": 1, "b": [1, 2]}


def test_chunking_facts_qa_judge_export(tmp_path: Path, capsys: Any) -> None:
    cfg = load_config("config/pipeline.yaml")
    cfg.paths.output_dir = tmp_path / "data"
    cfg.paths.reports_dir = tmp_path / "reports"
    cfg.paths.database = tmp_path / "pipeline.sqlite3"
    cfg.models.qwen.path = tmp_path / "no_qwen_needed_for_mock"

    db = PipelineDB(cfg.paths.database)
    doc_id = derive_stable_id("DOC", "mockhash")
    db.register_document(doc_id, "mock.pdf", "mockhash", 1000, 2, {}, cfg.config_hash())

    with db.transaction():
        for i, (pg, txt) in enumerate(
            [
                (1, "Vehicle Architecture uses an 800V battery pack for high efficiency."),
                (2, "Thermal Management actively cools the 800V battery pack during fast charging."),
            ]
        ):
            el_id = derive_stable_id("EL", doc_id, pg, i)
            db.conn.execute(
                """
                INSERT INTO elements (
                    element_id, document_id, page_number, element_type,
                    content_original, source_method, heading_path,
                    extraction_status, verification_status
                ) VALUES (?, ?, ?, 'paragraph', ?, 'pymupdf', 'Powertrain', 'complete', 'verified')
                """,
                (el_id, doc_id, pg, txt),
            )

    rel_stats = build_relationships(cfg, db, doc_id, use_bge=False)
    assert rel_stats["nodes"] == 2

    n_chunks = build_hybrid_chunks(cfg, db, doc_id)
    assert n_chunks >= 1

    mock_qwen = MockQwenRunner()
    n_facts = extract_atomic_facts(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert n_facts >= 2

    n_intents = build_question_intents(cfg, db, doc_id)
    assert n_intents >= 1

    qa_counts = generate_qa_candidates(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert sum(qa_counts.values()) >= 1

    val_counts = validate_and_judge_qa(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert val_counts["PASS"] >= 1

    report = export_sft_datasets_and_report(cfg, db, doc_id)
    assert report["approved_qa_total"] >= 1
    assert (cfg.paths.output_dir / "final" / "train.jsonl").exists()
    assert (cfg.paths.output_dir / "final" / "validation.jsonl").exists()
    assert (cfg.paths.reports_dir / "final_quality_report.json").exists()

    out = capsys.readouterr().out
    assert "[Q&A Gen]" in out
    assert "[Q&A Val]" in out

    # Resume test: running facts, Q&A gen, and judge again must skip completed items & add 0 duplicates
    n_facts_2 = extract_atomic_facts(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert n_facts_2 == n_facts
    qa_counts_2 = generate_qa_candidates(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert qa_counts_2 == qa_counts
    val_counts_2 = validate_and_judge_qa(cfg, db, doc_id, mock_qwen)  # type: ignore[arg-type]
    assert val_counts_2 == val_counts
    db.close()
