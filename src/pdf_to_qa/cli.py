"""CLI entrypoint for the offline, CPU-only, resumable PDF-to-Q&A pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from pdf_to_qa.checkpoint import save_stage_checkpoint
from pdf_to_qa.chunking.chunker import build_hybrid_chunks
from pdf_to_qa.config import load_config
from pdf_to_qa.database import PipelineDB
from pdf_to_qa.evaluation.judge import validate_and_judge_qa
from pdf_to_qa.export.exporter import export_sft_datasets_and_report
from pdf_to_qa.extraction.images import extract_images_and_diagrams
from pdf_to_qa.extraction.inventory import run_preflight_and_inventory
from pdf_to_qa.extraction.pdf_text import extract_native_text_pages
from pdf_to_qa.extraction.scanned_pages import extract_scanned_pages_ocr
from pdf_to_qa.extraction.tables import extract_tables
from pdf_to_qa.extraction.visual_specialists import extract_visual_specialists
from pdf_to_qa.facts.extractor import extract_atomic_facts
from pdf_to_qa.generation.qa_generator import generate_qa_candidates
from pdf_to_qa.logging_setup import setup_logging
from pdf_to_qa.models.api_runner import ApiLLMRunner
from pdf_to_qa.models.qwen_runner import QwenRunner
from pdf_to_qa.question_planning.planner import build_question_intents
from pdf_to_qa.relationships.mapper import build_relationships
from pdf_to_qa.utils.safety import configure_cpu_safety, get_memory_status
from pdf_to_qa.verification.verify import run_verification


def run_pipeline(
    config_path: Path, skip_vlm: bool = False, skip_ocr: bool = False, use_api: bool = False
) -> None:
    cfg = load_config(config_path)
    configure_cpu_safety(cfg.execution.torch_num_threads)
    logger = setup_logging(cfg.paths.logs_dir)
    logger.info("Starting pipeline with config=%s", config_path)

    mem = get_memory_status()
    print(
        f"=== PDF-to-Q&A Offline CPU Pipeline ===\n"
        f"PDF: {cfg.paths.input_pdf} | Free RAM: {mem['available_mb']} MB ({mem['percent_used']}% used)",
        flush=True,
    )

    db = PipelineDB(cfg.paths.database)
    try:
        doc_id, page_count = run_preflight_and_inventory(cfg, db)
        recovered = db.recover_running_work_items(doc_id)
        if recovered:
            print(f"[Resume] Recovered {recovered} interrupted work items.", flush=True)
        print(f"[Phase 0-1] Document {doc_id} | {page_count} pages inventoried.", flush=True)
        save_stage_checkpoint(db, cfg.paths.checkpoints_dir, doc_id, "inventory", {"pages": page_count})

        n_text = extract_native_text_pages(cfg, db, doc_id)
        print(f"[Phase 2A] Native text extracted for {n_text} pages.", flush=True)

        n_tbl = extract_tables(cfg, db, doc_id)
        print(f"[Phase 2B] Extracted {n_tbl} tables.", flush=True)

        n_img = extract_images_and_diagrams(cfg, db, doc_id, run_vlm=not skip_vlm)
        print(f"[Phase 2C] Extracted {n_img} embedded images.", flush=True)

        if skip_ocr:
            print("[Phase 2D] Skipped OCR (--skip-ocr).", flush=True)
        else:
            n_ocr = extract_scanned_pages_ocr(cfg, db, doc_id)
            print(f"[Phase 2D] OCR completed for {n_ocr} scanned pages.", flush=True)

        vis_counts = extract_visual_specialists(cfg, db, doc_id)
        print(f"[Phase 2G] Visual specialist crops: {vis_counts}", flush=True)

        ver_counts = run_verification(cfg, db, doc_id)
        print(f"[Phase 4] Verification: {ver_counts}", flush=True)
        save_stage_checkpoint(db, cfg.paths.checkpoints_dir, doc_id, "extraction_verified", ver_counts)

        rel_stats = build_relationships(cfg, db, doc_id, use_bge=True)
        print(f"[Phase 5] Relationships: {rel_stats}", flush=True)

        n_chunks = build_hybrid_chunks(cfg, db, doc_id)
        print(f"[Phase 6] Created {n_chunks} structure-aware chunks.", flush=True)
        save_stage_checkpoint(db, cfg.paths.checkpoints_dir, doc_id, "chunked", {"chunks": n_chunks})

        llm = ApiLLMRunner() if use_api else QwenRunner(cfg)
        print(f"[LLM] Using {'API endpoint (.env)' if use_api else 'Local Qwen2.5-0.5B-Instruct'}", flush=True)
        n_facts = extract_atomic_facts(cfg, db, doc_id, llm)
        print(f"[Phase 7] Extracted {n_facts} atomic facts.", flush=True)

        n_intents = build_question_intents(cfg, db, doc_id)
        print(f"[Phase 8.3] Planned {n_intents} question intents.", flush=True)

        qa_counts = generate_qa_candidates(cfg, db, doc_id, llm)
        print(f"[Phase 8] Q&A Generation summary: {qa_counts}", flush=True)
        save_stage_checkpoint(db, cfg.paths.checkpoints_dir, doc_id, "qa_generated", qa_counts)

        val_counts = validate_and_judge_qa(cfg, db, doc_id, llm)
        print(f"[Phase 9] Q&A Validation summary: {val_counts}", flush=True)
        save_stage_checkpoint(db, cfg.paths.checkpoints_dir, doc_id, "qa_validated", val_counts)

        report = export_sft_datasets_and_report(cfg, db, doc_id)
        print(f"\n=== Pipeline Complete ===\nReport: {report}", flush=True)
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline CPU PDF-to-Q&A pipeline")
    parser.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    parser.add_argument("--skip-vlm", action="store_true", help="Skip SmolVLM2 image annotation")
    parser.add_argument("--skip-ocr", action="store_true", help="Skip PaddleOCR on scanned pages")
    parser.add_argument("--use-api", action="store_true", help="Use API key from .env for Q&A and judging")
    args = parser.parse_args()
    run_pipeline(args.config, skip_vlm=args.skip_vlm, skip_ocr=args.skip_ocr, use_api=args.use_api)


if __name__ == "__main__":
    main()
