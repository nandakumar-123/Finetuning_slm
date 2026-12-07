"""Offline CPU smoke tests for local Qwen2.5-0.5B-Instruct and bge-small-en-v1.5."""

from __future__ import annotations

import gc

import pytest

from pdf_to_qa.config import load_config
from pdf_to_qa.models.qwen_runner import QwenRunner


def test_offline_qwen_and_bge() -> None:
    cfg = load_config("config/pipeline.yaml")
    if not (cfg.models.qwen.path / "model.safetensors").exists():
        pytest.skip("Qwen weights not present")

    q = QwenRunner(cfg)
    q.load()
    out = q.generate_json('Return ONLY valid JSON: {"ok": true}', max_new_tokens=20)
    q.unload()
    gc.collect()
    assert isinstance(out, dict)

    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(str(cfg.models.embeddings.path), device="cpu")
    emb = m.encode(["test sentence"], show_progress_bar=False)
    del m
    gc.collect()
    assert emb.shape[0] == 1
