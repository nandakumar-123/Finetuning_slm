"""Validated pipeline configuration loaded from config/pipeline.yaml."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "pdf_to_qa"
    offline_mode: bool = True
    device: str = "cpu"
    python_version: str = "3.11"


class PathsConfig(BaseModel):
    input_pdf: Path = Path("vehicle-architecture-engineering-intelligence i&t.pdf")
    database: Path = Path("database/pipeline.sqlite3")
    models_dir: Path = Path("models")
    output_dir: Path = Path("data")
    checkpoints_dir: Path = Path("checkpoints")
    logs_dir: Path = Path("logs")
    reports_dir: Path = Path("reports")


class ModelSpec(BaseModel):
    repo_id: str
    path: Path
    device: str = "cpu"
    enabled: bool = True
    max_input_tokens: int = 1536
    max_new_tokens: int = 512
    max_image_size: int = 768


class ModelsConfig(BaseModel):
    qwen: ModelSpec
    vision: ModelSpec
    embeddings: ModelSpec
    handwriting: ModelSpec


class ChunkingConfig(BaseModel):
    target_tokens: int = 500
    overlap_tokens: int = 50
    experimental_sizes: list[int] = Field(default_factory=lambda: [400, 500, 600, 800])


class GenerationConfig(BaseModel):
    generation_batch_size: int = 4
    max_total_candidates: int | None = None
    max_generation_rounds_per_evidence_unit: int = 10
    no_new_candidate_rounds_to_stop: int = 2
    max_retries_per_batch: int = 2
    max_paraphrase_variants_per_intent: int = 3
    require_complete_sentence: bool = True
    coverage_driven: bool = True


class DatasetConfig(BaseModel):
    train_fraction: float = 0.85
    validation_fraction: float = 0.15
    random_seed: int = 42


class ExecutionConfig(BaseModel):
    cpu_only: bool = True
    page_batch_size: int = 1
    ocr_batch_size: int = 1
    embedding_batch_size: int = 8
    load_one_model_at_a_time: bool = True
    resume: bool = True
    torch_num_threads: int = 4
    min_free_ram_mb: int = 1536
    max_ram_percent: float = 82.0


class PipelineConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    models: ModelsConfig
    chunking: ChunkingConfig
    generation: GenerationConfig
    dataset: DatasetConfig
    execution: ExecutionConfig

    def config_hash(self) -> str:
        payload = self.model_dump_json()
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_config(config_path: Path | str = Path("config/pipeline.yaml")) -> PipelineConfig:
    path = Path(config_path)
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = PipelineConfig.model_validate(raw)
    if cfg.project.offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    return cfg
