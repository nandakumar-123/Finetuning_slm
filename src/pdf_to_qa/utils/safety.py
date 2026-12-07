"""CPU/RAM safety guards, atomic file writes, and hashing utilities."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import psutil


class MemorySafetyError(RuntimeError):
    """Raised when available system RAM drops below the safe threshold."""


def configure_cpu_safety(num_threads: int = 4) -> None:
    """Limit PyTorch/OMP/MKL thread counts to keep an Intel Core i3 laptop responsive."""
    threads = max(1, min(num_threads, os.cpu_count() or 4))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    try:
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, threads // 2))
    except Exception:
        pass


def get_memory_status() -> dict[str, float]:
    vm = psutil.virtual_memory()
    return {
        "total_mb": round(vm.total / 1048576, 1),
        "available_mb": round(vm.available / 1048576, 1),
        "percent_used": float(vm.percent),
    }


def check_memory_safe(
    min_free_ram_mb: int = 1024,
    max_ram_percent: float = 88.0,
    context: str = "",
) -> dict[str, float]:
    """Verify sufficient free RAM before heavy operations; raise MemorySafetyError if unsafe."""
    status = get_memory_status()
    if status["available_mb"] < min_free_ram_mb or status["percent_used"] > max_ram_percent:
        raise MemorySafetyError(
            f"Memory safety stop ({context}): available={status['available_mb']} MB "
            f"(min={min_free_ram_mb} MB), used={status['percent_used']}% "
            f"(max={max_ram_percent}%). Close other apps or resume later."
        )
    return status


def release_memory(*objects: Any) -> None:
    """Drop references and run garbage collection between model stages."""
    for obj in objects:
        del obj
    gc.collect()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """Write to a temp file, flush, fsync, and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=False))


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    lines = []
    count = 0
    for rec in records:
        lines.append(json.dumps(rec, ensure_ascii=False))
        count += 1
    content = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(path, content)
    return count
