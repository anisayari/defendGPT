#!/usr/bin/env python3
"""Flask API that orchestrates data cleaning, training, and inference for the dashboard."""
from __future__ import annotations

import argparse
from collections import deque
import math
import os
import tempfile
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from flask import Flask, jsonify, request

# Local corpus preparation and run inspection work independently of training.
try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = ROOT / "trained_models" / "runs"
DEFAULT_CHECKPOINT = ROOT / "trained_models" / "tiny_subtitles_transformer.pt"
DATA_ROOT = ROOT / "data"
DATA_CLEAN_ROOT = ROOT / "data_clean"
DATA_HISTORY_DIR = DATA_CLEAN_ROOT / "_history"


def add_root_to_syspath() -> None:
    import sys

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))


def to_iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).isoformat()


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number: {value}")


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_bytes(), parse_constant=_invalid_constant)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def read_records(path: Path):
    # A writer may have stopped part-way through a UTF-8 character or record.
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    record = json.loads(line, parse_constant=_invalid_constant)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record
    except FileNotFoundError:
        return


def find_checkpoint_for_run(run_dir: Path) -> Optional[Path]:
    candidates: List[Path] = [run_dir / "checkpoint.pt"]
    meta = load_json(run_dir / "metadata.json")
    if meta:
        for key in ("run_checkpoint", "final_checkpoint"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                path = Path(value)
                # The shared latest checkpoint can belong to a different run.
                if key == "final_checkpoint" and path.resolve() == DEFAULT_CHECKPOINT.resolve():
                    continue
                if not path.is_absolute():
                    candidates.append(run_dir / path)
                candidates.append(path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def collect_run_entries(root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = root or RUNS_ROOT
    if not root.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for item in root.iterdir():
        if not item.is_dir():
            continue
        meta = load_json(item / "metadata.json") or {}
        started_at = meta.get("started_at")
        timestamp: Optional[float] = None
        if isinstance(started_at, str) and started_at:
            try:
                timestamp = datetime.fromisoformat(started_at).timestamp()
            except ValueError:
                timestamp = None
        if timestamp is None:
            timestamp = item.stat().st_mtime
            started_at = datetime.fromtimestamp(timestamp).isoformat()
        entries.append(
            {
                "run_name": meta.get("run_name") or item.name,
                "path": str(item),
                "started_at": started_at,
                "timestamp": timestamp,
                "status": meta.get("status"),
                "has_checkpoint": find_checkpoint_for_run(item) is not None,
            }
        )
    entries.sort(key=lambda entry: entry.get("timestamp", 0.0), reverse=True)
    return entries


def record_data_history(task: str, payload: Dict[str, Any]) -> None:
    try:
        DATA_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    body = dict(payload)
    body.setdefault("task", task)
    completed = body.get("ended_at") or body.get("completed_at")
    if isinstance(completed, (int, float)):
        body["completed_at"] = to_iso(float(completed))
    elif isinstance(completed, str):
        body["completed_at"] = completed
    else:
        body["completed_at"] = to_iso(time.time())
    path = DATA_HISTORY_DIR / f"{task}.json"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
            temp = Path(handle.name)
            json.dump(body, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    except OSError:
        pass
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_data_history() -> Dict[str, Any]:
    history: Dict[str, Any] = {}
    if not DATA_HISTORY_DIR.exists():
        return history
    for entry in DATA_HISTORY_DIR.glob("*.json"):
        payload = load_json(entry)
        if payload is not None:
            history[entry.stem] = payload
    return history


def collect_tokenizer_entries(root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = root or TOKENIZER_DEFAULT_OUTPUT
    if not root.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for item in root.iterdir():
        if not item.is_dir():
            continue
        meta = load_json(item / "metadata.json") or {}
        trained_at = meta.get("trained_at")
        timestamp: Optional[float] = None
        if isinstance(trained_at, str) and trained_at:
            try:
                timestamp = datetime.fromisoformat(trained_at).timestamp()
            except ValueError:
                timestamp = None
        if timestamp is None:
            timestamp = item.stat().st_mtime
            trained_at = datetime.fromtimestamp(timestamp).isoformat()
        entries.append(
            {
                "name": meta.get("name") or item.name,
                "path": str(item),
                "trained_at": trained_at,
                "timestamp": timestamp,
                "vocab_size": meta.get("vocab_size"),
                "tokenizer_path": meta.get("tokenizer_path") or str(item / "tokenizer.json"),
            }
        )
    entries.sort(key=lambda entry: entry.get("timestamp", 0.0), reverse=True)
    return entries


add_root_to_syspath()

from scripts.clean_vtt import SOURCE_DIR, check_destinations, convert_file, subtitle_files  # noqa: E402
from scripts.prepare_linkedin import prepare_linkedin  # noqa: E402
from scripts.prepare_instagram import prepare_instagram  # noqa: E402
from scripts.clean_wikipedia import (  # noqa: E402
    DEFAULT_INPUT_DIR as WIKI_DEFAULT_INPUT_DIR,
    clean_wikipedia_corpus,
)
from scripts.download_fineweb import FineWebConfig, download_fineweb_fr  # noqa: E402
from scripts.download_oscar import OscarConfig, download_oscar  # noqa: E402
DEFAULT_DEVICE = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

if torch is not None:
    from scripts.train_subtitles_transformer import (
        Config,
        SubtitleTrainer,
        TinyTransformerLM,
        auto_device,
        config_from_dict,
        load_checkpoint,
        MODEL_ARCH_PRESETS,
        summarise_model,
    )
else:
    MODEL_ARCH_PRESETS = {}

try:
    from tokenizers import Tokenizer
    from scripts.train_tokenizer import (
        DEFAULT_INPUT_DIR as TOKENIZER_DEFAULT_INPUT,
        DEFAULT_OUTPUT_DIR as TOKENIZER_DEFAULT_OUTPUT,
        TokenizerConfig,
        train_tokenizer,
    )
except ModuleNotFoundError as exc:
    if exc.name != "tokenizers":
        raise
    Tokenizer = None
    TOKENIZER_DEFAULT_INPUT = DATA_CLEAN_ROOT
    TOKENIZER_DEFAULT_OUTPUT = ROOT / "trained_models" / "tokenizers"


class ModelRunner:
    def __init__(self, checkpoint: Path, device: str) -> None:
        if torch is None:
            raise RuntimeError("Installez PyTorch pour charger un modèle.")
        self.checkpoint_path = checkpoint
        self.device = auto_device(device)
        payload = load_checkpoint(checkpoint)
        cfg_dict = payload.get("config", {})
        self.cfg = config_from_dict(cfg_dict, base=Config())
        self.model = TinyTransformerLM(self.cfg).to(self.device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.summary = summarise_model(self.model)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        context: str = "",
    ) -> Dict[str, Any]:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        prefix = context + prompt
        input_bytes = prefix.encode("utf-8")
        if not input_bytes:
            input_bytes = b"\n"

        tokens = torch.tensor(list(input_bytes), dtype=torch.long, device=self.device).unsqueeze(0)
        new_tokens: List[int] = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                window = tokens[:, -self.cfg.block_size :]
                logits = self.model(window)
                logits = logits[:, -1, :256] / temperature
                if top_k > 0 and top_k < logits.size(-1):
                    values, _ = torch.topk(logits, top_k, dim=-1)
                    cutoff = values[:, -1].unsqueeze(-1)
                    logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                tokens = torch.cat([tokens, next_token], dim=1)
                new_tokens.append(int(next_token.item()))

        new_text = bytes(new_tokens).decode("utf-8", errors="ignore")
        full_text = (input_bytes + bytes(new_tokens)).decode("utf-8", errors="ignore")
        return {
            "prompt": prompt,
            "context": context,
            "generated_text": new_text,
            "full_text": full_text,
            "tokens_generated": len(new_tokens),
        }


class JobBase:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.status = "idle"
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self.message: Optional[str] = None
        self.details: Dict[str, Any] = {}

    def _launch(self, target: Callable[[], None]) -> None:
        self._thread = threading.Thread(target=target, daemon=True)
        try:
            self._thread.start()
        except RuntimeError as error:
            with self._lock:
                self.status = "failed"
                self.message = str(error)
                self.ended_at = time.time()
            raise

    def is_running(self) -> bool:
        with self._lock:
            return self.status == "running"

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "started_at": to_iso(self.started_at),
                "ended_at": to_iso(self.ended_at),
                "message": self.message,
                "details": json.loads(json.dumps(self.details)),
            }


class DataPreparationJob(JobBase):
    def __init__(self, task: str) -> None:
        super().__init__()
        self.task = task

    def start(self, **kwargs: Any) -> None:
        with self._lock:
            if self.status == "running":
                raise RuntimeError(f"Data preparation '{self.task}' already running")
            self.status = "running"
            self.started_at = time.time()
            self.ended_at = None
            self.message = None
            self.details = {
                "task": self.task,
                "processed": 0,
                "total": 0,
                "total_files": 0,
            }

        def _run_subtitles() -> None:
            source = Path(kwargs.get("source_dir") or SOURCE_DIR)
            target = Path(kwargs.get("target_dir") or DATA_CLEAN_ROOT / "youtube")
            status = "completed"
            message: Optional[str] = None
            try:
                if not source.is_dir():
                    raise ValueError("Le dossier de sous-titres est introuvable.")
                vtt_files = subtitle_files(source)
                check_destinations(vtt_files)
                total = len(vtt_files)
                with self._lock:
                    self.details.update(
                        {
                            "source_dir": str(source),
                            "target_dir": str(target),
                            "total": total,
                            "total_files": total,
                        }
                    )
                if total == 0:
                    raise ValueError("Aucun fichier VTT trouvé dans le dossier.")
                for idx, vtt_path in enumerate(vtt_files, 1):
                    output_path = convert_file(vtt_path, target_dir=target)
                    with self._lock:
                        self.details["processed"] = idx
                        self.details["last_file"] = vtt_path.name
                        self.details["last_output"] = str(output_path)
                        self.details["updated_at"] = time.time()
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if message:
                        self.message = message
                self._record_history()

        def _run_linkedin() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Dict[str, int] | None = None
            try:
                summary = prepare_linkedin()
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        self.details["processed"] = 1
                        self.details["total"] = 1
                    if message:
                        self.message = message
                self._record_history()

        def _run_instagram() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Dict[str, Any] | None = None
            try:
                summary = prepare_instagram()
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        self.details["processed"] = 1
                        self.details["total"] = 1
                    if message:
                        self.message = message
                self._record_history()

        def _run_wikipedia() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Dict[str, Any] | None = None
            try:
                input_dir = Path(kwargs.get("input_dir") or WIKI_DEFAULT_INPUT_DIR)
                output_dir = Path(kwargs.get("output_dir") or input_dir)
                max_files = kwargs.get("max_files")
                try:
                    max_files_int = int(max_files) if max_files is not None else None
                except (TypeError, ValueError):
                    max_files_int = None

                def _progress(update: Dict[str, Any]) -> None:
                    with self._lock:
                        self.details.update(update)
                        self.details["updated_at"] = time.time()

                summary = clean_wikipedia_corpus(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    max_files=max_files_int,
                    progress_cb=_progress,
                )
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        self.details["processed"] = summary.get("processed_files", 0)
                        self.details["total"] = summary.get("total_files", 0)
                    if message:
                        self.message = message
                self._record_history()

        def _run_fineweb() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Dict[str, Any] | None = None

            dataset_path = str(kwargs.get("dataset") or FineWebConfig.dataset_path)
            config_name = str(kwargs.get("config") or FineWebConfig.config_name)
            split = str(kwargs.get("split") or FineWebConfig.split)
            output_dir = Path(kwargs.get("output_dir") or DATA_CLEAN_ROOT / "fineweb_fr")
            max_docs = kwargs.get("max_docs")
            max_bytes = kwargs.get("max_bytes")
            lang_threshold = kwargs.get("lang_threshold")
            min_chars = kwargs.get("min_chars")

            max_docs_int = _as_int(max_docs, FineWebConfig.max_docs)
            max_bytes_int = (
                _as_int(max_bytes, FineWebConfig.max_bytes)
                if max_bytes is not None
                else FineWebConfig.max_bytes
            )
            lang_threshold_float = _as_float(lang_threshold, FineWebConfig.lang_threshold)
            min_chars_int = _as_int(min_chars, FineWebConfig.min_chars)

            with self._lock:
                self.details.update(
                    {
                        "dataset": dataset_path,
                        "config": config_name,
                        "split": split,
                        "output_dir": str(output_dir),
                        "target_docs": max_docs_int,
                        "processed": 0,
                        "total": max_docs_int if max_docs_int else 0,
                    }
                )

            def _progress(update: Dict[str, Any]) -> None:
                with self._lock:
                    self.details.update(update)
                    self.details["updated_at"] = time.time()

            try:
                summary = download_fineweb_fr(
                    FineWebConfig(
                        dataset_path=dataset_path,
                        config_name=config_name,
                        split=split,
                        output_dir=output_dir,
                        max_docs=max_docs_int or 0,
                        max_bytes=max_bytes_int,
                        lang_threshold=lang_threshold_float,
                        min_chars=min_chars_int,
                    ),
                    progress_cb=_progress,
                )
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        processed_docs = summary.get("processed", 0)
                        kept_docs = summary.get("kept_docs", 0)
                        self.details["processed"] = kept_docs
                        self.details["total"] = summary.get("max_docs") or processed_docs
                        self.details["kept_docs"] = kept_docs
                        self.details["bytes_written"] = summary.get("bytes_written", 0)
                        self.details["output_path"] = summary.get("output_path")
                    if message:
                        self.message = message
                self._record_history()

        def _run_oscar() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Dict[str, Any] | None = None

            dataset = str(kwargs.get("dataset") or OscarConfig.dataset)
            language = str(kwargs.get("language") or OscarConfig.language)
            split = str(kwargs.get("split") or OscarConfig.split)
            output_dir = Path(kwargs.get("output_dir") or DATA_CLEAN_ROOT / "oscar_fr")
            max_docs = _as_int(kwargs.get("max_docs"), OscarConfig.max_docs)
            max_bytes = _as_int(kwargs.get("max_bytes")) if kwargs.get("max_bytes") is not None else None
            min_chars = _as_int(kwargs.get("min_chars"), OscarConfig.min_chars)

            with self._lock:
                self.details.update(
                    {
                        "dataset": dataset,
                        "language": language,
                        "split": split,
                        "output_dir": str(output_dir),
                        "processed": 0,
                        "total": max_docs or 0,
                    }
                )

            def _progress(update: Dict[str, Any]) -> None:
                with self._lock:
                    self.details.update(update)
                    self.details["updated_at"] = time.time()

            try:
                summary = download_oscar(
                    OscarConfig(
                        dataset=dataset,
                        language=language,
                        split=split,
                        output_dir=output_dir,
                        max_docs=max_docs,
                        max_bytes=max_bytes,
                        min_chars=min_chars or OscarConfig.min_chars,
                        progress_interval=max(1, _as_int(kwargs.get("progress_interval"), 1000)),
                    ),
                    progress_cb=_progress,
                )
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        self.details["processed"] = summary.get("kept_docs", 0)
                        self.details["total"] = summary.get("max_docs") or summary.get("processed", 0)
                    if message:
                        self.message = message
                self._record_history()

        task_runner = {
            "subtitles": _run_subtitles,
            "linkedin": _run_linkedin,
            "instagram": _run_instagram,
            "wikipedia": _run_wikipedia,
            "fineweb": _run_fineweb,
            "oscar": _run_oscar,
        }.get(self.task)

        if task_runner is None:
            with self._lock:
                self.status = "failed"
                self.message = f"Unknown data preparation task: {self.task}"
            raise RuntimeError(self.message)

        self._launch(task_runner)

    def _record_history(self) -> None:
        snapshot = self.snapshot()
        if snapshot.get("status") == "running":
            return
        record_data_history(
            self.task,
            {
                "task": self.task,
                "status": snapshot.get("status"),
                "message": snapshot.get("message"),
                "started_at": snapshot.get("started_at"),
                "ended_at": snapshot.get("ended_at"),
                "details": snapshot.get("details"),
            },
        )


class DataPreparationManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, DataPreparationJob] = {}
        self._lock = threading.Lock()

    def start(self, task: str, **kwargs: Any) -> DataPreparationJob:
        with self._lock:
            job = self._jobs.get(task)
            if job is None or not job.is_running():
                job = DataPreparationJob(task)
            else:
                raise RuntimeError(f"Data preparation '{task}' déjà en cours")
            # Mark the task running before another request can claim the slot.
            job.start(**kwargs)
            self._jobs[task] = job
            return job

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {task: job.snapshot() for task, job in self._jobs.items()}


def _count_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def compute_data_catalog() -> Dict[str, Any]:
    catalog: Dict[str, Any] = {}
    history = load_data_history()

    youtube_dir = DATA_CLEAN_ROOT / "youtube"
    if youtube_dir.exists():
        files = list(youtube_dir.glob("*.txt"))
        size = sum(file.stat().st_size for file in files)
        catalog["subtitles"] = {
            "files": len(files),
            "size_bytes": size,
        }
        entry = history.get("subtitles")
        if entry:
            catalog["subtitles"]["last_cleaned_at"] = entry.get("completed_at")

    linkedin_dir = DATA_CLEAN_ROOT / "linkedin"
    if linkedin_dir.exists():
        counts: Dict[str, int] = {}
        size = 0
        for name in ("comments.txt", "shares.txt", "messages.txt"):
            path = linkedin_dir / name
            if not path.exists():
                continue
            size += path.stat().st_size
            counts[name.split(".")[0]] = _count_lines(path)
        catalog["linkedin"] = {
            "size_bytes": size,
            "counts": counts,
        }
        entry = history.get("linkedin")
        if entry:
            catalog["linkedin"]["last_cleaned_at"] = entry.get("completed_at")

    instagram_dir = DATA_CLEAN_ROOT / "instagram"
    if instagram_dir.exists():
        counts: Dict[str, int] = {}
        size = 0
        for name in ("messages.txt", "comments.txt"):
            path = instagram_dir / name
            if not path.exists():
                continue
            size += path.stat().st_size
            counts[name.split(".")[0]] = _count_lines(path)
        catalog["instagram"] = {
            "size_bytes": size,
            "counts": counts,
        }
        entry = history.get("instagram")
        if entry:
            catalog["instagram"]["last_cleaned_at"] = entry.get("completed_at")

    wikipedia_dir = DATA_CLEAN_ROOT / "wikipedia"
    if wikipedia_dir.exists():
        files = list(wikipedia_dir.glob("*.txt"))
        size = sum(file.stat().st_size for file in files)
        catalog["wikipedia"] = {
            "size_bytes": size,
            "counts": {"articles": len(files)},
        }
        entry = history.get("wikipedia")
        if entry:
            catalog["wikipedia"]["last_cleaned_at"] = entry.get("completed_at")

    fineweb_dir = DATA_CLEAN_ROOT / "fineweb_fr"
    if fineweb_dir.exists():
        text_files = list(fineweb_dir.glob("fineweb_fr_*.txt"))
        meta_files = list(fineweb_dir.glob("fineweb_fr_*.meta.json"))
        size = sum(path.stat().st_size for path in text_files)
        total_docs = 0
        entries: list[dict[str, Any]] = []
        for meta_path in meta_files:
            meta = load_json(meta_path)
            if meta is None:
                continue
            total_docs += _as_int(meta.get("kept_docs"), 0)
            entries.append(
                {
                    "config": meta.get("config_name"),
                    "kept_docs": meta.get("kept_docs"),
                    "bytes": meta.get("bytes_written"),
                }
            )
        catalog["fineweb"] = {
            "size_bytes": size,
            "counts": {"documents": total_docs},
            "entries": entries,
        }
        entry = history.get("fineweb")
        if entry:
            catalog["fineweb"]["last_cleaned_at"] = entry.get("completed_at")

    oscar_dir = DATA_CLEAN_ROOT / "oscar_fr"
    if oscar_dir.exists():
        text_files = list(oscar_dir.glob("oscar_*.txt"))
        meta_files = list(oscar_dir.glob("oscar_*.meta.json"))
        size = sum(path.stat().st_size for path in text_files)
        total_docs = 0
        entries: list[dict[str, Any]] = []
        for meta_path in meta_files:
            meta = load_json(meta_path)
            if meta is None:
                continue
            kept = _as_int(meta.get("kept_docs"), 0)
            total_docs += kept
            entries.append(
                {
                    "dataset": meta.get("dataset"),
                    "language": meta.get("language"),
                    "kept_docs": kept,
                    "bytes": meta.get("bytes_written"),
                }
            )
        catalog["oscar"] = {
            "size_bytes": size,
            "counts": {"documents": total_docs},
            "entries": entries,
        }
        entry = history.get("oscar")
        if entry:
            catalog["oscar"]["last_cleaned_at"] = entry.get("completed_at")

    return catalog


class TrainingJob(JobBase):
    def __init__(self, progress_handler: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        super().__init__()
        self._progress_handler = progress_handler
        self._stop_event = threading.Event()

    def start(self, config_payload: Dict[str, Any]) -> None:
        with self._lock:
            if self.status == "running":
                raise RuntimeError("Training job already running")
            self.status = "running"
            self.started_at = time.time()
            self.ended_at = None
            self.message = None
            self.details = {
                "config": config_payload,
                "step": 0,
            }
            if config_payload.get("resume_checkpoint"):
                self.details["resume_checkpoint"] = config_payload.get("resume_checkpoint")
                self.details["resume_run_dir"] = config_payload.get("resume_run_dir")
            if config_payload.get("max_steps") is not None:
                self.details["max_steps"] = config_payload.get("max_steps")
            self._stop_event.clear()

        def _progress(update: Dict[str, Any]) -> None:
            update = dict(update)
            timestamp = time.time()
            event = update.pop("event", None)
            with self._lock:
                if event is not None:
                    self.details["last_event"] = event
                self.details.update(update)
                self.details["updated_at"] = timestamp
            if self._progress_handler is not None:
                try:
                    payload = dict(update)
                    if event is not None:
                        payload["event"] = event
                    payload["timestamp"] = timestamp
                    self._progress_handler(payload)
                except Exception:
                    pass

        def _run() -> None:
            status = "completed"
            message: Optional[str] = None
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cfg = config_from_dict(config_payload, base=Config())
                trainer = SubtitleTrainer(
                    cfg,
                    progress_callback=_progress,
                    stop_event=self._stop_event,
                )
                trainer.run()
                status = trainer.status
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if message:
                        self.message = message
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._launch(_run)

    def stop(self) -> bool:
        with self._lock:
            if self.status != "running":
                return False
            self._stop_event.set()
            self.message = "Arrêt demandé par l'utilisateur"
            return True


class TokenizerJob(JobBase):
    def start(self, config_payload: Dict[str, Any]) -> None:
        with self._lock:
            if self.status == "running":
                raise RuntimeError("Tokenizer job already running")
            self.status = "running"
            self.started_at = time.time()
            self.ended_at = None
            self.message = None
            self.details = {
                "config": dict(config_payload),
                "processed": 0,
                "total_files": 0,
            }

        def _progress(update: Dict[str, Any]) -> None:
            with self._lock:
                self.details.update(update)
                self.details["updated_at"] = time.time()

        def _run() -> None:
            status = "completed"
            message: Optional[str] = None
            summary: Optional[Dict[str, Any]] = None
            try:
                cfg = _build_tokenizer_config(config_payload)
                summary = train_tokenizer(cfg, progress_cb=_progress)
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                message = str(exc)
            finally:
                with self._lock:
                    self.status = status
                    self.ended_at = time.time()
                    if summary:
                        self.details.update(summary)
                        files_used = summary.get("files_used")
                        if isinstance(files_used, int):
                            self.details["processed"] = files_used
                            self.details["processed_files"] = files_used
                            self.details.setdefault("total_files", files_used)
                    if message:
                        self.message = message

        self._launch(_run)


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _build_tokenizer_config(payload: Dict[str, Any]) -> TokenizerConfig:
    name = str(payload.get("name", "wiki-bpe")).strip() or "tokenizer"
    input_dir = Path(payload.get("input_dir") or TOKENIZER_DEFAULT_INPUT)
    output_dir = Path(payload.get("output_dir") or TOKENIZER_DEFAULT_OUTPUT)
    vocab_size = _as_int(payload.get("vocab_size"), 32_000) or 32_000
    min_frequency = _as_int(payload.get("min_frequency"), 2) or 2
    limit_files = _as_int(payload.get("limit_files"))
    limit_mb = _as_float(payload.get("limit_mb"))
    limit_bytes = None if limit_mb is None else int(limit_mb * 1024 * 1024)
    lowercase = _as_bool(payload.get("lowercase"), False)

    return TokenizerConfig(
        name=name,
        input_dir=input_dir,
        output_dir=output_dir,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        lowercase=lowercase,
        limit_files=limit_files,
        limit_bytes=limit_bytes,
    )


def _resolve_tokenizer_path(raw: Optional[str]) -> Optional[Path]:
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = TOKENIZER_DEFAULT_OUTPUT / candidate
    if candidate.is_dir():
        candidate = candidate / "tokenizer.json"
    if candidate.exists():
        return candidate
    return None


def _normalise_device(value: Optional[str]) -> str:
    if value is None:
        target = "auto"
    else:
        target = str(value).strip().lower()
    if target in {"", "auto"}:
        return DEFAULT_DEVICE
    if target.startswith("cuda") and DEFAULT_DEVICE != "cuda":
        return "cpu"
    return str(value)


@dataclass
class ServerConfig:
    host: str
    port: int
    run_dir: Optional[Path]
    checkpoint: Optional[Path]
    device: str
    max_new_tokens: int
    temperature: float
    top_k: int


def create_app(config: ServerConfig) -> Flask:
    app = Flask(__name__)
    default_device = _normalise_device(config.device)
    state_lock = threading.Lock()
    app_state: Dict[str, Any] = {
        "selected_run_dir": config.run_dir,
        "runner": None,
        "runner_checkpoint": str(config.checkpoint) if config.checkpoint else None,
        "defaults": {
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_k": config.top_k,
            "device": default_device,
        },
        "selection_version": 0,
        "latest_run_dir": None,
        "latest_run_name": None,
    }

    def select_locked(run_dir: Optional[Path]) -> int:
        # Never pair the previous model with new metadata, even on load failure.
        app_state["selection_version"] += 1
        app_state["selected_run_dir"] = run_dir
        app_state["runner"] = None
        app_state["runner_checkpoint"] = None
        return app_state["selection_version"]

    def progress_handler(update: Dict[str, Any]) -> None:
        run_dir = update.get("run_dir")
        if not run_dir:
            return
        event = update.get("event")
        target_dir = Path(run_dir)
        with state_lock:
            app_state["latest_run_dir"] = target_dir
            app_state["latest_run_name"] = target_dir.name
            if event in {"run_created", "run_resumed"} or app_state.get("selected_run_dir") is None:
                select_locked(target_dir)
            if app_state["selected_run_dir"] != target_dir:
                return
            version = app_state["selection_version"]
            default_device_snapshot = app_state["defaults"].get("device", config.device)
        if event == "finished":
            checkpoint = find_checkpoint_for_run(target_dir)
            if checkpoint is not None:
                try:
                    load_runner(checkpoint, default_device_snapshot, version)
                except Exception:
                    pass

    data_manager = DataPreparationManager()
    training_job = TrainingJob(progress_handler=progress_handler)
    tokenizer_job = TokenizerJob()

    def load_runner(checkpoint_path: Path, device: str, version: int) -> Optional[ModelRunner]:
        runner = ModelRunner(checkpoint_path, _normalise_device(device))
        with state_lock:
            if app_state["selection_version"] != version:
                return None
            app_state["runner"] = runner
            app_state["runner_checkpoint"] = str(checkpoint_path)
            app_state["defaults"]["device"] = str(runner.device)
        return runner

    if config.checkpoint and config.checkpoint.exists():
        try:
            load_runner(config.checkpoint, config.device, 0)
        except Exception:
            pass

    def selected_run_dir() -> Optional[Path]:
        with state_lock:
            run_dir = app_state.get("selected_run_dir")
        if run_dir is None:
            return None
        return Path(run_dir)

    def current_defaults() -> Dict[str, Any]:
        with state_lock:
            return dict(app_state["defaults"])

    @app.before_request
    def validate_request() -> Any:
        if request.method != "POST" or request.path == "/train/stop":
            return None
        if not isinstance(request.get_json(silent=True), dict):
            return jsonify({"error": "Un objet JSON est requis."}), 400
        if request.path in {"/train", "/train/resume"} and torch is None:
            return jsonify({"error": "Installez PyTorch pour entraîner un modèle."}), 503
        if request.path in {"/tokenizer/train", "/tokenizer/test"} and Tokenizer is None:
            return jsonify({"error": "Installez tokenizers pour cette opération."}), 503
        return None

    @app.get("/metadata")
    def get_metadata() -> Any:
        with state_lock:
            run_dir = app_state["selected_run_dir"]
            runner = app_state["runner"]
        run_meta = load_json(run_dir / "metadata.json") if run_dir else None
        checkpoint_path = None
        if run_dir is not None:
            checkpoint = find_checkpoint_for_run(run_dir)
            checkpoint_path = str(checkpoint) if checkpoint is not None else None

        model_meta = None
        if runner is not None:
            summary_cfg = runner.summary.get("config", {}) if isinstance(runner.summary, dict) else {}
            model_meta = {
                "checkpoint": str(runner.checkpoint_path),
                "device": str(runner.device),
                "block_size": runner.cfg.block_size,
                "embed_dim": runner.cfg.embed_dim,
                "num_layers": runner.cfg.num_layers,
                "num_heads": runner.cfg.num_heads,
                "layernorm_dim": summary_cfg.get("layernorm_dim"),
                "head_dim": summary_cfg.get("head_dim"),
                "summary": runner.summary,
            }

        runs_list = collect_run_entries()
        summary_payload = None
        if runner is not None:
            summary_payload = runner.summary
        elif run_meta:
            summary_payload = run_meta.get("model_summary")

        with state_lock:
            defaults_snapshot = dict(app_state["defaults"])
            latest_run_dir = app_state.get("latest_run_dir")
            latest_run_name = app_state.get("latest_run_name")

        payload = {
            "run": run_meta,
            "model": model_meta,
            "defaults": defaults_snapshot,
            "runs": runs_list,
            "current_run": run_dir.name if run_dir else None,
            "current_run_path": str(run_dir) if run_dir else None,
            "checkpoint_path": checkpoint_path,
            "checkpoint_loaded": runner is not None,
            "model_summary": summary_payload,
            "jobs": {
                "data": data_manager.snapshot(),
                "training": training_job.snapshot(),
                "tokenizer": tokenizer_job.snapshot(),
            },
            "latest_run_path": str(latest_run_dir) if latest_run_dir else None,
            "latest_run_name": latest_run_name,
            "data_catalog": compute_data_catalog(),
            "data_history": load_data_history(),
            "capabilities": {"training": torch is not None, "tokenizer": Tokenizer is not None},
            "training_presets": MODEL_ARCH_PRESETS,
            "tokenizers": collect_tokenizer_entries(),
            "tokenizer_defaults": {
                "input_dir": str(TOKENIZER_DEFAULT_INPUT),
                "output_dir": str(TOKENIZER_DEFAULT_OUTPUT),
                "name": "wiki-bpe",
                "vocab_size": 32_000,
                "min_frequency": 2,
                "lowercase": False,
            },
        }
        return jsonify(payload)

    @app.get("/metrics")
    def get_metrics() -> Any:
        run_dir = selected_run_dir()
        if run_dir is None:
            return jsonify({"train": [], "val": []})
        metrics_path = run_dir / "metrics.jsonl"
        train: List[Dict[str, Any]] = []
        val: List[Dict[str, Any]] = []
        for record in read_records(metrics_path):
            if record.get("split") == "train":
                train.append(record)
            elif record.get("split") == "val":
                val.append(record)
        return jsonify({"train": train, "val": val})

    @app.get("/visuals")
    def get_visuals() -> Any:
        run_dir = selected_run_dir()
        if run_dir is None:
            return jsonify({"records": []})
        records = deque(read_records(run_dir / "visuals.jsonl"), maxlen=60)
        return jsonify({"records": list(records)})

    @app.get("/runs")
    def list_runs() -> Any:
        return jsonify({"runs": collect_run_entries()})

    @app.post("/select")
    def select_run() -> Any:
        data = request.get_json(silent=True) or {}
        requested = data.get("run")
        if not isinstance(requested, str) or not requested.strip():
            return jsonify({"error": "Field 'run' is required"}), 400
        run_path = Path(requested)
        if not run_path.is_absolute():
            run_path = RUNS_ROOT / requested
        if not run_path.exists() or not run_path.is_dir():
            return jsonify({"error": f"Run directory not found: {requested}"}), 404

        with state_lock:
            version = select_locked(run_path)
            device = data.get("device", app_state["defaults"].get("device", config.device))
        checkpoint = find_checkpoint_for_run(run_path)
        runner = None
        message = None
        if checkpoint is not None:
            try:
                runner = load_runner(checkpoint, device, version)
            except Exception as exc:  # noqa: BLE001
                message = f"Impossible de charger le checkpoint: {exc}"
        else:
            message = "Aucun checkpoint disponible pour ce run."
        with state_lock:
            if app_state["selection_version"] != version:
                return jsonify({"error": "Une autre sélection a remplacé ce run."}), 409
        meta = load_json(run_path / "metadata.json") or {}
        summary = runner.summary if runner is not None else meta.get("model_summary")
        payload = {
            "selected": run_path.name,
            "path": str(run_path),
            "checkpoint_path": str(checkpoint) if checkpoint is not None else None,
            "checkpoint_loaded": runner is not None,
            "message": message,
            "model_summary": summary,
            "run_config": meta.get("config"),
        }
        return jsonify(payload)

    @app.post("/chat")
    def chat() -> Any:
        data = request.get_json()
        with state_lock:
            runner = app_state["runner"]
            selected = app_state["selected_run_dir"]
            defaults = dict(app_state["defaults"])
        if runner is None:
            return jsonify({"error": "Aucun modèle chargé pour ce run."}), 503
        if data.get("run") and data["run"] != str(selected):
            return jsonify({"error": "Le run actif a changé. Actualisez le tableau de bord."}), 409
        raw_prompt = data.get("prompt", "")
        context = data.get("context", "")
        if not isinstance(raw_prompt, str) or not isinstance(context, str):
            return jsonify({"error": "Le message et le contexte doivent être du texte."}), 400
        try:
            max_new_tokens = int(str(data.get("max_new_tokens", defaults["max_new_tokens"])))
            temperature = float(str(data.get("temperature", defaults["temperature"])))
            top_k = int(str(data.get("top_k", defaults["top_k"])))
            if max_new_tokens <= 0 or top_k < 0 or not math.isfinite(temperature) or temperature <= 0:
                raise ValueError
        except (ValueError, OverflowError):
            return jsonify({"error": "Vérifiez le nombre de tokens, la température et le top-k."}), 400

        user_message = raw_prompt.strip()
        if not user_message:
            return jsonify({"error": "Le message utilisateur est vide."}), 400

        normalized_context = context.rstrip()
        if normalized_context:
            normalized_context += "\n"

        formatted_prompt = f"Utilisateur: {user_message}\nAssistant: "

        try:
            result = runner.generate(
                formatted_prompt,
                max_new_tokens,
                temperature,
                top_k,
                context=normalized_context,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500
        return jsonify(result)

    @app.post("/data/prepare")
    def trigger_data_prep() -> Any:
        data = request.get_json(silent=True) or {}
        task = str(data.get("task", "subtitles")).strip().lower()
        if task not in {"subtitles", "linkedin", "instagram", "wikipedia", "fineweb", "oscar"}:
            return jsonify({"error": "Tâche inconnue."}), 400
        if task == "subtitles" and any(
            key in data and not isinstance(data[key], str) for key in ("source_dir", "target_dir")
        ):
            return jsonify({"error": "Dossier de sous-titres invalide."}), 400
        params = {key: value for key, value in data.items() if key != "task"}
        try:
            job = data_manager.start(task, **params)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify({"status": "started", "job": job.snapshot()})

    @app.get("/data/status")
    def cleaning_status() -> Any:
        return jsonify(data_manager.snapshot())

    @app.post("/train")
    def trigger_training() -> Any:
        data = request.get_json(silent=True) or {}
        config_payload = data.get("config")
        if config_payload is None:
            config_payload = dict(data)
        if not isinstance(config_payload, dict):
            return jsonify({"error": "Configuration d’entraînement invalide."}), 400
        config_payload = dict(config_payload)
        run_name = config_payload.get("run_name")
        if run_name is not None and not isinstance(run_name, str):
            return jsonify({"error": "Nom de run invalide."}), 400
        if run_name and config_payload.get("log_dir", True):
            try:
                directory = Path(config_payload.get("log_dir") or RUNS_ROOT) / run_name
            except TypeError:
                return jsonify({"error": "Répertoire de run invalide."}), 400
            if directory.exists() and not config_payload.get("resume_run_dir"):
                return jsonify({"error": "Ce run existe déjà. Reprenez-le ou choisissez un autre nom."}), 409
        fallback_device = current_defaults().get("device", default_device)
        config_payload.setdefault("device", fallback_device)
        config_payload["device"] = _normalise_device(config_payload.get("device"))
        try:
            training_job.start(config_payload)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify({"status": "started", "job": training_job.snapshot()})

    @app.get("/train/status")
    def training_status() -> Any:
        return jsonify(training_job.snapshot())

    @app.post("/train/resume")
    def resume_training() -> Any:
        data = request.get_json(silent=True) or {}
        requested_run = data.get("run")
        if not isinstance(requested_run, str) or not requested_run.strip():
            return jsonify({"error": "Champ 'run' requis"}), 400
        run_dir = Path(requested_run)
        if not run_dir.is_absolute():
            run_dir = RUNS_ROOT / requested_run
        if not run_dir.exists() or not run_dir.is_dir():
            return jsonify({"error": f"Run introuvable: {requested_run}"}), 404

        checkpoint_raw = data.get("checkpoint")
        if checkpoint_raw is not None and not isinstance(checkpoint_raw, str):
            return jsonify({"error": "Chemin de checkpoint invalide."}), 400
        if checkpoint_raw:
            checkpoint_path = Path(checkpoint_raw)
            if not checkpoint_path.is_absolute():
                checkpoint_path = run_dir / checkpoint_raw
        else:
            checkpoint_path = find_checkpoint_for_run(run_dir)
        if checkpoint_path is None or not checkpoint_path.is_file():
            return jsonify({"error": "Aucun checkpoint disponible pour ce run."}), 404

        metadata = load_json(run_dir / "metadata.json") or {}
        config_payload = metadata.get("config")
        if not isinstance(config_payload, dict):
            return jsonify({"error": "Configuration introuvable pour ce run."}), 400
        config_payload = dict(config_payload)

        max_steps_raw = data.get("max_steps")
        if max_steps_raw is not None:
            try:
                config_payload["max_steps"] = int(str(max_steps_raw))
            except (TypeError, ValueError):
                return jsonify({"error": "max_steps doit être un entier"}), 400

        try:
            checkpoint_data = load_checkpoint(checkpoint_path)
            resume_step = int(checkpoint_data.get("step", 0))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Lecture du checkpoint impossible: {exc}"}), 500
        del checkpoint_data

        target_steps = _as_int(config_payload.get("max_steps"))
        if target_steps is None or target_steps <= resume_step:
            return jsonify({
                "error": f"max_steps ({target_steps}) doit être supérieur à l'étape actuelle ({resume_step})."
            }), 400

        config_payload["resume_checkpoint"] = str(checkpoint_path)
        config_payload["resume_run_dir"] = str(run_dir)
        config_payload["run_name"] = metadata.get("run_name") or run_dir.name
        config_payload["log_dir"] = str(run_dir.parent)

        extras = config_payload.get("extra_data_dirs")
        if extras is None:
            config_payload["extra_data_dirs"] = []
        elif isinstance(extras, list):
            config_payload["extra_data_dirs"] = extras
        else:
            config_payload["extra_data_dirs"] = [str(extras)]

        if not config_payload.get("device"):
            config_payload["device"] = current_defaults().get("device", DEFAULT_DEVICE)

        # Ensure sample prompt defaults exist when missing (Backward compat)
        config_payload.setdefault("sample_prompt", "Bonjour je suis ")

        try:
            training_job.start(config_payload)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        snapshot = training_job.snapshot()
        snapshot["resume_step"] = resume_step
        return jsonify({"status": "started", "job": snapshot})

    @app.post("/train/stop")
    def stop_training() -> Any:
        if training_job.stop():
            return jsonify({"status": "stopping"})
        return jsonify({"status": "idle"}), 409

    @app.post("/tokenizer/train")
    def tokenizer_train() -> Any:
        config_payload = request.get_json(silent=True) or {}
        try:
            tokenizer_job.start(config_payload)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify({"status": "started", "job": tokenizer_job.snapshot()})

    @app.get("/tokenizer/status")
    def tokenizer_status() -> Any:
        return jsonify(tokenizer_job.snapshot())

    @app.post("/tokenizer/test")
    def tokenizer_test() -> Any:
        data = request.get_json(silent=True) or {}
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Champ 'text' requis"}), 400

        tokenizer_path = data.get("tokenizer_path")
        if tokenizer_path is not None and not isinstance(tokenizer_path, str):
            return jsonify({"error": "Chemin de tokenizer invalide."}), 400
        resolved = _resolve_tokenizer_path(tokenizer_path)
        if resolved is None and not tokenizer_path:
            entries = collect_tokenizer_entries()
            if not entries:
                return jsonify({"error": "Aucun tokenizer disponible"}), 404
            resolved = _resolve_tokenizer_path(entries[0].get("tokenizer_path") or entries[0].get("path"))
        if resolved is None or not resolved.exists():
            return jsonify({"error": "Tokenizer introuvable"}), 404

        try:
            tokenizer = Tokenizer.from_file(str(resolved))
            sample_text = str(text)
            encoding = tokenizer.encode(sample_text)

            decoded_tokens: list[str] = []
            offsets = getattr(encoding, "offsets", None)
            if offsets:
                try:
                    decoded_tokens = [sample_text[start:end] for (start, end) in offsets]
                except Exception:
                    decoded_tokens = []
            if not decoded_tokens:
                decoder = getattr(tokenizer, "decoder", None)
                if decoder is not None:
                    try:
                        decoded_tokens = [decoder.decode([token]) for token in encoding.tokens]
                    except Exception:
                        decoded_tokens = []
            if not decoded_tokens:
                # Fallback: replace ByteLevel markers for readability.
                decoded_tokens = [token.replace("Ġ", " ").replace("Ċ", "\n") for token in encoding.tokens]
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Échec encodage tokenizer: {exc}"}), 500

        return jsonify(
            {
                "tokenizer_path": str(resolved),
                "tokens": encoding.tokens,
                "ids": encoding.ids,
                "attention_mask": encoding.attention_mask,
                "length": len(encoding.ids),
                "tokens_pretty": decoded_tokens,
            }
        )

    perform_startup_checks(app)
    return app


def perform_startup_checks(app: Flask) -> None:
    probes = [
        ("GET", "/metadata"),
        ("GET", "/metrics"),
        ("GET", "/runs"),
        ("GET", "/visuals"),
        ("GET", "/data/status"),
        ("GET", "/train/status"),
        ("GET", "/tokenizer/status"),
    ]
    with app.test_client() as client:
        for method, endpoint in probes:
            try:
                response = client.open(endpoint, method=method)
            except Exception as exc:  # noqa: BLE001
                app.logger.error("Startup probe failed for %s %s: %s", method, endpoint, exc)
                continue
            if response.status_code >= 500:
                app.logger.error(
                    "Startup probe %s %s returned status %s", method, endpoint, response.status_code
                )
            else:
                app.logger.debug(
                    "Startup probe %s %s -> %s", method, endpoint, response.status_code
                )


def parse_args() -> ServerConfig:
    parser = argparse.ArgumentParser(description="Subtitle transformer dashboard API")
    parser.add_argument("--run-dir", type=Path, default=None, help="Run directory containing metrics.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to load for chat")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to expose the dashboard")
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Device used for chat inference (default: auto-detect)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=120, help="Default max tokens for chat completions")
    parser.add_argument("--temperature", type=float, default=0.8, help="Default sampling temperature")
    parser.add_argument("--top-k", type=int, default=50, help="Default top-k sampling value")
    args = parser.parse_args()

    run_dir = args.run_dir
    if run_dir is None:
        latest = collect_run_entries()
        run_dir = Path(latest[0]["path"]) if latest else None
    checkpoint = args.checkpoint
    if checkpoint is None and run_dir is not None:
        candidate = find_checkpoint_for_run(run_dir)
        if candidate is not None:
            checkpoint = candidate
    if checkpoint is None and run_dir is None and DEFAULT_CHECKPOINT.is_file():
        checkpoint = DEFAULT_CHECKPOINT

    return ServerConfig(
        host=args.host,
        port=args.port,
        run_dir=run_dir,
        checkpoint=checkpoint,
        device=_normalise_device(args.device),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )


def main() -> None:
    config = parse_args()
    app = create_app(config)
    app.run(host=config.host, port=config.port, threaded=True)


if __name__ == "__main__":
    main()
