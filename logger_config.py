"""
Centralized logging configuration for the EEG-BCI Knowledge Distillation benchmark.

Provides:
  - Console logging with colored, human-readable output
  - File logging with structured JSON lines (one JSON object per log entry)
  - Metric-specific logging for experiment tracking
  - Automatic directory creation for log files
  - Per-run log files with timestamp-based naming

Usage:
    from logger_config import setup_logger, log_metric, log_phase_start, log_phase_end, log_experiment_config

    logger = setup_logger(
        experiment_name="distill_eegnet",
        teacher_name="labram",
        student_name="eegnet",
    )

    logger.info("Starting experiment")
    log_experiment_config(logger, config_dict)
    log_phase_start(logger, phase="A", subject_id=1)
    log_metric(logger, phase="A", subject_id=1, epoch=10, metric="accuracy", value=0.72)
    log_phase_end(logger, phase="A", subject_id=1, metrics={"accuracy": 0.72, "kappa": 0.63})
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

LOG_DIR = Path(__file__).parent / "logs"
RESULTS_DIR = Path(__file__).parent / "results"


# ──────────────────────────────────────────────────────────────────────────────
# Custom JSON Formatter
# ──────────────────────────────────────────────────────────────────────────────

class JSONFormatter(logging.Formatter):
    """Formats log records as JSON lines for structured, machine-readable logs."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Attach any extra fields passed via `extra={}` or set on the record
        for key in ("experiment", "teacher", "student", "phase", "subject_id",
                     "epoch", "metric_name", "metric_value", "dataset",
                     "event_type", "duration_s", "config", "metrics",
                     "confusion_matrix", "params_count", "latency_ms",
                     "training_time_s"):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


# ──────────────────────────────────────────────────────────────────────────────
# Custom Console Formatter (colored, human-readable)
# ──────────────────────────────────────────────────────────────────────────────

class ConsoleFormatter(logging.Formatter):
    """Colored console output with level-specific formatting."""

    COLORS = {
        "DEBUG":    "\033[36m",     # Cyan
        "INFO":     "\033[32m",     # Green
        "WARNING":  "\033[33m",     # Yellow
        "ERROR":    "\033[31m",     # Red
        "CRITICAL": "\033[1;31m",   # Bold Red
    }
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Icons for event types
    ICONS = {
        "phase_start":      "🚀",
        "phase_end":        "✅",
        "metric":           "📊",
        "config":           "⚙️",
        "checkpoint_saved": "💾",
        "error":            "❌",
        "summary":          "📋",
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        reset = self.RESET

        # Timestamp
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")

        # Event-specific formatting
        event_type = getattr(record, "event_type", None)
        icon = self.ICONS.get(event_type, "")

        # Phase / subject context
        phase = getattr(record, "phase", None)
        subject_id = getattr(record, "subject_id", None)
        context_parts = []
        if phase:
            context_parts.append(f"Phase {phase}")
        if subject_id is not None:
            context_parts.append(f"S{subject_id:02d}")
        context = f" [{'/'.join(context_parts)}]" if context_parts else ""

        # Metric-specific formatting
        metric_name = getattr(record, "metric_name", None)
        metric_value = getattr(record, "metric_value", None)
        if metric_name and metric_value is not None:
            if isinstance(metric_value, float):
                metric_str = f" │ {metric_name}={metric_value:.4f}"
            else:
                metric_str = f" │ {metric_name}={metric_value}"
        else:
            metric_str = ""

        # Epoch info
        epoch = getattr(record, "epoch", None)
        epoch_str = f" [epoch {epoch}]" if epoch is not None else ""

        msg = record.getMessage()

        return (
            f"{self.DIM}{ts}{reset} "
            f"{color}{record.levelname:<8}{reset} "
            f"{icon} "
            f"{self.BOLD}{msg}{reset}"
            f"{context}{epoch_str}{metric_str}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Logger Setup
# ──────────────────────────────────────────────────────────────────────────────

def setup_logger(
    experiment_name: str,
    teacher_name: str = "",
    student_name: str = "",
    log_level: int = logging.DEBUG,
    console_level: int = logging.INFO,
) -> logging.Logger:
    """
    Set up a logger with both console and JSON file handlers.

    Args:
        experiment_name: Name of the experiment (e.g., "distill_eegnet").
        teacher_name: Name of the teacher model (e.g., "labram").
        student_name: Name of the student model (e.g., "eegnet").
        log_level: Minimum level for file logging (captures everything).
        console_level: Minimum level for console output.

    Returns:
        Configured logger instance.
    """
    # Create unique logger name
    logger_name = f"kd.{experiment_name}"
    if teacher_name:
        logger_name += f".{teacher_name}"
    if student_name:
        logger_name += f".{student_name}"

    logger = logging.getLogger(logger_name)

    # Avoid duplicate handlers if setup_logger is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    # ── Timestamp for this run ──
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Log directory ──
    log_subdir = LOG_DIR / experiment_name
    log_subdir.mkdir(parents=True, exist_ok=True)

    # ── JSON file handler (structured, machine-readable) ──
    json_filename = f"{run_timestamp}"
    if teacher_name:
        json_filename += f"_{teacher_name}"
    if student_name:
        json_filename += f"_{student_name}"
    json_filename += ".jsonl"

    json_handler = logging.FileHandler(
        log_subdir / json_filename,
        encoding="utf-8",
    )
    json_handler.setLevel(log_level)
    json_handler.setFormatter(JSONFormatter())
    logger.addHandler(json_handler)

    # ── Human-readable file handler ──
    readable_filename = json_filename.replace(".jsonl", ".log")
    readable_handler = logging.FileHandler(
        log_subdir / readable_filename,
        encoding="utf-8",
    )
    readable_handler.setLevel(log_level)
    readable_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s │ %(levelname)-8s │ %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(readable_handler)

    # ── Console handler (colored) ──
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(ConsoleFormatter())
    logger.addHandler(console_handler)

    # ── Initial log entry ──
    logger.info(
        f"Logger initialized: {logger_name}",
        extra={
            "event_type": "config",
            "experiment": experiment_name,
            "teacher": teacher_name,
            "student": student_name,
        },
    )

    return logger


# ──────────────────────────────────────────────────────────────────────────────
# Structured Logging Helpers
# ──────────────────────────────────────────────────────────────────────────────

def log_experiment_config(logger: logging.Logger, config: dict[str, Any]) -> None:
    """Log the full experiment configuration at the start of a run."""
    logger.info(
        f"Experiment config: {json.dumps(config, indent=2, default=str)}",
        extra={
            "event_type": "config",
            "config": config,
        },
    )


def log_phase_start(
    logger: logging.Logger,
    phase: str,
    subject_id: int,
    teacher_name: str = "",
    extra_info: dict[str, Any] | None = None,
) -> float:
    """
    Log the start of a training phase. Returns the start timestamp for duration tracking.

    Args:
        logger: Logger instance.
        phase: Phase identifier ("A", "B", or "C").
        subject_id: Subject number (1-9 for BCI Comp IV 2a).
        teacher_name: Teacher model name (relevant for Phase B/C).
        extra_info: Additional context to log.

    Returns:
        Start time (use with log_phase_end to compute duration).
    """
    phase_names = {
        "A": "Standalone Training",
        "B": "Knowledge Distillation",
        "C": "KD + RL Fine-Tuning",
    }
    phase_label = phase_names.get(phase, phase)

    msg = f"Starting {phase_label}"
    if teacher_name and phase in ("B", "C"):
        msg += f" (teacher: {teacher_name})"

    extras = {
        "event_type": "phase_start",
        "phase": phase,
        "subject_id": subject_id,
    }
    if teacher_name:
        extras["teacher"] = teacher_name
    if extra_info:
        extras.update(extra_info)

    logger.info(msg, extra=extras)
    return time.time()


def log_phase_end(
    logger: logging.Logger,
    phase: str,
    subject_id: int,
    metrics: dict[str, Any],
    start_time: float | None = None,
    teacher_name: str = "",
) -> None:
    """
    Log the end of a training phase with all collected metrics.

    Args:
        logger: Logger instance.
        phase: Phase identifier ("A", "B", or "C").
        subject_id: Subject number.
        metrics: Dictionary of all metrics for this phase.
        start_time: Start time from log_phase_start (for duration).
        teacher_name: Teacher model name.
    """
    phase_names = {
        "A": "Standalone Training",
        "B": "Knowledge Distillation",
        "C": "KD + RL Fine-Tuning",
    }
    phase_label = phase_names.get(phase, phase)

    duration = time.time() - start_time if start_time else None

    # Build summary string
    summary_parts = []
    for key in ("accuracy", "kappa", "f1_macro"):
        if key in metrics:
            summary_parts.append(f"{key}={metrics[key]:.4f}")
    if duration:
        summary_parts.append(f"time={duration:.1f}s")
    summary = " │ ".join(summary_parts)

    msg = f"Completed {phase_label}: {summary}"

    extras: dict[str, Any] = {
        "event_type": "phase_end",
        "phase": phase,
        "subject_id": subject_id,
        "metrics": metrics,
    }
    if duration:
        extras["duration_s"] = round(duration, 2)
        extras["training_time_s"] = round(duration, 2)
    if teacher_name:
        extras["teacher"] = teacher_name

    logger.info(msg, extra=extras)


def log_metric(
    logger: logging.Logger,
    phase: str,
    subject_id: int,
    epoch: int,
    metric_name: str,
    metric_value: float | int,
    teacher_name: str = "",
) -> None:
    """
    Log a single metric value during training (e.g., per-epoch loss/accuracy).

    Args:
        logger: Logger instance.
        phase: Phase identifier.
        subject_id: Subject number.
        epoch: Current epoch number.
        metric_name: Name of the metric (e.g., "train_loss", "val_accuracy").
        metric_value: The metric value.
        teacher_name: Teacher model name.
    """
    extras: dict[str, Any] = {
        "event_type": "metric",
        "phase": phase,
        "subject_id": subject_id,
        "epoch": epoch,
        "metric_name": metric_name,
        "metric_value": metric_value,
    }
    if teacher_name:
        extras["teacher"] = teacher_name

    logger.debug(
        f"{metric_name}",
        extra=extras,
    )


def log_epoch_summary(
    logger: logging.Logger,
    phase: str,
    subject_id: int,
    epoch: int,
    train_loss: float,
    val_loss: float | None = None,
    val_accuracy: float | None = None,
    lr: float | None = None,
    teacher_name: str = "",
) -> None:
    """Log a summary of one training epoch."""
    parts = [f"train_loss={train_loss:.4f}"]
    if val_loss is not None:
        parts.append(f"val_loss={val_loss:.4f}")
    if val_accuracy is not None:
        parts.append(f"val_acc={val_accuracy:.4f}")
    if lr is not None:
        parts.append(f"lr={lr:.2e}")

    msg = " │ ".join(parts)

    extras: dict[str, Any] = {
        "event_type": "metric",
        "phase": phase,
        "subject_id": subject_id,
        "epoch": epoch,
        "metric_name": "epoch_summary",
        "metric_value": val_accuracy or train_loss,
    }
    if teacher_name:
        extras["teacher"] = teacher_name

    logger.info(msg, extra=extras)


def log_checkpoint_saved(
    logger: logging.Logger,
    path: str | Path,
    phase: str,
    subject_id: int,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Log that a model checkpoint was saved."""
    logger.info(
        f"Checkpoint saved: {path}",
        extra={
            "event_type": "checkpoint_saved",
            "phase": phase,
            "subject_id": subject_id,
            "metrics": metrics,
        },
    )


def log_model_info(
    logger: logging.Logger,
    model_name: str,
    params_count: int,
    trainable_params: int | None = None,
    role: str = "student",
) -> None:
    """Log model architecture information."""
    trainable_str = ""
    if trainable_params is not None:
        frozen = params_count - trainable_params
        trainable_str = f" │ trainable={trainable_params:,} │ frozen={frozen:,}"

    logger.info(
        f"{role.capitalize()} model: {model_name} │ total_params={params_count:,}{trainable_str}",
        extra={
            "event_type": "config",
            "params_count": params_count,
        },
    )


def log_latency(
    logger: logging.Logger,
    model_name: str,
    latency_ms: float,
    warmup_runs: int = 100,
    timed_runs: int = 1000,
) -> None:
    """Log inference latency measurement."""
    logger.info(
        f"Inference latency: {model_name} │ {latency_ms:.3f} ms/trial │ ({warmup_runs} warmup, {timed_runs} timed)",
        extra={
            "event_type": "metric",
            "metric_name": "inference_latency_ms",
            "metric_value": latency_ms,
            "latency_ms": latency_ms,
        },
    )


def log_subject_summary(
    logger: logging.Logger,
    subject_id: int,
    phase_results: dict[str, dict[str, Any]],
    teacher_name: str = "",
) -> None:
    """
    Log a summary of all phases for a single subject.

    Args:
        phase_results: e.g., {"A": {"accuracy": 0.65, ...}, "B": {...}, "C": {...}}
    """
    lines = [f"Subject {subject_id:02d} summary:"]
    for phase, metrics in sorted(phase_results.items()):
        acc = metrics.get("accuracy", 0)
        kappa = metrics.get("kappa", 0)
        f1 = metrics.get("f1_macro", 0)
        t = metrics.get("training_time_s", 0)
        lines.append(f"  Phase {phase}: acc={acc:.4f} │ κ={kappa:.4f} │ f1={f1:.4f} │ time={t:.1f}s")

    # Compute deltas if B and C exist
    if "A" in phase_results and "B" in phase_results:
        kd_delta = phase_results["B"]["accuracy"] - phase_results["A"]["accuracy"]
        lines.append(f"  KD Δ = {kd_delta:+.4f}")
    if "B" in phase_results and "C" in phase_results:
        rl_delta = phase_results["C"]["accuracy"] - phase_results["B"]["accuracy"]
        lines.append(f"  RL Δ = {rl_delta:+.4f}")

    msg = "\n".join(lines)
    logger.info(
        msg,
        extra={
            "event_type": "summary",
            "subject_id": subject_id,
            "metrics": phase_results,
            "teacher": teacher_name,
        },
    )


def log_experiment_summary(
    logger: logging.Logger,
    all_subjects: dict[int, dict[str, dict[str, Any]]],
    teacher_name: str = "",
    student_name: str = "",
) -> None:
    """
    Log the final cross-subject summary with mean ± std.

    Args:
        all_subjects: {subject_id: {phase: {metric: value}}}
    """
    import numpy as np

    phases_present = set()
    for subj_data in all_subjects.values():
        phases_present.update(subj_data.keys())

    lines = [f"{'='*60}", f"EXPERIMENT SUMMARY: {student_name} (teacher: {teacher_name})", f"{'='*60}"]

    for phase in sorted(phases_present):
        accs = [
            all_subjects[s][phase]["accuracy"]
            for s in all_subjects if phase in all_subjects[s]
        ]
        kappas = [
            all_subjects[s][phase]["kappa"]
            for s in all_subjects if phase in all_subjects[s]
        ]
        f1s = [
            all_subjects[s][phase].get("f1_macro", 0)
            for s in all_subjects if phase in all_subjects[s]
        ]

        lines.append(
            f"  Phase {phase}: "
            f"acc={np.mean(accs):.4f}±{np.std(accs):.4f} │ "
            f"κ={np.mean(kappas):.4f}±{np.std(kappas):.4f} │ "
            f"f1={np.mean(f1s):.4f}±{np.std(f1s):.4f}"
        )

    # Cross-subject deltas
    if "A" in phases_present and "B" in phases_present:
        kd_deltas = [
            all_subjects[s]["B"]["accuracy"] - all_subjects[s]["A"]["accuracy"]
            for s in all_subjects if "A" in all_subjects[s] and "B" in all_subjects[s]
        ]
        lines.append(f"  KD Δ (mean): {np.mean(kd_deltas):+.4f}±{np.std(kd_deltas):.4f}")

    if "B" in phases_present and "C" in phases_present:
        rl_deltas = [
            all_subjects[s]["C"]["accuracy"] - all_subjects[s]["B"]["accuracy"]
            for s in all_subjects if "B" in all_subjects[s] and "C" in all_subjects[s]
        ]
        lines.append(f"  RL Δ (mean): {np.mean(rl_deltas):+.4f}±{np.std(rl_deltas):.4f}")

    lines.append(f"{'='*60}")
    msg = "\n".join(lines)

    logger.info(
        msg,
        extra={
            "event_type": "summary",
            "teacher": teacher_name,
            "student": student_name,
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Results Persistence
# ──────────────────────────────────────────────────────────────────────────────

def save_results_json(
    teacher_name: str,
    student_name: str,
    dataset_name: str,
    all_subjects: dict[int, dict[str, dict[str, Any]]],
) -> Path:
    """
    Save structured results to a JSON file in results/<teacher>/<student>_<dataset>.json.

    Returns:
        Path to the saved JSON file.
    """
    import numpy as np

    out_dir = RESULTS_DIR / teacher_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build summary stats
    summary: dict[str, Any] = {
        "teacher": teacher_name,
        "student": student_name,
        "dataset": dataset_name,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "per_subject": {},
        "aggregate": {},
    }

    # Per-subject results
    for subj_id, phases in all_subjects.items():
        summary["per_subject"][str(subj_id)] = {}
        for phase, metrics in phases.items():
            # Convert numpy types to native Python for JSON serialization
            clean_metrics = {}
            for k, v in metrics.items():
                if isinstance(v, np.ndarray):
                    clean_metrics[k] = v.tolist()
                elif isinstance(v, (np.floating, np.integer)):
                    clean_metrics[k] = v.item()
                else:
                    clean_metrics[k] = v
            summary["per_subject"][str(subj_id)][phase] = clean_metrics

    # Aggregate (mean ± std)
    phases_present = set()
    for subj_data in all_subjects.values():
        phases_present.update(subj_data.keys())

    for phase in sorted(phases_present):
        accs = [
            all_subjects[s][phase]["accuracy"]
            for s in all_subjects if phase in all_subjects[s]
        ]
        kappas = [
            all_subjects[s][phase]["kappa"]
            for s in all_subjects if phase in all_subjects[s]
        ]
        summary["aggregate"][phase] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "kappa_mean": float(np.mean(kappas)),
            "kappa_std": float(np.std(kappas)),
            "n_subjects": len(accs),
        }

    # Deltas
    if "A" in phases_present and "B" in phases_present:
        kd_deltas = [
            all_subjects[s]["B"]["accuracy"] - all_subjects[s]["A"]["accuracy"]
            for s in all_subjects if "A" in all_subjects[s] and "B" in all_subjects[s]
        ]
        summary["aggregate"]["kd_delta_mean"] = float(np.mean(kd_deltas))
        summary["aggregate"]["kd_delta_std"] = float(np.std(kd_deltas))

    if "B" in phases_present and "C" in phases_present:
        rl_deltas = [
            all_subjects[s]["C"]["accuracy"] - all_subjects[s]["B"]["accuracy"]
            for s in all_subjects if "B" in all_subjects[s] and "C" in all_subjects[s]
        ]
        summary["aggregate"]["rl_delta_mean"] = float(np.mean(rl_deltas))
        summary["aggregate"]["rl_delta_std"] = float(np.std(rl_deltas))

    # Write
    out_path = out_dir / f"{student_name}_{dataset_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Latency Measurement Utility
# ──────────────────────────────────────────────────────────────────────────────

def measure_inference_latency(
    model,
    sample_input,
    warmup_runs: int = 100,
    timed_runs: int = 1000,
    device: str = "cuda",
) -> float:
    """
    Measure inference latency using CUDA events for accurate GPU timing.

    Args:
        model: PyTorch model in eval mode.
        sample_input: A sample input tensor on the correct device.
        warmup_runs: Number of warmup forward passes.
        timed_runs: Number of timed forward passes.
        device: Device string.

    Returns:
        Average latency in milliseconds per trial.
    """
    import torch

    model.eval()
    sample_input = sample_input.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(sample_input)

    if device == "cuda" and torch.cuda.is_available():
        # CUDA event-based timing (most accurate for GPU)
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        with torch.no_grad():
            for _ in range(timed_runs):
                _ = model(sample_input)
        end_event.record()
        torch.cuda.synchronize()

        total_ms = start_event.elapsed_time(end_event)
    else:
        # CPU timing fallback
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(timed_runs):
                _ = model(sample_input)
        total_ms = (time.perf_counter() - start) * 1000

    return total_ms / timed_runs
