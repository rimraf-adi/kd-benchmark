"""
Centralized logging and experiment management for the EEG-BCI KD benchmark.

Directory Structure:
    logs/
    ├── finetune_labram/
    │   └── 20260820_183000.jsonl          # structured JSON lines
    │   └── 20260820_183000.log            # human-readable log
    ├── distill_eegnet/
    │   └── 20260820_184000_labram.jsonl
    │   └── 20260820_184000_labram.log
    ...

    results/
    ├── labram/                            # teacher name
    │   ├── teacher/                       # teacher fine-tune checkpoint
    │   │   ├── checkpoint.pt
    │   │   └── config.yaml
    │   ├── eegnet/                        # student name
    │   │   ├── phase_a/
    │   │   │   ├── subject_01/
    │   │   │   │   ├── best_model.pt
    │   │   │   │   └── config.yaml        # full training config + metrics
    │   │   │   ├── subject_02/
    │   │   │   │   ├── best_model.pt
    │   │   │   │   └── config.yaml
    │   │   │   ...
    │   │   │   └── phase_summary.yaml     # aggregated per-phase results
    │   │   ├── phase_b/
    │   │   │   └── ...
    │   │   ├── phase_c/
    │   │   │   └── ...
    │   │   └── experiment_summary.yaml    # full student summary across phases
    │   ├── shallowconv/
    │   │   └── ...
    │   ...
    ├── eegpt/
    │   └── ...
    └── standalone/                        # Phase A (teacher-independent)
        ├── eegnet/
        │   ├── subject_01/
        │   │   ├── best_model.pt
        │   │   └── config.yaml
        │   ...
        │   └── phase_summary.yaml
        ...

Usage:
    from logger_config import (
        setup_logger, get_checkpoint_dir, save_checkpoint_config,
        load_checkpoint_config, save_phase_summary, save_experiment_summary,
        log_phase_start, log_phase_end, log_metric, log_epoch_summary,
        log_model_info, log_latency, log_checkpoint_saved,
        log_subject_summary, log_experiment_summary,
        measure_inference_latency,
    )

    logger = setup_logger("distill_eegnet", teacher_name="labram", student_name="eegnet")
    t0 = log_phase_start(logger, phase="A", subject_id=1)
    # ... training loop with log_epoch_summary() per epoch ...
    log_phase_end(logger, phase="A", subject_id=1, metrics={...}, start_time=t0)
"""

import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Root Directories
# ──────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent
LOG_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"


# ──────────────────────────────────────────────────────────────────────────────
# Directory Helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_checkpoint_dir(
    teacher_name: str,
    student_name: str,
    phase: str,
    subject_id: int,
) -> Path:
    """
    Get the checkpoint directory for a specific (teacher, student, phase, subject).

    Phase A is teacher-independent and stored under results/standalone/.
    Phases B and C are stored under results/<teacher>/<student>/phase_<x>/subject_<xx>/.

    Returns:
        Path to the checkpoint directory (created if it doesn't exist).
    """
    if phase == "A":
        # Phase A is standalone — no teacher dependency
        ckpt_dir = RESULTS_DIR / "standalone" / student_name / f"subject_{subject_id:02d}"
    else:
        ckpt_dir = (
            RESULTS_DIR / teacher_name / student_name
            / f"phase_{phase.lower()}" / f"subject_{subject_id:02d}"
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


def get_teacher_checkpoint_dir(teacher_name: str) -> Path:
    """Get the directory for teacher fine-tuned checkpoint."""
    ckpt_dir = RESULTS_DIR / teacher_name / "teacher"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


# ──────────────────────────────────────────────────────────────────────────────
# YAML Config for Checkpoints
# ──────────────────────────────────────────────────────────────────────────────

def _get_hardware_info() -> dict[str, str]:
    """Collect hardware info for reproducibility."""
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda or "N/A"
            info["gpu"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
            info["gpu_memory_gb"] = f"{total_bytes / 1e9:.1f}"
    except Exception:
        pass
    return info


def save_checkpoint_config(
    checkpoint_dir: Path,
    *,
    model_name: str,
    phase: str,
    subject_id: int,
    teacher_name: str = "",
    dataset: str = "",
    hyperparameters: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    training_time_s: float | None = None,
    epoch: int | None = None,
    best_epoch: int | None = None,
    checkpoint_file: str = "best_model.pt",
    extra: dict[str, Any] | None = None,
) -> Path:
    """
    Save a YAML config file alongside a model checkpoint.

    Args:
        checkpoint_dir: Directory where the checkpoint lives.
        model_name: Architecture name (e.g., "eegnet").
        phase: Phase identifier ("A", "B", "C", or "teacher").
        subject_id: Subject number (0 for teacher fine-tuning).
        teacher_name: Teacher model name.
        dataset: Dataset name.
        hyperparameters: Training hyperparameters dict.
        metrics: Final evaluation metrics dict.
        training_time_s: Total training wall-clock time.
        epoch: Total epochs trained.
        best_epoch: Epoch of the best checkpoint.
        checkpoint_file: Filename of the saved checkpoint.
        extra: Any additional metadata.

    Returns:
        Path to the saved config.yaml file.
    """
    phase_names = {
        "A": "standalone_training",
        "B": "knowledge_distillation",
        "C": "kd_rl_finetuning",
        "teacher": "teacher_finetuning",
    }

    config: dict[str, Any] = {
        "experiment": {
            "phase": phase,
            "phase_name": phase_names.get(phase, phase),
            "model": model_name,
            "subject_id": subject_id,
            "dataset": dataset,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        },
        "checkpoint": {
            "file": checkpoint_file,
            "directory": str(checkpoint_dir),
        },
        "hardware": _get_hardware_info(),
    }

    if teacher_name:
        config["experiment"]["teacher"] = teacher_name

    if hyperparameters:
        config["hyperparameters"] = hyperparameters

    if metrics:
        # Convert numpy types to native Python
        clean_metrics = _clean_for_yaml(metrics)
        config["metrics"] = clean_metrics

    if training_time_s is not None:
        config["training"] = {
            "total_time_seconds": round(training_time_s, 2),
            "total_time_human": _format_duration(training_time_s),
        }
        if epoch is not None:
            config["training"]["total_epochs"] = epoch
        if best_epoch is not None:
            config["training"]["best_epoch"] = best_epoch

    if extra:
        config["extra"] = extra

    config_path = checkpoint_dir / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    return config_path


def load_checkpoint_config(checkpoint_dir: Path) -> dict[str, Any]:
    """Load a checkpoint config.yaml file."""
    config_path = checkpoint_dir / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_phase_summary(
    teacher_name: str,
    student_name: str,
    phase: str,
    subject_results: dict[int, dict[str, Any]],
    dataset: str = "",
) -> Path:
    """
    Save an aggregated phase summary YAML across all subjects.

    Args:
        subject_results: {subject_id: {metric_name: value}}

    Returns:
        Path to the saved phase_summary.yaml.
    """
    import numpy as np

    if phase == "A":
        summary_dir = RESULTS_DIR / "standalone" / student_name
    else:
        summary_dir = RESULTS_DIR / teacher_name / student_name / f"phase_{phase.lower()}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Compute aggregates
    accs = [m["accuracy"] for m in subject_results.values() if "accuracy" in m]
    kappas = [m["kappa"] for m in subject_results.values() if "kappa" in m]
    f1s = [m["f1_macro"] for m in subject_results.values() if "f1_macro" in m]
    times = [m["training_time_s"] for m in subject_results.values() if "training_time_s" in m]

    summary: dict[str, Any] = {
        "phase": phase,
        "phase_name": {"A": "standalone_training", "B": "knowledge_distillation",
                       "C": "kd_rl_finetuning"}.get(phase, phase),
        "student": student_name,
        "dataset": dataset,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "n_subjects": len(subject_results),
        "aggregate": {
            "accuracy": {"mean": float(np.mean(accs)), "std": float(np.std(accs))},
            "kappa": {"mean": float(np.mean(kappas)), "std": float(np.std(kappas))},
        },
        "per_subject": {
            f"subject_{sid:02d}": _clean_for_yaml(metrics)
            for sid, metrics in sorted(subject_results.items())
        },
    }

    if teacher_name and phase != "A":
        summary["teacher"] = teacher_name
    if f1s:
        summary["aggregate"]["f1_macro"] = {"mean": float(np.mean(f1s)), "std": float(np.std(f1s))}
    if times:
        summary["aggregate"]["training_time_s"] = {
            "mean": float(np.mean(times)),
            "total": float(np.sum(times)),
            "total_human": _format_duration(float(np.sum(times))),
        }

    out_path = summary_dir / "phase_summary.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(summary, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    return out_path


def save_experiment_summary(
    teacher_name: str,
    student_name: str,
    all_phases: dict[str, dict[int, dict[str, Any]]],
    dataset: str = "",
) -> Path:
    """
    Save the full experiment summary YAML across all phases and subjects.

    Args:
        all_phases: {"A": {subj_id: {metrics}}, "B": {...}, "C": {...}}

    Returns:
        Path to the saved experiment_summary.yaml.
    """
    import numpy as np

    summary_dir = RESULTS_DIR / teacher_name / student_name
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "experiment": {
            "teacher": teacher_name,
            "student": student_name,
            "dataset": dataset,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        },
        "phases": {},
        "deltas": {},
    }

    for phase in sorted(all_phases.keys()):
        subj_data = all_phases[phase]
        accs = [m["accuracy"] for m in subj_data.values() if "accuracy" in m]
        kappas = [m["kappa"] for m in subj_data.values() if "kappa" in m]
        summary["phases"][f"phase_{phase}"] = {
            "accuracy": {"mean": float(np.mean(accs)), "std": float(np.std(accs))},
            "kappa": {"mean": float(np.mean(kappas)), "std": float(np.std(kappas))},
            "n_subjects": len(subj_data),
        }

    # Compute deltas
    if "A" in all_phases and "B" in all_phases:
        common = set(all_phases["A"].keys()) & set(all_phases["B"].keys())
        kd_deltas = [
            all_phases["B"][s]["accuracy"] - all_phases["A"][s]["accuracy"]
            for s in common
        ]
        if kd_deltas:
            summary["deltas"]["kd_delta"] = {
                "accuracy": {"mean": float(np.mean(kd_deltas)), "std": float(np.std(kd_deltas))},
                "description": "KD Acc - Standalone Acc",
            }

    if "B" in all_phases and "C" in all_phases:
        common = set(all_phases["B"].keys()) & set(all_phases["C"].keys())
        rl_deltas = [
            all_phases["C"][s]["accuracy"] - all_phases["B"][s]["accuracy"]
            for s in common
        ]
        if rl_deltas:
            summary["deltas"]["rl_delta"] = {
                "accuracy": {"mean": float(np.mean(rl_deltas)), "std": float(np.std(rl_deltas))},
                "description": "KD+RL Acc - KD Acc",
            }

    out_path = summary_dir / "experiment_summary.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(summary, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# JSON Formatter (for .jsonl log files)
# ──────────────────────────────────────────────────────────────────────────────

class JSONFormatter(logging.Formatter):
    """Formats log records as JSON lines for structured, machine-readable logs."""

    EXTRA_FIELDS = (
        "experiment", "teacher", "student", "phase", "subject_id",
        "epoch", "metric_name", "metric_value", "dataset",
        "event_type", "duration_s", "config", "metrics",
        "confusion_matrix", "params_count", "latency_ms",
        "training_time_s", "trainable_params", "frozen_params",
        "lr", "train_loss", "val_loss", "val_accuracy",
    )

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        for key in self.EXTRA_FIELDS:
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


# ──────────────────────────────────────────────────────────────────────────────
# Console Formatter (colored, human-readable)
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

    ICONS = {
        "phase_start":      "[START]",
        "phase_end":        "[DONE]",
        "metric":           "[METRIC]",
        "config":           "[CONFIG]",
        "checkpoint_saved": "[SAVE]",
        "error":            "[ERROR]",
        "summary":          "[SUMMARY]",
        "model_info":       "[MODEL]",
        "latency":          "[LATENCY]",
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        reset = self.RESET

        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")

        event_type = getattr(record, "event_type", None)
        icon = self.ICONS.get(event_type, "")
        icon_str = f"{icon} " if icon else ""

        # Context tags
        phase = getattr(record, "phase", None)
        subject_id = getattr(record, "subject_id", None)
        context_parts = []
        if phase:
            context_parts.append(f"Phase {phase}")
        if subject_id is not None:
            context_parts.append(f"S{subject_id:02d}")
        context = f" [{'/'.join(context_parts)}]" if context_parts else ""

        # Metric inline
        metric_name = getattr(record, "metric_name", None)
        metric_value = getattr(record, "metric_value", None)
        if metric_name and metric_value is not None:
            if isinstance(metric_value, float):
                metric_str = f" | {metric_name}={metric_value:.4f}"
            else:
                metric_str = f" | {metric_name}={metric_value}"
        else:
            metric_str = ""

        # Epoch tag
        epoch = getattr(record, "epoch", None)
        epoch_str = f" [epoch {epoch}]" if epoch is not None else ""

        msg = record.getMessage()

        return (
            f"{self.DIM}{ts}{reset} "
            f"{color}{record.levelname:<8}{reset} "
            f"{icon_str}"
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
    Set up a logger with console + JSON file + human-readable file handlers.

    Creates log files under:
        logs/<experiment_name>/<timestamp>[_<teacher>][_<student>].{jsonl,log}

    Args:
        experiment_name: Script/experiment name (e.g., "distill_eegnet", "finetune_labram").
        teacher_name: Teacher model name (e.g., "labram").
        student_name: Student model name (e.g., "eegnet").
        log_level: Minimum level for file logging.
        console_level: Minimum level for console output.

    Returns:
        Configured logger instance.
    """
    # Unique logger name
    logger_name = f"kd.{experiment_name}"
    if teacher_name:
        logger_name += f".{teacher_name}"
    if student_name:
        logger_name += f".{student_name}"

    logger = logging.getLogger(logger_name)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    # Run timestamp
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Log subdirectory
    log_subdir = LOG_DIR / experiment_name
    log_subdir.mkdir(parents=True, exist_ok=True)

    # Filename stem
    stem = run_ts
    if teacher_name:
        stem += f"_{teacher_name}"
    if student_name:
        stem += f"_{student_name}"

    # ── JSON lines handler (.jsonl) ──
    json_handler = logging.FileHandler(log_subdir / f"{stem}.jsonl", encoding="utf-8")
    json_handler.setLevel(log_level)
    json_handler.setFormatter(JSONFormatter())
    logger.addHandler(json_handler)

    # ── Human-readable handler (.log) ──
    readable_handler = logging.FileHandler(log_subdir / f"{stem}.log", encoding="utf-8")
    readable_handler.setLevel(log_level)
    readable_handler.setFormatter(logging.Formatter(
        "%(asctime)s │ %(levelname)-8s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(readable_handler)

    # ── Console handler (colored) ──
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(ConsoleFormatter())
    logger.addHandler(console_handler)

    # ── Initial entry ──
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
        f"Experiment config:\n{yaml.dump(config, default_flow_style=False, sort_keys=False)}",
        extra={"event_type": "config", "config": config},
    )


def log_phase_start(
    logger: logging.Logger,
    phase: str,
    subject_id: int,
    teacher_name: str = "",
    extra_info: dict[str, Any] | None = None,
) -> float:
    """
    Log start of a training phase. Returns start timestamp for duration tracking.

    Returns:
        Start time (pass to log_phase_end).
    """
    phase_names = {
        "A": "Standalone Training",
        "B": "Knowledge Distillation",
        "C": "KD + RL Fine-Tuning",
        "teacher": "Teacher Fine-Tuning",
    }
    phase_label = phase_names.get(phase, phase)

    msg = f"Starting {phase_label}"
    if teacher_name and phase in ("B", "C", "teacher"):
        msg += f" (teacher: {teacher_name})"

    extras: dict[str, Any] = {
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
    """Log end of a training phase with collected metrics."""
    phase_names = {
        "A": "Standalone Training",
        "B": "Knowledge Distillation",
        "C": "KD + RL Fine-Tuning",
        "teacher": "Teacher Fine-Tuning",
    }
    phase_label = phase_names.get(phase, phase)

    duration = time.time() - start_time if start_time else None

    summary_parts = []
    for key in ("accuracy", "kappa", "f1_macro"):
        if key in metrics:
            summary_parts.append(f"{key}={metrics[key]:.4f}")
    if duration:
        summary_parts.append(f"time={_format_duration(duration)}")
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
    """Log a single metric value (e.g., per-epoch loss)."""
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

    logger.debug(f"{metric_name}", extra=extras)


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
    """Log a summary line for one training epoch."""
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
        "train_loss": train_loss,
    }
    if val_loss is not None:
        extras["val_loss"] = val_loss
    if val_accuracy is not None:
        extras["val_accuracy"] = val_accuracy
    if lr is not None:
        extras["lr"] = lr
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
    extras: dict[str, Any] = {
        "event_type": "model_info",
        "params_count": params_count,
    }

    parts = [f"total_params={params_count:,}"]
    if trainable_params is not None:
        frozen = params_count - trainable_params
        parts.append(f"trainable={trainable_params:,}")
        parts.append(f"frozen={frozen:,}")
        extras["trainable_params"] = trainable_params
        extras["frozen_params"] = frozen

    logger.info(
        f"{role.capitalize()} model: {model_name} │ {' │ '.join(parts)}",
        extra=extras,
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
        f"Inference latency: {model_name} │ {latency_ms:.3f} ms/trial "
        f"│ ({warmup_runs} warmup, {timed_runs} timed)",
        extra={
            "event_type": "latency",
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
        phase_results: {"A": {"accuracy": ..., "kappa": ..., ...}, "B": {...}, ...}
    """
    lines = [f"Subject {subject_id:02d} summary:"]
    for phase, metrics in sorted(phase_results.items()):
        acc = metrics.get("accuracy", 0)
        kappa = metrics.get("kappa", 0)
        f1 = metrics.get("f1_macro", 0)
        t = metrics.get("training_time_s", 0)
        lines.append(
            f"  Phase {phase}: acc={acc:.4f} │ κ={kappa:.4f} │ f1={f1:.4f} │ time={_format_duration(t)}"
        )

    if "A" in phase_results and "B" in phase_results:
        kd_delta = phase_results["B"]["accuracy"] - phase_results["A"]["accuracy"]
        lines.append(f"  KD Δ = {kd_delta:+.4f}")
    if "B" in phase_results and "C" in phase_results:
        rl_delta = phase_results["C"]["accuracy"] - phase_results["B"]["accuracy"]
        lines.append(f"  RL Δ = {rl_delta:+.4f}")

    logger.info(
        "\n".join(lines),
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

    phases_present: set[str] = set()
    for subj_data in all_subjects.values():
        phases_present.update(subj_data.keys())

    sep = "=" * 60
    lines = [sep, f"EXPERIMENT SUMMARY: {student_name} (teacher: {teacher_name})", sep]

    for phase in sorted(phases_present):
        accs = [all_subjects[s][phase]["accuracy"]
                for s in all_subjects if phase in all_subjects[s]]
        kappas = [all_subjects[s][phase]["kappa"]
                  for s in all_subjects if phase in all_subjects[s]]
        f1s = [all_subjects[s][phase].get("f1_macro", 0)
               for s in all_subjects if phase in all_subjects[s]]

        lines.append(
            f"  Phase {phase}: "
            f"acc={np.mean(accs):.4f}±{np.std(accs):.4f} │ "
            f"κ={np.mean(kappas):.4f}±{np.std(kappas):.4f} │ "
            f"f1={np.mean(f1s):.4f}±{np.std(f1s):.4f}"
        )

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

    lines.append(sep)

    logger.info(
        "\n".join(lines),
        extra={
            "event_type": "summary",
            "teacher": teacher_name,
            "student": student_name,
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Inference Latency Measurement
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

    Returns:
        Average latency in milliseconds per trial.
    """
    import torch

    model.eval()
    sample_input = sample_input.to(device)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(sample_input)

    if device == "cuda" and torch.cuda.is_available():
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
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(timed_runs):
                _ = model(sample_input)
        total_ms = (time.perf_counter() - start) * 1000

    return total_ms / timed_runs


# ──────────────────────────────────────────────────────────────────────────────
# Internal Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _clean_for_yaml(data: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy types to native Python types for YAML serialization."""
    clean: dict[str, Any] = {}
    for k, v in data.items():
        try:
            import numpy as np
            if isinstance(v, np.ndarray):
                clean[k] = v.tolist()
            elif isinstance(v, (np.floating, np.integer)):
                clean[k] = v.item()
            elif isinstance(v, dict):
                clean[k] = _clean_for_yaml(v)
            else:
                clean[k] = v
        except ImportError:
            clean[k] = v
    return clean


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:.0f}s"
    else:
        h, remainder = divmod(seconds, 3600)
        m, s = divmod(remainder, 60)
        return f"{int(h)}h {int(m)}m {s:.0f}s"
