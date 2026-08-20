"""
distill_eegnet.py — Standalone KD+RL benchmark script for EEGNet student.

Runs all three phases sequentially:
  Phase A: Train EEGNet from scratch (standalone baseline)
  Phase B: Knowledge distillation from LaBraM teacher
  Phase C: RL (REINFORCE) fine-tuning of classification head

Uses BCI Competition IV 2a dataset (9 subjects, 4-class motor imagery).
Each phase evaluated on the same held-out test set per subject.

Usage:
    uv run python distill_eegnet.py
"""

import json
import time
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, confusion_matrix
from torch.distributions import Categorical
from torch.utils.data import DataLoader, TensorDataset

from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events
from braindecode.models import EEGNetv4

from logger_config import (
    setup_logger,
    log_experiment_config,
    log_phase_start,
    log_phase_end,
    log_epoch_summary,
    log_model_info,
    log_checkpoint_saved,
    log_latency,
    log_subject_summary,
    log_experiment_summary,
    get_checkpoint_dir,
    get_teacher_checkpoint_dir,
    save_checkpoint_config,
    save_phase_summary,
    save_experiment_summary,
    measure_inference_latency,
)


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

CONFIG = {
    "student_name": "eegnet",
    "teacher_name": "labram",
    "dataset": "BNCI2014_001",
    "dataset_label": "bci_comp_iv_2a",
    "n_classes": 4,
    "subject_ids": list(range(1, 10)),

    # Data
    "sfreq": 250,
    "l_freq": 4.0,
    "h_freq": 38.0,
    "tmin": -0.5,
    "tmax": 4.0,

    # Phase A: Standalone training
    "phase_a": {
        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "epochs": 100,
        "patience": 15,
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR",
        "loss": "CrossEntropyLoss",
    },

    # Phase B: Knowledge Distillation
    "phase_b": {
        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "epochs": 100,
        "patience": 15,
        "temperature": 4.0,
        "alpha": 0.7,           # Weight for KD loss (1-alpha for CE)
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR",
        "loss": "CE + KL_div",
    },

    # Phase C: RL Fine-Tuning (REINFORCE)
    "phase_c": {
        "batch_size": 32,
        "lr": 1e-4,
        "epochs": 30,
        "baseline_momentum": 0.9,  # Exponential moving average baseline
    },

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}


# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading (shared with teacher script)
# ──────────────────────────────────────────────────────────────────────────────

def load_subject_data(subject_id: int, config: dict) -> tuple:
    """Load and preprocess BCI Comp IV 2a data for one subject."""
    mne.set_log_level("WARNING")

    dataset = MOABBDataset(dataset_name=config["dataset"], subject_ids=[subject_id])

    preprocessors = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: data * 1e6, apply_on_array=True),
        Preprocessor("filter", l_freq=config["l_freq"], h_freq=config["h_freq"]),
        Preprocessor("resample", sfreq=config["sfreq"]),
    ]
    preprocess(dataset, preprocessors)

    windows_dataset = create_windows_from_events(
        dataset,
        trial_start_offset_samples=int(config["tmin"] * config["sfreq"]),
        trial_stop_offset_samples=0,
        preload=True,
    )

    splits = windows_dataset.split("session")
    session_keys = list(splits.keys())

    train_key = [k for k in session_keys if "train" in str(k).lower() or k == "0train" or k == "session_T"]
    test_key = [k for k in session_keys if "test" in str(k).lower() or k == "1test" or k == "session_E"]

    if not train_key or not test_key:
        train_key = [session_keys[0]]
        test_key = [session_keys[1]] if len(session_keys) > 1 else [session_keys[0]]

    train_set = splits[train_key[0]]
    test_set = splits[test_key[0]]

    X_train = np.stack([trial[0] for trial in train_set])
    y_train = np.array([trial[1] for trial in train_set])
    X_test = np.stack([trial[0] for trial in test_set])
    y_test = np.array([trial[1] for trial in test_set])

    n_chans = X_train.shape[1]
    n_times = X_train.shape[2]

    return X_train, y_train, X_test, y_test, n_chans, n_times


def make_dataloaders(X_train, y_train, X_test, y_test, batch_size):
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=batch_size, shuffle=False,
    )
    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# Student Model
# ──────────────────────────────────────────────────────────────────────────────

def create_eegnet(n_chans: int, n_times: int, n_classes: int) -> nn.Module:
    """Create an EEGNet model from braindecode."""
    model = EEGNetv4(
        in_chans=n_chans,
        n_classes=n_classes,
        input_window_samples=n_times,
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Teacher Loading (for Phase B & C)
# ──────────────────────────────────────────────────────────────────────────────

def load_teacher_for_subject(subject_id: int, n_chans: int, n_times: int, n_classes: int, config: dict):
    """Load fine-tuned teacher checkpoint for a specific subject."""
    from braindecode.models import Labram

    teacher = Labram.from_pretrained(
        "braindecode/labram-pretrained",
        n_outputs=n_classes,
        n_chans=n_chans,
        n_times=n_times,
    )

    ckpt_dir = get_teacher_checkpoint_dir(config["teacher_name"]) / f"subject_{subject_id:02d}"
    ckpt_path = ckpt_dir / "best_model.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Teacher checkpoint not found at {ckpt_path}. "
            f"Run finetune_labram.py first."
        )

    state_dict = torch.load(ckpt_path, map_location=config["device"], weights_only=True)
    teacher.load_state_dict(state_dict)
    teacher = teacher.to(config["device"])
    teacher.eval()

    # Freeze all teacher parameters
    for param in teacher.parameters():
        param.requires_grad = False

    return teacher


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation (shared across phases)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, data_loader, device):
    """Evaluate model. Returns dict of metrics."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches = 0
    criterion = nn.CrossEntropyLoss()

    for X_batch, y_batch in data_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
        total_loss += loss.item()
        n_batches += 1

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "kappa": float(cohen_kappa_score(all_labels, all_preds)),
        "f1_macro": float(f1_score(all_labels, all_preds, average="macro")),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "val_loss": total_loss / max(n_batches, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Phase A: Standalone Training
# ──────────────────────────────────────────────────────────────────────────────

def run_phase_a(model, train_loader, test_loader, config, logger, subject_id):
    """Train student from scratch with cross-entropy loss."""
    device = config["device"]
    phase_cfg = config["phase_a"]
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=phase_cfg["lr"], weight_decay=phase_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase_cfg["epochs"])
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_metrics = {}
    best_state = None
    best_epoch = 0
    patience_counter = 0

    t0 = log_phase_start(logger, phase="A", subject_id=subject_id)

    for epoch in range(1, phase_cfg["epochs"] + 1):
        # Train
        model.train()
        total_loss, n_batches = 0.0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)
        scheduler.step()

        # Evaluate
        val_metrics = evaluate(model, test_loader, device)

        log_epoch_summary(
            logger, phase="A", subject_id=subject_id, epoch=epoch,
            train_loss=train_loss, val_loss=val_metrics["val_loss"],
            val_accuracy=val_metrics["accuracy"], lr=scheduler.get_last_lr()[0],
        )

        # Early stopping
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= phase_cfg["patience"]:
                logger.info(f"Phase A early stop at epoch {epoch}")
                break

    best_metrics["training_time_s"] = time.time() - t0
    best_metrics["total_epochs"] = epoch
    log_phase_end(logger, phase="A", subject_id=subject_id, metrics=best_metrics, start_time=t0)

    # Save checkpoint
    ckpt_dir = get_checkpoint_dir(config["teacher_name"], config["student_name"], "A", subject_id)
    torch.save(best_state, ckpt_dir / "best_model.pt")
    save_checkpoint_config(
        ckpt_dir, model_name=config["student_name"], phase="A", subject_id=subject_id,
        dataset=config["dataset_label"], hyperparameters=phase_cfg,
        metrics=best_metrics, training_time_s=best_metrics["training_time_s"],
        epoch=epoch, best_epoch=best_epoch,
    )
    log_checkpoint_saved(logger, ckpt_dir / "best_model.pt", phase="A", subject_id=subject_id)

    return best_state, best_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Phase B: Knowledge Distillation
# ──────────────────────────────────────────────────────────────────────────────

def kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """
    Combined KD + CE loss.
      L = alpha * KL(soft_student || soft_teacher) * T^2 + (1-alpha) * CE(student, labels)
    """
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)

    kl = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)
    ce = F.cross_entropy(student_logits, labels)

    return alpha * kl + (1 - alpha) * ce


def run_phase_b(student, teacher, train_loader, test_loader, config, logger, subject_id):
    """Train student with knowledge distillation from teacher."""
    device = config["device"]
    phase_cfg = config["phase_b"]
    student = student.to(device)
    teacher = teacher.to(device)
    teacher.eval()

    optimizer = torch.optim.Adam(
        student.parameters(), lr=phase_cfg["lr"], weight_decay=phase_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase_cfg["epochs"])

    best_val_acc = 0.0
    best_metrics = {}
    best_state = None
    best_epoch = 0
    patience_counter = 0

    t0 = log_phase_start(logger, phase="B", subject_id=subject_id, teacher_name=config["teacher_name"])

    for epoch in range(1, phase_cfg["epochs"] + 1):
        student.train()
        total_loss, n_batches = 0.0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()

            student_logits = student(X_batch)
            with torch.no_grad():
                teacher_logits = teacher(X_batch)

            loss = kd_loss(
                student_logits, teacher_logits, y_batch,
                temperature=phase_cfg["temperature"],
                alpha=phase_cfg["alpha"],
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(n_batches, 1)
        scheduler.step()

        val_metrics = evaluate(student, test_loader, device)

        log_epoch_summary(
            logger, phase="B", subject_id=subject_id, epoch=epoch,
            train_loss=train_loss, val_loss=val_metrics["val_loss"],
            val_accuracy=val_metrics["accuracy"], lr=scheduler.get_last_lr()[0],
            teacher_name=config["teacher_name"],
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= phase_cfg["patience"]:
                logger.info(f"Phase B early stop at epoch {epoch}")
                break

    best_metrics["training_time_s"] = time.time() - t0
    best_metrics["total_epochs"] = epoch
    log_phase_end(logger, phase="B", subject_id=subject_id, metrics=best_metrics,
                  start_time=t0, teacher_name=config["teacher_name"])

    # Save checkpoint
    ckpt_dir = get_checkpoint_dir(config["teacher_name"], config["student_name"], "B", subject_id)
    torch.save(best_state, ckpt_dir / "best_model.pt")
    save_checkpoint_config(
        ckpt_dir, model_name=config["student_name"], phase="B", subject_id=subject_id,
        teacher_name=config["teacher_name"], dataset=config["dataset_label"],
        hyperparameters=phase_cfg, metrics=best_metrics,
        training_time_s=best_metrics["training_time_s"],
        epoch=epoch, best_epoch=best_epoch,
    )
    log_checkpoint_saved(logger, ckpt_dir / "best_model.pt", phase="B", subject_id=subject_id)

    return best_state, best_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Phase C: RL Fine-Tuning (REINFORCE)
# ──────────────────────────────────────────────────────────────────────────────

def run_phase_c(student, teacher, train_loader, test_loader, config, logger, subject_id):
    """
    REINFORCE-based fine-tuning of the student's classification head.

    - Freeze student backbone, only tune head.
    - Action: sampled class prediction.
    - Reward: teacher's softmax confidence on the true label.
    - Loss: -log_prob(action) * (reward - baseline)
    """
    device = config["device"]
    phase_cfg = config["phase_c"]
    student = student.to(device)
    teacher = teacher.to(device)
    teacher.eval()

    # Freeze backbone, unfreeze head
    for param in student.parameters():
        param.requires_grad = False

    # Find and unfreeze the classification head
    # EEGNet's final layer is typically named 'final_layer' or similar
    head_keywords = ["final", "classifier", "head", "fc", "output"]
    unfrozen_count = 0
    for name, param in student.named_parameters():
        if any(kw in name.lower() for kw in head_keywords):
            param.requires_grad = True
            unfrozen_count += 1

    # Fallback: unfreeze last 2 parameter tensors if nothing matched
    if unfrozen_count == 0:
        all_params = list(student.parameters())
        for p in all_params[-2:]:
            p.requires_grad = True

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=phase_cfg["lr"])

    total_params = sum(p.numel() for p in student.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    log_model_info(logger, f"EEGNet (Phase C)", total_params, trainable_count, role="student")

    baseline = 0.0  # Exponential moving average reward baseline

    t0 = log_phase_start(logger, phase="C", subject_id=subject_id, teacher_name=config["teacher_name"])

    for epoch in range(1, phase_cfg["epochs"] + 1):
        student.train()
        total_loss = 0.0
        total_reward = 0.0
        n_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # Student forward pass
            logits = student(X_batch)
            probs = F.softmax(logits, dim=1)
            dist = Categorical(probs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

            # Teacher reward: confidence on the true label
            with torch.no_grad():
                teacher_logits = teacher(X_batch)
                teacher_probs = F.softmax(teacher_logits, dim=1)
                rewards = teacher_probs.gather(1, y_batch.unsqueeze(1)).squeeze(1)

            # REINFORCE with baseline
            advantages = rewards - baseline
            policy_loss = -(log_probs * advantages.detach()).mean()

            optimizer.zero_grad()
            policy_loss.backward()
            optimizer.step()

            # Update baseline (exponential moving average)
            batch_reward = rewards.mean().item()
            baseline = phase_cfg["baseline_momentum"] * baseline + \
                       (1 - phase_cfg["baseline_momentum"]) * batch_reward

            total_loss += policy_loss.item()
            total_reward += batch_reward * len(y_batch)
            n_samples += len(y_batch)

        avg_loss = total_loss / max(n_samples // phase_cfg["batch_size"], 1)
        avg_reward = total_reward / max(n_samples, 1)

        val_metrics = evaluate(student, test_loader, device)

        log_epoch_summary(
            logger, phase="C", subject_id=subject_id, epoch=epoch,
            train_loss=avg_loss, val_accuracy=val_metrics["accuracy"],
            teacher_name=config["teacher_name"],
        )

    # Final evaluation
    final_metrics = evaluate(student, test_loader, device)
    final_metrics["training_time_s"] = time.time() - t0
    final_metrics["total_epochs"] = phase_cfg["epochs"]

    log_phase_end(logger, phase="C", subject_id=subject_id, metrics=final_metrics,
                  start_time=t0, teacher_name=config["teacher_name"])

    # Save checkpoint
    ckpt_dir = get_checkpoint_dir(config["teacher_name"], config["student_name"], "C", subject_id)
    final_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
    torch.save(final_state, ckpt_dir / "best_model.pt")
    save_checkpoint_config(
        ckpt_dir, model_name=config["student_name"], phase="C", subject_id=subject_id,
        teacher_name=config["teacher_name"], dataset=config["dataset_label"],
        hyperparameters=phase_cfg, metrics=final_metrics,
        training_time_s=final_metrics["training_time_s"],
        epoch=phase_cfg["epochs"],
    )
    log_checkpoint_saved(logger, ckpt_dir / "best_model.pt", phase="C", subject_id=subject_id)

    return final_state, final_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(CONFIG["seed"])
    logger = setup_logger("distill_eegnet", teacher_name=CONFIG["teacher_name"],
                          student_name=CONFIG["student_name"])
    log_experiment_config(logger, CONFIG)

    all_subjects: dict[int, dict[str, dict]] = {}
    phase_a_results: dict[int, dict] = {}
    phase_b_results: dict[int, dict] = {}
    phase_c_results: dict[int, dict] = {}

    for subject_id in CONFIG["subject_ids"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Subject {subject_id}/9 — EEGNet Student")
        logger.info(f"{'='*60}")

        # ── Load data ──
        logger.info(f"Loading data for subject {subject_id}...")
        X_train, y_train, X_test, y_test, n_chans, n_times = \
            load_subject_data(subject_id, CONFIG)
        logger.info(f"Data: train={X_train.shape}, test={X_test.shape}")

        train_loader_a, test_loader = make_dataloaders(
            X_train, y_train, X_test, y_test, CONFIG["phase_a"]["batch_size"]
        )
        train_loader_b, _ = make_dataloaders(
            X_train, y_train, X_test, y_test, CONFIG["phase_b"]["batch_size"]
        )
        train_loader_c, _ = make_dataloaders(
            X_train, y_train, X_test, y_test, CONFIG["phase_c"]["batch_size"]
        )

        # ── Phase A: Standalone Training ──
        logger.info("─── Phase A: Standalone Training ───")
        model = create_eegnet(n_chans, n_times, CONFIG["n_classes"])
        total_params = sum(p.numel() for p in model.parameters())
        log_model_info(logger, "EEGNet", total_params, role="student")

        state_a, metrics_a = run_phase_a(
            model, train_loader_a, test_loader, CONFIG, logger, subject_id
        )
        phase_a_results[subject_id] = metrics_a

        # Measure latency (once per subject, same model architecture)
        sample_input = torch.randn(1, n_chans, n_times).to(CONFIG["device"])
        model.load_state_dict(state_a)
        model = model.to(CONFIG["device"])
        latency = measure_inference_latency(model, sample_input, device=CONFIG["device"])
        log_latency(logger, "EEGNet", latency)
        metrics_a["latency_ms"] = latency

        # ── Phase B: Knowledge Distillation ──
        logger.info("─── Phase B: Knowledge Distillation ───")
        teacher = load_teacher_for_subject(subject_id, n_chans, n_times, CONFIG["n_classes"], CONFIG)

        # Fresh student for Phase B (start from scratch, not from Phase A)
        model = create_eegnet(n_chans, n_times, CONFIG["n_classes"])
        state_b, metrics_b = run_phase_b(
            model, teacher, train_loader_b, test_loader, CONFIG, logger, subject_id
        )
        metrics_b["kd_delta"] = metrics_b["accuracy"] - metrics_a["accuracy"]
        phase_b_results[subject_id] = metrics_b

        # ── Phase C: RL Fine-Tuning ──
        logger.info("─── Phase C: RL Fine-Tuning (REINFORCE) ───")

        # Start from Phase B checkpoint
        model = create_eegnet(n_chans, n_times, CONFIG["n_classes"])
        model.load_state_dict(state_b)

        state_c, metrics_c = run_phase_c(
            model, teacher, train_loader_c, test_loader, CONFIG, logger, subject_id
        )
        metrics_c["rl_delta"] = metrics_c["accuracy"] - metrics_b["accuracy"]
        metrics_c["total_delta"] = metrics_c["accuracy"] - metrics_a["accuracy"]
        phase_c_results[subject_id] = metrics_c

        # ── Subject Summary ──
        subject_phases = {
            "A": metrics_a,
            "B": metrics_b,
            "C": metrics_c,
        }
        all_subjects[subject_id] = subject_phases
        log_subject_summary(logger, subject_id, subject_phases, teacher_name=CONFIG["teacher_name"])

    # ── Save Phase Summaries ──
    save_phase_summary(CONFIG["teacher_name"], CONFIG["student_name"], "A",
                       phase_a_results, CONFIG["dataset_label"])
    save_phase_summary(CONFIG["teacher_name"], CONFIG["student_name"], "B",
                       phase_b_results, CONFIG["dataset_label"])
    save_phase_summary(CONFIG["teacher_name"], CONFIG["student_name"], "C",
                       phase_c_results, CONFIG["dataset_label"])

    # ── Save Experiment Summary ──
    all_phases = {"A": phase_a_results, "B": phase_b_results, "C": phase_c_results}
    save_experiment_summary(CONFIG["teacher_name"], CONFIG["student_name"],
                            all_phases, CONFIG["dataset_label"])

    # ── Final Cross-Subject Summary ──
    log_experiment_summary(logger, all_subjects,
                           teacher_name=CONFIG["teacher_name"],
                           student_name=CONFIG["student_name"])

    # Print final results table
    logger.info(f"\n{'='*80}")
    logger.info("FINAL RESULTS TABLE — EEGNet Student (Teacher: LaBraM)")
    logger.info(f"{'='*80}")
    logger.info(f"{'Subject':<10} {'Standalone':>12} {'KD':>12} {'KD+RL':>12} {'KD Δ':>10} {'RL Δ':>10}")
    logger.info(f"{'-'*80}")

    for sid in sorted(all_subjects.keys()):
        a = all_subjects[sid]["A"]["accuracy"]
        b = all_subjects[sid]["B"]["accuracy"]
        c = all_subjects[sid]["C"]["accuracy"]
        kd_d = b - a
        rl_d = c - b
        logger.info(f"S{sid:02d}       {a:>12.4f} {b:>12.4f} {c:>12.4f} {kd_d:>+10.4f} {rl_d:>+10.4f}")

    accs_a = [all_subjects[s]["A"]["accuracy"] for s in all_subjects]
    accs_b = [all_subjects[s]["B"]["accuracy"] for s in all_subjects]
    accs_c = [all_subjects[s]["C"]["accuracy"] for s in all_subjects]
    kd_ds = [all_subjects[s]["B"]["accuracy"] - all_subjects[s]["A"]["accuracy"] for s in all_subjects]
    rl_ds = [all_subjects[s]["C"]["accuracy"] - all_subjects[s]["B"]["accuracy"] for s in all_subjects]

    logger.info(f"{'-'*80}")
    logger.info(
        f"Mean±Std  {np.mean(accs_a):>7.4f}±{np.std(accs_a):.4f}"
        f" {np.mean(accs_b):>7.4f}±{np.std(accs_b):.4f}"
        f" {np.mean(accs_c):>7.4f}±{np.std(accs_c):.4f}"
        f" {np.mean(kd_ds):>+7.4f}±{np.std(kd_ds):.4f}"
        f" {np.mean(rl_ds):>+7.4f}±{np.std(rl_ds):.4f}"
    )


if __name__ == "__main__":
    main()
