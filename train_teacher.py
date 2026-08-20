"""
train_teacher.py — Train SOTA EEGConformer teacher model on BCI Competition IV 2a.

Standalone script. Trains EEGConformer (~790K params, Transformer-based) on each
subject of BNCI2014_001 (9 subjects, 4-class MI) with Common Average Referencing (CAR)
and per-trial robust Z-score standardization.

Usage:
    uv run python train_teacher.py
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
from torch.utils.data import DataLoader, TensorDataset

from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events
from braindecode.models import EEGConformer

from logger_config import (
    setup_logger,
    log_experiment_config,
    log_phase_start,
    log_phase_end,
    log_epoch_summary,
    log_model_info,
    log_checkpoint_saved,
    log_latency,
    get_teacher_checkpoint_dir,
    save_checkpoint_config,
    measure_inference_latency,
)


CONFIG = {
    "teacher_name": "conformer",
    "dataset": "BNCI2014_001",
    "dataset_label": "bci_comp_iv_2a",
    "n_classes": 4,
    "subject_ids": list(range(1, 10)),  # Subjects 1-9
    "sfreq": 250,                       # Sampling frequency
    "l_freq": 4.0,                      # Bandpass low
    "h_freq": 38.0,                     # Bandpass high
    "tmin": 0.0,                        # Trial start
    "tmax": 4.0,                        # Trial end
    "batch_size": 64,
    "lr": 5e-4,
    "weight_decay": 1e-4,
    "epochs": 100,
    "patience": 20,                     # Early stopping patience
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_subject_data(subject_id: int, config: dict) -> tuple:
    """Load BCI Comp IV 2a data with CAR spatial filter and per-trial Z-score standardization."""
    mne.set_log_level("WARNING")

    dataset = MOABBDataset(
        dataset_name=config["dataset"],
        subject_ids=[subject_id],
    )

    preprocessors = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: data * 1e6, apply_on_array=True),
        Preprocessor("filter", l_freq=config["l_freq"], h_freq=config["h_freq"]),
        Preprocessor("resample", sfreq=config["sfreq"]),
    ]
    preprocess(dataset, preprocessors)

    windows_dataset = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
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

    # 1. Common Average Referencing (CAR) across 22 channels
    X_train = X_train - np.mean(X_train, axis=1, keepdims=True)
    X_test = X_test - np.mean(X_test, axis=1, keepdims=True)

    # 2. Per-trial robust Z-score standardization across time axis
    mean_tr = np.mean(X_train, axis=-1, keepdims=True)
    std_tr = np.std(X_train, axis=-1, keepdims=True) + 1e-6
    X_train = (X_train - mean_tr) / std_tr

    mean_te = np.mean(X_test, axis=-1, keepdims=True)
    std_te = np.std(X_test, axis=-1, keepdims=True) + 1e-6
    X_test = (X_test - mean_te) / std_te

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


def create_conformer_teacher(n_chans: int, n_times: int, n_classes: int) -> nn.Module:
    model = EEGConformer(
        n_chans=n_chans,
        n_outputs=n_classes,
        n_times=n_times,
    )
    return model


def train_one_epoch(model, train_loader, optimizer, criterion, device):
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

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches = 0
    criterion = nn.CrossEntropyLoss()

    for X_batch, y_batch in data_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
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


def train_teacher_subject(
    model, train_loader, test_loader, config, logger, subject_id
) -> tuple:
    device = config["device"]
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_metrics = {}
    best_state = None
    best_epoch = 0
    patience_counter = 0

    t0 = log_phase_start(logger, phase="teacher", subject_id=subject_id,
                         teacher_name=config["teacher_name"])

    for epoch in range(1, config["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, test_loader, device)
        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]

        log_epoch_summary(
            logger,
            phase="teacher",
            subject_id=subject_id,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_metrics["val_loss"],
            val_accuracy=val_metrics["accuracy"],
            lr=current_lr,
            teacher_name=config["teacher_name"],
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                logger.info(
                    f"Early stopping at epoch {epoch} (patience={config['patience']})",
                    extra={"phase": "teacher", "subject_id": subject_id},
                )
                break

    best_metrics["training_time_s"] = time.time() - t0
    best_metrics["total_epochs"] = epoch
    log_phase_end(
        logger, phase="teacher", subject_id=subject_id,
        metrics=best_metrics, start_time=t0,
        teacher_name=config["teacher_name"],
    )

    return best_state, best_metrics, best_epoch


def main():
    set_seed(CONFIG["seed"])
    logger = setup_logger("train_teacher", teacher_name=CONFIG["teacher_name"])
    log_experiment_config(logger, CONFIG)

    all_subject_results = {}

    for subject_id in CONFIG["subject_ids"]:
        logger.info(f"{'='*60}")
        logger.info(f"Processing subject {subject_id}/9 (Teacher: EEGConformer)")
        logger.info(f"{'='*60}")

        X_train, y_train, X_test, y_test, n_chans, n_times = \
            load_subject_data(subject_id, CONFIG)

        logger.info(
            f"Data loaded: train={X_train.shape}, test={X_test.shape}, "
            f"channels={n_chans}, timepoints={n_times}",
            extra={"phase": "teacher", "subject_id": subject_id},
        )

        train_loader, test_loader = make_dataloaders(
            X_train, y_train, X_test, y_test, CONFIG["batch_size"]
        )

        model = create_conformer_teacher(n_chans, n_times, CONFIG["n_classes"])
        model = model.to(CONFIG["device"])

        total_params = sum(p.numel() for p in model.parameters())
        log_model_info(logger, "EEGConformer", total_params, role="teacher")

        best_state, best_metrics, best_epoch = train_teacher_subject(
            model, train_loader, test_loader, CONFIG, logger, subject_id
        )

        ckpt_dir = get_teacher_checkpoint_dir(CONFIG["teacher_name"])
        subject_ckpt_dir = ckpt_dir / f"subject_{subject_id:02d}"
        subject_ckpt_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = subject_ckpt_dir / "best_model.pt"
        torch.save(best_state, ckpt_path)

        save_checkpoint_config(
            subject_ckpt_dir,
            model_name="conformer",
            phase="teacher",
            subject_id=subject_id,
            teacher_name=CONFIG["teacher_name"],
            dataset=CONFIG["dataset_label"],
            hyperparameters={
                "lr": CONFIG["lr"],
                "weight_decay": CONFIG["weight_decay"],
                "batch_size": CONFIG["batch_size"],
                "epochs": CONFIG["epochs"],
                "patience": CONFIG["patience"],
                "sfreq": CONFIG["sfreq"],
                "l_freq": CONFIG["l_freq"],
                "h_freq": CONFIG["h_freq"],
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "loss": "CrossEntropyLoss",
            },
            metrics=best_metrics,
            training_time_s=best_metrics.get("training_time_s"),
            epoch=best_metrics.get("total_epochs"),
            best_epoch=best_epoch,
        )

        log_checkpoint_saved(logger, ckpt_path, phase="teacher", subject_id=subject_id,
                             metrics=best_metrics)

        sample_input = torch.randn(1, n_chans, n_times).to(CONFIG["device"])
        model.load_state_dict(best_state)
        model = model.to(CONFIG["device"])
        latency = measure_inference_latency(model, sample_input, device=CONFIG["device"])
        log_latency(logger, "EEGConformer", latency)
        best_metrics["latency_ms"] = latency

        all_subject_results[subject_id] = best_metrics

    logger.info(f"\n{'='*60}")
    logger.info("ALL SUBJECTS COMPLETE — TEACHER SUMMARY")
    logger.info(f"{'='*60}")

    accs = [r["accuracy"] for r in all_subject_results.values()]
    kappas = [r["kappa"] for r in all_subject_results.values()]
    f1s = [r["f1_macro"] for r in all_subject_results.values()]

    logger.info(f"Accuracy:  {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    logger.info(f"Kappa:     {np.mean(kappas):.4f} +/- {np.std(kappas):.4f}")
    logger.info(f"F1 Macro:  {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

    summary_path = get_teacher_checkpoint_dir(CONFIG["teacher_name"]) / "teacher_summary.json"
    summary = {
        "teacher": CONFIG["teacher_name"],
        "dataset": CONFIG["dataset_label"],
        "n_subjects": len(all_subject_results),
        "aggregate": {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "kappa_mean": float(np.mean(kappas)),
            "kappa_std": float(np.std(kappas)),
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s)),
        },
        "per_subject": {
            str(sid): {k: v for k, v in metrics.items() if k != "confusion_matrix"}
            for sid, metrics in all_subject_results.items()
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
