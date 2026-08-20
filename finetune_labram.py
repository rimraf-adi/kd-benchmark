"""
finetune_labram.py — Fine-tune pretrained LaBraM teacher on BCI Competition IV 2a.

Standalone script. Loads LaBraM from HuggingFace via braindecode, fine-tunes the
classification head on each subject of BNCI2014_001, and saves checkpoints + YAML
configs to results/labram/teacher/.

Usage:
    uv run python finetune_labram.py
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
from braindecode.preprocessing import (
    preprocess,
    Preprocessor,
    create_windows_from_events,
)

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

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

CONFIG = {
    "teacher_name": "labram",
    "dataset": "BNCI2014_001",
    "dataset_label": "bci_comp_iv_2a",
    "n_classes": 4,
    "subject_ids": list(range(1, 10)),  # Subjects 1-9
    "sfreq": 250,                       # Sampling frequency
    "l_freq": 4.0,                      # Bandpass low
    "h_freq": 38.0,                     # Bandpass high
    "tmin": -0.5,                       # Trial start (s relative to cue)
    "tmax": 4.0,                        # Trial end (s relative to cue)
    "batch_size": 64,
    "lr": 1e-4,                         # Low LR for fine-tuning pretrained model
    "weight_decay": 1e-4,
    "epochs": 50,
    "patience": 10,                     # Early stopping patience
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}


# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_subject_data(subject_id: int, config: dict) -> tuple:
    """
    Load and preprocess BCI Competition IV 2a data for a single subject.

    Returns:
        (X_train, y_train, X_test, y_test, n_chans, n_times, chs_info)
        X shape: (n_trials, n_chans, n_times)
    """
    mne.set_log_level("WARNING")

    # Load dataset
    dataset = MOABBDataset(
        dataset_name=config["dataset"],
        subject_ids=[subject_id],
    )

    # Preprocessing
    preprocessors = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: data * 1e6, apply_on_array=True),  # V -> µV
        Preprocessor("filter", l_freq=config["l_freq"], h_freq=config["h_freq"]),
        Preprocessor("resample", sfreq=config["sfreq"]),
    ]
    preprocess(dataset, preprocessors)

    # Create windows from events
    windows_dataset = create_windows_from_events(
        dataset,
        trial_start_offset_samples=int(config["tmin"] * config["sfreq"]),
        trial_stop_offset_samples=0,
        preload=True,
    )

    # Split by session: session "0train" -> train, session "1test" -> test
    splits = windows_dataset.split("session")
    session_keys = list(splits.keys())

    # Identify train/test sessions
    train_key = [k for k in session_keys if "train" in str(k).lower() or k == "0train" or k == "session_T"]
    test_key = [k for k in session_keys if "test" in str(k).lower() or k == "1test" or k == "session_E"]

    if not train_key or not test_key:
        # Fallback: first session = train, second = test
        train_key = [session_keys[0]]
        test_key = [session_keys[1]] if len(session_keys) > 1 else [session_keys[0]]

    train_set = splits[train_key[0]]
    test_set = splits[test_key[0]]

    # Extract numpy arrays
    X_train = np.stack([trial[0] for trial in train_set])
    y_train = np.array([trial[1] for trial in train_set])
    X_test = np.stack([trial[0] for trial in test_set])
    y_test = np.array([trial[1] for trial in test_set])

    n_chans = X_train.shape[1]
    n_times = X_train.shape[2]

    # Channel info for pretrained models
    chs_info = train_set.datasets[0].raw.info["chs"] if hasattr(train_set.datasets[0], "raw") else None

    return X_train, y_train, X_test, y_test, n_chans, n_times, chs_info


def make_dataloaders(X_train, y_train, X_test, y_test, batch_size, device):
    """Convert numpy arrays to PyTorch DataLoaders."""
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
# Model Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_labram_teacher(n_chans: int, n_times: int, n_classes: int, chs_info=None):
    """
    Load pretrained LaBraM model and configure for fine-tuning.

    Freezes the backbone (encoder) and only allows gradients on the classification head.
    """
    from braindecode.models import Labram

    model = Labram.from_pretrained(
        "braindecode/labram-pretrained",
        n_outputs=n_classes,
        n_chans=n_chans,
        n_times=n_times,
    )

    # Freeze all backbone parameters
    for name, param in model.named_parameters():
        param.requires_grad = False

    # Unfreeze the classification head
    # LaBraM typically has a 'head' or 'classifier' layer
    head_keywords = ["head", "classifier", "fc", "final", "output"]
    for name, param in model.named_parameters():
        if any(kw in name.lower() for kw in head_keywords):
            param.requires_grad = True

    # If no head params were unfrozen, unfreeze last layer
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        # Fallback: unfreeze the last module's parameters
        params = list(model.parameters())
        for p in params[-2:]:  # last weight + bias
            p.requires_grad = True

    return model


# ──────────────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch. Returns average training loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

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
    """Evaluate model. Returns dict of metrics."""
    model.eval()
    all_preds = []
    all_labels = []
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


def train_teacher(
    model, train_loader, test_loader, config, logger, subject_id
) -> tuple[nn.Module, dict]:
    """
    Full training loop for teacher fine-tuning with early stopping.

    Returns:
        (best_model_state_dict, best_metrics)
    """
    device = config["device"]
    model = model.to(device)

    # Only optimize unfrozen parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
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

        # Early stopping check
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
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


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(CONFIG["seed"])
    logger = setup_logger("finetune_labram", teacher_name="labram")
    log_experiment_config(logger, CONFIG)

    all_subject_results = {}

    for subject_id in CONFIG["subject_ids"]:
        logger.info(f"{'='*60}")
        logger.info(f"Processing subject {subject_id}/9")
        logger.info(f"{'='*60}")

        # Load data
        logger.info(f"Loading data for subject {subject_id}...")
        X_train, y_train, X_test, y_test, n_chans, n_times, chs_info = \
            load_subject_data(subject_id, CONFIG)

        logger.info(
            f"Data loaded: train={X_train.shape}, test={X_test.shape}, "
            f"channels={n_chans}, timepoints={n_times}",
            extra={"phase": "teacher", "subject_id": subject_id},
        )

        # Create data loaders
        train_loader, test_loader = make_dataloaders(
            X_train, y_train, X_test, y_test, CONFIG["batch_size"], CONFIG["device"]
        )

        # Load model
        logger.info("Loading pretrained LaBraM from HuggingFace...")
        model = load_labram_teacher(n_chans, n_times, CONFIG["n_classes"], chs_info)
        model = model.to(CONFIG["device"])

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log_model_info(logger, "LaBraM", total_params, trainable_params, role="teacher")

        # Train
        best_state, best_metrics, best_epoch = train_teacher(
            model, train_loader, test_loader, CONFIG, logger, subject_id
        )

        # Save checkpoint + config
        ckpt_dir = get_teacher_checkpoint_dir(CONFIG["teacher_name"])
        subject_ckpt_dir = ckpt_dir / f"subject_{subject_id:02d}"
        subject_ckpt_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = subject_ckpt_dir / "best_model.pt"
        torch.save(best_state, ckpt_path)

        save_checkpoint_config(
            subject_ckpt_dir,
            model_name="labram",
            phase="teacher",
            subject_id=subject_id,
            teacher_name="labram",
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

        # Measure latency
        sample_input = torch.randn(1, n_chans, n_times).to(CONFIG["device"])
        model.load_state_dict(best_state)
        model = model.to(CONFIG["device"])
        latency = measure_inference_latency(model, sample_input, device=CONFIG["device"])
        log_latency(logger, "LaBraM", latency)
        best_metrics["latency_ms"] = latency

        all_subject_results[subject_id] = best_metrics

    # Final summary
    logger.info(f"\n{'='*60}")
    logger.info("ALL SUBJECTS COMPLETE — TEACHER FINE-TUNING SUMMARY")
    logger.info(f"{'='*60}")

    accs = [r["accuracy"] for r in all_subject_results.values()]
    kappas = [r["kappa"] for r in all_subject_results.values()]
    f1s = [r["f1_macro"] for r in all_subject_results.values()]

    logger.info(f"Accuracy:  {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    logger.info(f"Kappa:     {np.mean(kappas):.4f} ± {np.std(kappas):.4f}")
    logger.info(f"F1 Macro:  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    for sid, r in sorted(all_subject_results.items()):
        logger.info(
            f"  Subject {sid:02d}: acc={r['accuracy']:.4f} │ κ={r['kappa']:.4f} │ "
            f"f1={r['f1_macro']:.4f} │ time={r.get('training_time_s', 0):.1f}s"
        )

    # Save overall summary JSON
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
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
