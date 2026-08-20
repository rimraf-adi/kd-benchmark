# RL-Guided Knowledge Distillation Benchmark for EEG-BCI

Systematic benchmark of lightweight EEG architectures as knowledge distillation targets from pretrained foundation models, with REINFORCE-based head fine-tuning for edge-deployable motor imagery brain–computer interfaces.

## Research Question

> *Which lightweight EEG architecture is the best **receiver** of RL-guided knowledge distillation — and which pretrained teacher produces the best students?*

## Method

```
Pretrained Teacher (LaBraM / EEGPT / BIOT)
         │
         │  fine-tune head on target dataset
         ▼
   Teacher Checkpoint (frozen)
         │
         ├── Phase A: Train student from scratch (baseline)
         ├── Phase B: Knowledge Distillation (CE + KL divergence)
         └── Phase C: REINFORCE fine-tuning (teacher confidence as reward)
         │
         ▼
   KD Δ = Phase B - Phase A   (distillation gain)
   RL Δ = Phase C - Phase B   (RL fine-tuning gain)
```

## Student Architectures

| Student | Braindecode Class | ~Params | Architecture |
|---|---|---|---|
| EEGNet | `EEGNetv4` | 2.6K | Depthwise-separable conv |
| ShallowConvNet | `ShallowFBCSPNet` | 47K | Spatial-filter (FBCSP) |
| DeepConvNet | `Deep4Net` | 173K | Deep convolutional |
| ATCNet | `ATCNet` | 113K | Attention + temporal conv |

## Pretrained Teachers

| Priority | Teacher | HuggingFace |
|---|---|---|
| P0 | LaBraM | `braindecode/labram-pretrained` |
| P1 | EEGPT | `braindecode/eegpt-pretrained` |
| P2 | BIOT | `braindecode/biot-pretrained-*` |

## Dataset

**BCI Competition IV 2a** (via MOABB) — 9 subjects, 4-class motor imagery, within-session evaluation.

## Project Structure

```
├── finetune_labram.py        # Fine-tune LaBraM teacher, save checkpoints
├── distill_eegnet.py         # Phase A → B → C for EEGNet
├── distill_shallowconv.py    # Phase A → B → C for ShallowConvNet
├── distill_deepconv.py       # Phase A → B → C for DeepConvNet
├── distill_atcnet.py         # Phase A → B → C for ATCNet
├── generate_report.py        # Parse logs/results → markdown report
├── logger_config.py          # Centralized logging + YAML checkpoint configs
├── doc.md                    # Detailed methodology document
│
├── logs/                     # Per-run training logs (.log + .jsonl)
│   ├── finetune_labram/
│   ├── distill_eegnet/
│   └── ...
│
└── results/                  # Checkpoints + YAML configs + summaries
    ├── standalone/           # Phase A results (teacher-independent)
    │   ├── eegnet/subject_01/config.yaml
    │   └── ...
    ├── labram/               # LaBraM teacher results
    │   ├── teacher/subject_01/config.yaml
    │   ├── eegnet/phase_b/subject_01/config.yaml
    │   └── ...
    └── eegpt/                # EEGPT teacher results
        └── ...
```

## Execution

```bash
# Install dependencies
uv sync

# Step 1: Fine-tune teacher
uv run python finetune_labram.py

# Step 2: Run student distillation (sequential, one at a time)
uv run python distill_eegnet.py
uv run python distill_shallowconv.py
uv run python distill_deepconv.py
uv run python distill_atcnet.py

# Step 3: Generate report
uv run python generate_report.py
```

## Metrics

| Metric | Purpose |
|---|---|
| Accuracy (%) | Primary performance |
| Cohen's Kappa | Chance-corrected agreement |
| F1-Score (Macro) | Class-balanced performance |
| KD Δ | Accuracy gain from distillation |
| RL Δ | Accuracy gain from RL fine-tuning |
| Inference Latency (ms) | GPU timing with CUDA events |
| Training Time (s) | Wall-clock per phase |

All metrics reported **per subject** with **mean ± std** across 9 subjects.

## Stack

- **Python 3.13** + **uv** for dependency management
- **PyTorch** (CUDA 12.4) for training
- **Braindecode** for EEG model architectures + pretrained weights
- **MOABB** for standardized dataset loading and evaluation
- **Custom REINFORCE** (~20 lines) for RL fine-tuning

## License

Research use.
