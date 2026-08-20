# RL-Guided Knowledge Distillation for Edge-Deployable EEG-BCI Decoders

> A systematic benchmark of lightweight EEG architectures as knowledge distillation targets, with reinforcement learning–based head fine-tuning for edge-deployable motor imagery brain–computer interfaces.

---

## 1. Research Motivation

Deploying deep learning–based EEG decoders on resource-constrained edge devices (wearable BCIs, embedded systems) requires models that are simultaneously accurate and lightweight. Two established compression paradigms exist — **knowledge distillation (KD)** and **model architecture search** — but neither has been systematically studied in the EEG domain under a unified framework that also incorporates **reinforcement learning (RL)** for post-distillation fine-tuning.

This project addresses that gap.

---

## 2. Contributions

### Contribution 1 — Benchmark

Pretrain multiple student architectures on EEG motor imagery tasks and compare them as distillation targets:

- Which architecture absorbs teacher knowledge best?
- Which achieves the best accuracy–latency tradeoff on edge hardware?

### Contribution 2 — Method (RL-KD Pipeline)

Take the best-performing student from the benchmark and apply an RL-guided head fine-tuning stage on top of standard KD:

- Demonstrate that the RL stage adds measurable value over KD alone.
- Use teacher confidence as the RL reward signal.

---

## 3. Literature & Gap Analysis

### Architecture Benchmarking for EEG — Saturated

A December 2025 [Frontiers study](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12745444/) conducted a real-world evaluation of deep learning decoders for MI EEG-BCIs, comparing 10+ architectures (EEGNet, ShallowConvNet, DeepConvNet, EEGTCNet, ATCNet, transformers). Key finding: compact spectro-temporal CNNs with lightweight temporal context outperformed deeper attention/transformer architectures under short time windows. Top performers were FBLight ConvNet (71.7%) and EEG-TCNet (70.0%). ([ResearchGate](https://www.researchgate.net/publication/398728173_Real-world_evaluation_of_deep_learning_decoders_for_motor_imagery_EEG-based_BCIs))

**Implication**: Standalone architecture comparison is well-covered. Do not position the contribution here.

### KD from EEG Foundation Models — Recently Addressed

[DLink (April 2026)](https://arxiv.org/html/2604.15016v1) proposes distilling layer-wise and dominant knowledge from EEG foundation models (LaBraM, EEG-DINO) into small students, achieving competitive performance at minimal compute. Close to our setup — but **uses a single student** and **no RL**.

### RL + KD Architecture Search — Done Outside EEG

A [ScienceDirect 2025 paper](https://www.sciencedirect.com/science/article/pii/S0950705125012511) uses RL for neural architecture search and hyperparameter optimization to find the best KD student — but for image classification, not EEG.

### The Surviving Gap

| Prior Work | Multi-Architecture Benchmark | KD from Foundation Model | RL Fine-Tuning | Edge Latency |
|---|:---:|:---:|:---:|:---:|
| DLink (2026) | ✗ | ✓ | ✗ | ✗ |
| Sedi Nzakuna (2025) | ✓ | ✗ | ✗ | ✓ |
| KDRL (2025) | ✗ | ✗ | ✓ | ✗ |
| **This Work** | **✓** | **✓** | **✓** | **✓** |

**Unique claim**: *"We are the first to systematically benchmark multiple lightweight EEG architectures as KD student targets, evaluated under RL-guided head fine-tuning using teacher confidence as reward — with edge latency reported per architecture."*

---

## 4. Research Questions

Instead of asking the already-answered *"Which architecture performs best standalone?"*, this work frames the novel question:

1. **Which EEG architecture is the best *receiver* of RL-KD?** — i.e., which gains the most from the RL stage over KD-only?
2. **Which architecture achieves the best accuracy–latency tradeoff *after* distillation?**

The key differentiating metric is the **RL delta** (Δ accuracy: KD+RL minus KD-only), which gives the benchmark table an original research question rather than being a redundant comparison.

---

## 5. Teacher Models (Pretrained)

All teachers are **pretrained foundation models** loaded from HuggingFace via braindecode — no teacher training from scratch. Each teacher's classification head is fine-tuned on the target dataset to produce soft labels for distillation.

| Priority | Teacher | HuggingFace ID | Pretrained On | Load Method |
|---|---|---|---|---|
| 🥇 **P0** | **LaBraM** | `braindecode/labram-pretrained` | ~2,500 hrs EEG from ~20 datasets (incl. TUH) | `Labram.from_pretrained(...)` |
| 🥈 **P1** | **EEGPT** | `braindecode/eegpt-pretrained` | Large mixed multi-task EEG corpus | `EEGPT.from_pretrained(...)` |
| 🥉 **P2** | **BIOT** | `braindecode/biot-pretrained-*` | Multiple EEG corpora | `BIOT.from_pretrained(...)` |

### Execution Order

- **LaBraM first** — most established, largest pretraining corpus, start here.
- **EEGPT second** — if time permits before Monday deadline.
- **BIOT third** — stretch goal.

Using multiple teachers adds a second benchmark dimension: *"which pretrained teacher produces the best students via RL-KD?"*

Each teacher is fine-tuned (head only) on the target dataset once, then its checkpoint is frozen and reused across all student distillation runs.

---

## 6. Student Architectures

Four students are selected to provide a **capacity gradient** and **architectural diversity**:

| # | Student | Braindecode Class | ~Params | Architecture Type | Expected Gap from Teacher |
|---|---|---|---|---|---|
| 1 | **EEGNet** | `EEGNetv4` | ~2.6K | Depthwise-separable conv | ~15% — largest gap, strongest KD signal |
| 2 | **ShallowConvNet** | `ShallowFBCSPNet` | ~47K | Spatial-filter (FBCSP-inspired) | ~10% — solid KD signal |
| 3 | **DeepConvNet** | `Deep4Net` | ~173K | Deep convolutional | ~15% — tests if depth helps absorb KD |
| 4 | **ATCNet** | `ATCNet` | ~113K | Attention + temporal conv | ~5% — tests ceiling (already strong) |

### Selection Rationale

- **Capacity gradient**: 2.6K → 47K → 113K → 173K — tests how model size affects KD+RL absorption.
- **Architectural diversity**: depthwise-separable vs. spatial-filter vs. deep-conv vs. attention-temporal — tests which *design pattern* is the best KD receiver.
- **Accuracy discrepancy**: All students have a meaningful accuracy gap from the teacher (~5–15%), ensuring KD has room to improve performance. EEGNet/DeepConvNet have the largest gap (strongest distillation signal), ATCNet has the smallest (tests whether RL adds value even when the student is already strong).
- **All open-access**: Every architecture is available in braindecode (PyTorch-native, open source).

---

## 7. Datasets

All models (teacher and students) are trained and evaluated on the **same datasets** using **identical preprocessing**. Two open-access datasets are used via MOABB:

| Dataset | MOABB Class | Subjects | Classes | Evaluation Protocol |
|---|---|---|---|---|
| **BCI Competition IV 2a** | `BNCI2014_001` | 9 | 4-class MI | Within-session: session 1 → train, session 2 → test |
| **PhysioNet Motor Movement/Imagery** | `PhysioNetMI` | 109 | Multiple MI | Cross-subject: leave-N-subjects-out |

- **BCI Comp IV 2a** is the primary benchmark — standard in the field, results are directly comparable to prior work.
- **PhysioNet** is the generalization test — validates whether KD+RL gains transfer across subjects or are subject-specific.

---

## 8. Same-Umbrella Evaluation Protocol

For KD benchmarking to be valid, all models must be compared under identical conditions. The following constraints are enforced across every experiment:

| Constraint | Specification |
|---|---|
| **Train/test split** | Identical for all models — same subjects, same sessions, same folds |
| **Preprocessing** | Same bandpass filter, epoch window, normalization for all models |
| **Training budget** | Same max epochs, same optimizer (Adam), same LR schedule (cosine decay) |
| **Early stopping** | Same patience, same monitoring metric (validation loss) |
| **Hardware** | All runs on same GPU (CUDA) for latency comparisons |
| **Random seeds** | Fixed seeds for reproducibility |

Each standalone script enforces these constraints internally — no external configuration drift.

---

## 9. Experimental Pipeline

For each (teacher, dataset) combination, the pipeline runs sequentially:

### Step 0 — Fine-Tune Pretrained Teacher

Load pretrained teacher from HuggingFace. Fine-tune classification head on target dataset (freeze backbone). Save checkpoint. Record teacher accuracy as the upper-bound reference.

### For each student architecture $S_i$:

**Phase A — Standalone Training (Baseline)**
- Train $S_i$ from scratch on the same train split.
- **Loss**: Cross-entropy.
- **Report**: accuracy, Cohen's κ, latency, params.

**Phase B — Knowledge Distillation**
- Load frozen fine-tuned teacher checkpoint.
- Train $S_i$ with KD loss: CE + KL($S_i$ ‖ Teacher), temperature $T = 4$.
- Uses same train split, same training budget.
- **Report**: accuracy, **KD Δ** (Phase B − Phase A).

**Phase C — KD + RL Head Fine-Tuning (Proposed Method)**
- Load best Phase B checkpoint.
- Freeze student backbone; apply REINFORCE on classification head only.
- **Reward**: Action-aware reward function:
  $$R(a, y) = \begin{cases} +P_{\text{teacher}}(y) & \text{if } a = y \\ -(1 - P_{\text{teacher}}(a)) & \text{if } a \neq y \end{cases}$$
- **Entropy Regularization**: $\mathcal{L}_{\text{policy}} = -(\log \pi_\theta(a|s) \cdot (R - b)) - \beta_{\text{entropy}} \mathcal{H}(\pi_\theta)$
- **Report**: accuracy, **RL Δ** (Phase C − Phase B).

All three phases evaluate on the **same held-out test set**. Phase A results are shared across teachers (standalone training is teacher-independent).

### Why REINFORCE? (RL Algorithm Primer)

REINFORCE (Williams, 1992) is the foundational policy gradient algorithm.

**Action-Aware Formulation for Classification:**
When the student samples action $a$, if $a == y_{\text{true}}$, it receives positive reinforcement proportional to the teacher's confidence on the target class. If $a \neq y_{\text{true}}$, it receives a negative penalty, ensuring policy gradients suppress incorrect predictions while expanding probability on high-confidence correct predictions.

**Pseudocode for Phase C:**

```python
student.backbone.requires_grad_(False)       # freeze backbone
student.head.requires_grad_(True)            # only tune the head

for trial_eeg, true_label in dataloader:
    logits = student(trial_eeg)
    probs = softmax(logits)
    dist = Categorical(probs)
    action = dist.sample()

    with torch.no_grad():
        teacher_probs = softmax(teacher(trial_eeg))
        teacher_target_prob = teacher_probs[true_label]
        teacher_sampled_prob = teacher_probs[action]

    # Action-aware reward: positive on match, negative penalty on mismatch
    reward = teacher_target_prob if action == true_label else -(1.0 - teacher_sampled_prob)
    advantage = reward - baseline
    
    policy_loss = -(dist.log_prob(action) * advantage) - entropy_coeff * dist.entropy()
    policy_loss.backward()
    optimizer.step()
```

**Why REINFORCE over PPO/GRPO here:**

| | REINFORCE | PPO | GRPO |
|---|---|---|---|
| Stability trick | None | Clips update ratio | Group-relative baseline |
| Needs critic? | No | Yes (value network) | No |
| Code complexity | ~15 lines | ~200+ lines | ~100+ lines |
| Best for | Small action space, short episodes | Large action space, long episodes | LLM alignment |

Our setting — 4-class classification, single-trial episodes, head-only fine-tuning — is the simplest possible RL problem. PPO's clipping and GRPO's group sampling add complexity without benefit. REINFORCE keeps the method section clean and the results attributable to the KD+RL idea, not to RL engineering.

---

## 10. Evaluation Metrics

### Primary Metrics (Per Subject, Per Phase)

| Metric | Purpose | Measurement |
|---|---|---|
| Classification Accuracy (%) | Primary performance | `correct / total` on test set |
| Cohen's Kappa | Chance-corrected agreement | `sklearn.metrics.cohen_kappa_score` |
| F1-Score (Macro) | Class-balanced performance | `sklearn.metrics.f1_score(average='macro')` |
| Confusion Matrix | Per-class error analysis | `sklearn.metrics.confusion_matrix` |

### Benchmark Deltas (The Novel Metrics)

| Metric | Definition | What It Proves |
|---|---|---|
| KD Δ (%) | KD Acc − Standalone Acc | Distillation transfers knowledge |
| RL Δ (%) | KD+RL Acc − KD Acc | RL fine-tuning adds value beyond KD |

### Model Complexity

| Metric | Measurement |
|---|---|
| Parameter Count (#) | `sum(p.numel() for p in model.parameters())` |
| Inference Latency (ms/trial) | `torch.cuda.Event` timing, 100 warmup + 1000 averaged runs |
| Training Time (s) per phase | Wall-clock time for Phase A, B, C separately |

### Reporting Format

- All metrics reported **per subject** (9 subjects for BCI Comp IV 2a).
- Summary row: **mean ± std** across subjects.
- All results logged as structured JSON for programmatic analysis.

---

## 11. Expected Results Tables (Per Dataset)

One table per teacher. Phase A (Standalone) is shared across teachers.

### Table A — Standalone Baselines (Teacher-Independent)

| Student | Params | Standalone Acc | Cohen's κ | Latency (ms) |
|---|---|---|---|---|
| EEGNet | 2.6K | — | — | — |
| ShallowConvNet | 47K | — | — | — |
| ATCNet | 113K | — | — | — |
| DeepConvNet | 173K | — | — | — |

### Table B — KD + RL Results per Teacher

**Teacher: LaBraM** (fine-tuned acc = —)

| Student | KD Acc | KD+RL Acc | KD Δ | RL Δ |
|---|---|---|---|---|
| EEGNet | — | — | — | — |
| ShallowConvNet | — | — | — | — |
| ATCNet | — | — | — | — |
| DeepConvNet | — | — | — | — |

**Teacher: EEGPT** (fine-tuned acc = —)

| Student | KD Acc | KD+RL Acc | KD Δ | RL Δ |
|---|---|---|---|---|
| EEGNet | — | — | — | — |
| ShallowConvNet | — | — | — | — |
| ATCNet | — | — | — | — |
| DeepConvNet | — | — | — | — |

**Teacher: BIOT** (fine-tuned acc = —)

| Student | KD Acc | KD+RL Acc | KD Δ | RL Δ |
|---|---|---|---|---|
| EEGNet | — | — | — | — |
| ShallowConvNet | — | — | — | — |
| ATCNet | — | — | — | — |
| DeepConvNet | — | — | — | — |

- **KD Δ** = KD Acc − Standalone Acc (distillation gain).
- **RL Δ** = KD+RL Acc − KD Acc (RL fine-tuning gain).
- Cross-teacher comparison reveals which pretrained model produces the best students.

---

## 12. Script Structure

Each script is **fully self-contained** — loads data, trains, evaluates, and saves metrics. Executed sequentially; teacher fine-tuning runs first.

```
d:\eeg-bci-kd\
│
├── finetune_labram.py            # Fine-tune LaBraM head, save checkpoint
├── finetune_eegpt.py             # Fine-tune EEGPT head, save checkpoint
├── finetune_biot.py              # Fine-tune BIOT head, save checkpoint
│
├── distill_eegnet.py             # Phase A → B → C for EEGNet (all teachers)
├── distill_shallowconv.py        # Phase A → B → C for ShallowConvNet (all teachers)
├── distill_deepconv.py           # Phase A → B → C for DeepConvNet (all teachers)
├── distill_atcnet.py             # Phase A → B → C for ATCNet (all teachers)
│
└── results/                      # Checkpoints + per-model metrics (JSON)
    ├── labram/
    ├── eegpt/
    └── biot/
```

Each distillation script runs Phase A once (standalone, teacher-independent), then Phase B + C per available teacher checkpoint.

---

## 13. Implementation Stack

| Component | Library | Role |
|---|---|---|
| Data loading & evaluation | **MOABB** | Standardized dataset access, preprocessing, CV splits |
| Student architectures | **Braindecode** | EEGNetv4, ShallowFBCSPNet, Deep4Net, ATCNet |
| Pretrained teachers | **Braindecode + HuggingFace** | LaBraM, EEGPT, BIOT via `from_pretrained()` |
| Training framework | **PyTorch** (CUDA) | Training loops, loss computation, GPU acceleration |
| RL fine-tuning | **Custom REINFORCE** (~20 lines) | Head-only policy gradient; no heavy RL library needed |
| Project management | **uv** | Dependency management, Python 3.13 |

---

## 14. Key Design Decisions

1. **Pretrained teachers, no training from scratch**: All teachers are foundation models with published pretrained weights. Only the classification head is fine-tuned on the target dataset. This ensures strong teacher accuracy and mirrors real-world usage.
2. **Multiple teachers**: LaBraM, EEGPT, BIOT — adds a cross-teacher comparison dimension (*"which foundation model produces the best students?"*). Executed in priority order given deadline constraints.
3. **Same-umbrella protocol**: All models share identical data splits, preprocessing, training budget, and evaluation — ensures accuracy deltas are attributable to architecture, not configuration drift.
4. **4 students**: Provides a capacity gradient (2.6K–173K) and architectural diversity without padding. Each student tests a different hypothesis about KD absorption.
5. **RL algorithm**: REINFORCE over PPO/SAC — simplicity is a feature for reproducibility and prevents the RL stage from confounding the architecture comparison.
6. **Standalone scripts**: Each script is self-contained and executed sequentially. Phase A is shared across teachers. Maximizes reproducibility.
7. **Two datasets**: BCI Comp IV 2a (primary, within-session) + PhysioNet (generalization, cross-subject). Both open-access via MOABB.

---

## 15. Deadline Plan (Monday)

| Priority | Task | Status |
|---|---|---|
| **P0** | Fine-tune LaBraM + distill all 4 students (BCI Comp IV 2a) | 🔲 |
| **P1** | Fine-tune EEGPT + distill all 4 students (BCI Comp IV 2a) | 🔲 |
| **P2** | Fine-tune BIOT + distill all 4 students (BCI Comp IV 2a) | 🔲 |
| **P3** | Repeat P0–P2 on PhysioNet (generalization) | 🔲 |

P0 is the minimum viable result. Each additional teacher strengthens the paper.

---

## References

1. Sedi Nzakuna et al. (2025). *Real-world evaluation of deep learning decoders for motor imagery EEG-based BCIs.* Frontiers in Neuroscience. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12745444/) · [ResearchGate](https://www.researchgate.net/publication/398728173)
2. DLink (2026). *Distilling layer-wise and dominant knowledge from EEG foundation models.* [arXiv:2604.15016](https://arxiv.org/html/2604.15016v1)
3. RL-KD Architecture Search (2025). *RL for neural architecture search and hyperparameter optimization in knowledge distillation.* [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0950705125012511)