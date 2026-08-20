"""
generate_report.py — Read logs & results, generate detailed markdown report tables.

Scans the results/ and logs/ directories for YAML configs, JSON summaries,
and JSONL training logs, then produces a comprehensive markdown report.

Usage:
    uv run python generate_report.py
    uv run python generate_report.py --output results_report.md

Output:
    Writes a detailed markdown file with:
    - Teacher performance table (per subject + aggregate)
    - Student standalone baselines (Phase A)
    - KD results per teacher (Phase B)
    - KD+RL results per teacher (Phase C)
    - Cross-student comparison with KD Δ and RL Δ
    - Training time breakdown
    - Per-subject detail tables
    - Training curve data from JSONL logs
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"


# ──────────────────────────────────────────────────────────────────────────────
# Data Collection
# ──────────────────────────────────────────────────────────────────────────────

def load_yaml(path: Path) -> dict | None:
    """Safely load a YAML file."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: Path) -> dict | None:
    """Safely load a JSON file."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_teacher_results() -> dict[str, dict]:
    """
    Collect all teacher fine-tuning results.

    Returns:
        {teacher_name: {subject_id: {metrics}}}
    """
    teachers = {}

    for teacher_dir in RESULTS_DIR.iterdir():
        if not teacher_dir.is_dir() or teacher_dir.name == "standalone":
            continue

        teacher_name = teacher_dir.name
        teacher_data_dir = teacher_dir / "teacher"
        if not teacher_data_dir.exists():
            continue

        # Try loading summary JSON first
        summary = load_json(teacher_data_dir / "teacher_summary.json")
        if summary and "per_subject" in summary:
            teachers[teacher_name] = {
                "subjects": {
                    int(sid): metrics
                    for sid, metrics in summary["per_subject"].items()
                },
                "aggregate": summary.get("aggregate", {}),
            }
            continue

        # Fallback: load individual subject configs
        subjects = {}
        for subj_dir in sorted(teacher_data_dir.glob("subject_*")):
            config = load_yaml(subj_dir / "config.yaml")
            if config and "metrics" in config:
                sid = config["experiment"]["subject_id"]
                subjects[sid] = config["metrics"]
                subjects[sid]["training_time_s"] = (
                    config.get("training", {}).get("total_time_seconds", 0)
                )

        if subjects:
            teachers[teacher_name] = {"subjects": subjects}

    return teachers


def collect_student_results() -> dict[str, dict[str, dict]]:
    """
    Collect all student results across phases and teachers.

    Returns:
        {student_name: {
            "phase_a": {subject_id: {metrics}},
            "teachers": {teacher_name: {
                "phase_b": {subject_id: {metrics}},
                "phase_c": {subject_id: {metrics}},
            }}
        }}
    """
    students: dict[str, dict] = {}

    # Phase A: standalone results (teacher-independent)
    standalone_dir = RESULTS_DIR / "standalone"
    if standalone_dir.exists():
        for student_dir in sorted(standalone_dir.iterdir()):
            if not student_dir.is_dir():
                continue
            student_name = student_dir.name
            if student_name not in students:
                students[student_name] = {"phase_a": {}, "teachers": {}}

            # Try phase summary first
            summary = load_yaml(student_dir / "phase_summary.yaml")
            if summary and "per_subject" in summary:
                for sid_key, metrics in summary["per_subject"].items():
                    sid = int(sid_key.replace("subject_", ""))
                    students[student_name]["phase_a"][sid] = metrics
            else:
                # Individual configs
                for subj_dir in sorted(student_dir.glob("subject_*")):
                    config = load_yaml(subj_dir / "config.yaml")
                    if config and "metrics" in config:
                        sid = config["experiment"]["subject_id"]
                        students[student_name]["phase_a"][sid] = config["metrics"]

    # Phase B & C: per-teacher results
    for teacher_dir in RESULTS_DIR.iterdir():
        if not teacher_dir.is_dir() or teacher_dir.name in ("standalone",):
            continue
        teacher_name = teacher_dir.name

        for student_dir in sorted(teacher_dir.iterdir()):
            if not student_dir.is_dir() or student_dir.name == "teacher":
                continue
            student_name = student_dir.name

            if student_name not in students:
                students[student_name] = {"phase_a": {}, "teachers": {}}
            if teacher_name not in students[student_name]["teachers"]:
                students[student_name]["teachers"][teacher_name] = {
                    "phase_b": {}, "phase_c": {}
                }

            # Load experiment summary if available
            exp_summary = load_yaml(student_dir / "experiment_summary.yaml")

            for phase_letter, phase_dir_name in [("b", "phase_b"), ("c", "phase_c")]:
                phase_key = f"phase_{phase_letter}"
                phase_path = student_dir / phase_dir_name

                # Try phase summary
                phase_summary = load_yaml(phase_path / "phase_summary.yaml") if phase_path.exists() else None
                if phase_summary and "per_subject" in phase_summary:
                    for sid_key, metrics in phase_summary["per_subject"].items():
                        sid = int(sid_key.replace("subject_", ""))
                        students[student_name]["teachers"][teacher_name][phase_key][sid] = metrics
                elif phase_path.exists():
                    # Individual configs
                    for subj_dir in sorted(phase_path.glob("subject_*")):
                        config = load_yaml(subj_dir / "config.yaml")
                        if config and "metrics" in config:
                            sid = config["experiment"]["subject_id"]
                            m = config["metrics"]
                            m["training_time_s"] = (
                                config.get("training", {}).get("total_time_seconds", 0)
                            )
                            students[student_name]["teachers"][teacher_name][phase_key][sid] = m

    return students


def collect_training_curves() -> dict[str, list[dict]]:
    """
    Parse JSONL log files for epoch-level training curves.

    Returns:
        {log_stem: [list of epoch summary entries]}
    """
    curves = {}

    for log_dir in LOGS_DIR.iterdir():
        if not log_dir.is_dir():
            continue
        for jsonl_file in sorted(log_dir.glob("*.jsonl")):
            entries = []
            try:
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        if record.get("metric_name") == "epoch_summary":
                            entries.append({
                                "phase": record.get("phase", ""),
                                "subject_id": record.get("subject_id", 0),
                                "epoch": record.get("epoch", 0),
                                "train_loss": record.get("train_loss", 0),
                                "val_loss": record.get("val_loss"),
                                "val_accuracy": record.get("val_accuracy"),
                                "lr": record.get("lr"),
                            })
            except (json.JSONDecodeError, KeyError):
                continue

            if entries:
                curves[jsonl_file.stem] = entries

    return curves


# ──────────────────────────────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────────────────────────────

def _mean_std(values: list[float]) -> str:
    """Format mean ± std."""
    if not values:
        return "—"
    import numpy as np
    return f"{np.mean(values):.4f} ± {np.std(values):.4f}"


def _fmt(val, fmt=".4f") -> str:
    """Format a metric value, or return — if missing."""
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:{fmt}}"
    return str(val)


def _delta_fmt(val) -> str:
    """Format a delta value with sign."""
    if val is None:
        return "—"
    return f"{val:+.4f}"


def generate_report(output_path: Path | None = None) -> str:
    """Generate the full markdown report."""
    import numpy as np

    teachers = collect_teacher_results()
    students = collect_student_results()
    curves = collect_training_curves()

    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append("# EEG-BCI Knowledge Distillation — Experiment Report")
    lines.append("")
    lines.append(f"> Generated: {now}")
    lines.append("")

    # ── Summary Stats ──
    n_teachers = len(teachers)
    n_students = len(students)
    n_subjects = 0
    for s in students.values():
        n_subjects = max(n_subjects, len(s.get("phase_a", {})))

    lines.append("## Overview")
    lines.append("")
    lines.append(f"| Item | Count |")
    lines.append(f"|---|---|")
    lines.append(f"| Teachers evaluated | {n_teachers} |")
    lines.append(f"| Student architectures | {n_students} |")
    lines.append(f"| Subjects per dataset | {n_subjects} |")
    lines.append(f"| Log files parsed | {len(curves)} |")
    lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 1: Teacher Performance
    # ══════════════════════════════════════════════════════════════════════════

    if teachers:
        lines.append("---")
        lines.append("")
        lines.append("## 1. Teacher Performance (Fine-Tuned on Target Dataset)")
        lines.append("")

        for teacher_name, teacher_data in sorted(teachers.items()):
            subjects = teacher_data.get("subjects", {})
            if not subjects:
                continue

            lines.append(f"### Teacher: `{teacher_name}`")
            lines.append("")
            lines.append("| Subject | Accuracy | Kappa | F1 Macro | Training Time |")
            lines.append("|---|---|---|---|---|")

            accs, kappas, f1s, times = [], [], [], []
            for sid in sorted(subjects.keys()):
                m = subjects[sid]
                acc = m.get("accuracy")
                kappa = m.get("kappa")
                f1 = m.get("f1_macro")
                t = m.get("training_time_s", 0)

                accs.append(acc) if acc else None
                kappas.append(kappa) if kappa else None
                f1s.append(f1) if f1 else None
                times.append(t) if t else None

                t_str = f"{t:.1f}s" if t else "—"
                lines.append(
                    f"| S{sid:02d} | {_fmt(acc)} | {_fmt(kappa)} | {_fmt(f1)} | {t_str} |"
                )

            lines.append(f"| **Mean ± Std** | **{_mean_std(accs)}** | "
                         f"**{_mean_std(kappas)}** | **{_mean_std(f1s)}** | "
                         f"**{sum(times):.0f}s total** |")
            lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 2: Student Standalone Baselines (Phase A)
    # ══════════════════════════════════════════════════════════════════════════

    if any(s.get("phase_a") for s in students.values()):
        lines.append("---")
        lines.append("")
        lines.append("## 2. Student Standalone Baselines — Phase A (No Teacher)")
        lines.append("")

        # Cross-student comparison table
        lines.append("### Cross-Student Comparison")
        lines.append("")
        lines.append("| Student | Params | Accuracy (Mean ± Std) | Kappa (Mean ± Std) | "
                     "F1 Macro (Mean ± Std) | Latency (ms) |")
        lines.append("|---|---|---|---|---|---|")

        for student_name in sorted(students.keys()):
            phase_a = students[student_name].get("phase_a", {})
            if not phase_a:
                continue

            accs = [m.get("accuracy", 0) for m in phase_a.values()]
            kappas = [m.get("kappa", 0) for m in phase_a.values()]
            f1s = [m.get("f1_macro", 0) for m in phase_a.values()]
            latency = next(
                (m.get("latency_ms") for m in phase_a.values() if "latency_ms" in m), None
            )
            params = next(
                (m.get("params_count") for m in phase_a.values() if "params_count" in m), "—"
            )

            lines.append(
                f"| **{student_name}** | {params} | {_mean_std(accs)} | "
                f"{_mean_std(kappas)} | {_mean_std(f1s)} | {_fmt(latency, '.3f')} |"
            )

        lines.append("")

        # Per-student per-subject detail
        for student_name in sorted(students.keys()):
            phase_a = students[student_name].get("phase_a", {})
            if not phase_a:
                continue

            lines.append(f"### {student_name} — Per-Subject Detail (Phase A)")
            lines.append("")
            lines.append("| Subject | Accuracy | Kappa | F1 Macro | Training Time |")
            lines.append("|---|---|---|---|---|")

            for sid in sorted(phase_a.keys()):
                m = phase_a[sid]
                t = m.get("training_time_s", 0)
                t_str = f"{t:.1f}s" if t else "—"
                lines.append(
                    f"| S{sid:02d} | {_fmt(m.get('accuracy'))} | {_fmt(m.get('kappa'))} | "
                    f"{_fmt(m.get('f1_macro'))} | {t_str} |"
                )
            lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 3: Knowledge Distillation Results (Phase B) — Per Teacher
    # ══════════════════════════════════════════════════════════════════════════

    any_phase_b = any(
        t_data.get("phase_b")
        for s in students.values()
        for t_data in s.get("teachers", {}).values()
    )

    if any_phase_b:
        lines.append("---")
        lines.append("")
        lines.append("## 3. Knowledge Distillation Results — Phase B")
        lines.append("")

        # Collect all teacher names
        all_teachers = set()
        for s in students.values():
            all_teachers.update(s.get("teachers", {}).keys())

        for teacher_name in sorted(all_teachers):
            lines.append(f"### Teacher: `{teacher_name}`")
            lines.append("")
            lines.append("| Student | Standalone Acc | KD Acc | **KD Δ** | Kappa | F1 Macro |")
            lines.append("|---|---|---|---|---|---|")

            for student_name in sorted(students.keys()):
                phase_a = students[student_name].get("phase_a", {})
                phase_b = students[student_name].get("teachers", {}).get(
                    teacher_name, {}
                ).get("phase_b", {})

                if not phase_b:
                    continue

                accs_a = [m.get("accuracy", 0) for m in phase_a.values()]
                accs_b = [m.get("accuracy", 0) for m in phase_b.values()]
                kappas_b = [m.get("kappa", 0) for m in phase_b.values()]
                f1s_b = [m.get("f1_macro", 0) for m in phase_b.values()]

                mean_a = np.mean(accs_a) if accs_a else 0
                mean_b = np.mean(accs_b) if accs_b else 0
                kd_delta = mean_b - mean_a

                lines.append(
                    f"| **{student_name}** | {_mean_std(accs_a)} | {_mean_std(accs_b)} | "
                    f"**{_delta_fmt(kd_delta)}** | {_mean_std(kappas_b)} | {_mean_std(f1s_b)} |"
                )

            lines.append("")

            # Per-subject detail for this teacher
            for student_name in sorted(students.keys()):
                phase_a = students[student_name].get("phase_a", {})
                phase_b = students[student_name].get("teachers", {}).get(
                    teacher_name, {}
                ).get("phase_b", {})

                if not phase_b:
                    continue

                lines.append(f"<details><summary>{student_name} — Per-Subject (Phase B, teacher: {teacher_name})</summary>")
                lines.append("")
                lines.append("| Subject | Standalone | KD Acc | KD Δ | Kappa |")
                lines.append("|---|---|---|---|---|")

                for sid in sorted(phase_b.keys()):
                    mb = phase_b[sid]
                    ma = phase_a.get(sid, {})
                    acc_a = ma.get("accuracy", 0)
                    acc_b = mb.get("accuracy", 0)
                    delta = acc_b - acc_a

                    lines.append(
                        f"| S{sid:02d} | {_fmt(acc_a)} | {_fmt(acc_b)} | "
                        f"{_delta_fmt(delta)} | {_fmt(mb.get('kappa'))} |"
                    )

                lines.append("")
                lines.append("</details>")
                lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 4: KD + RL Results (Phase C) — Per Teacher
    # ══════════════════════════════════════════════════════════════════════════

    any_phase_c = any(
        t_data.get("phase_c")
        for s in students.values()
        for t_data in s.get("teachers", {}).values()
    )

    if any_phase_c:
        lines.append("---")
        lines.append("")
        lines.append("## 4. KD + RL Fine-Tuning Results — Phase C")
        lines.append("")

        for teacher_name in sorted(all_teachers):
            lines.append(f"### Teacher: `{teacher_name}`")
            lines.append("")
            lines.append("| Student | Standalone | KD Acc | KD+RL Acc | **KD Δ** | **RL Δ** | **Total Δ** |")
            lines.append("|---|---|---|---|---|---|---|")

            for student_name in sorted(students.keys()):
                phase_a = students[student_name].get("phase_a", {})
                t_data = students[student_name].get("teachers", {}).get(teacher_name, {})
                phase_b = t_data.get("phase_b", {})
                phase_c = t_data.get("phase_c", {})

                if not phase_c:
                    continue

                accs_a = [m.get("accuracy", 0) for m in phase_a.values()]
                accs_b = [m.get("accuracy", 0) for m in phase_b.values()]
                accs_c = [m.get("accuracy", 0) for m in phase_c.values()]

                mean_a = np.mean(accs_a) if accs_a else 0
                mean_b = np.mean(accs_b) if accs_b else 0
                mean_c = np.mean(accs_c) if accs_c else 0

                kd_delta = mean_b - mean_a
                rl_delta = mean_c - mean_b
                total_delta = mean_c - mean_a

                lines.append(
                    f"| **{student_name}** | {_mean_std(accs_a)} | {_mean_std(accs_b)} | "
                    f"{_mean_std(accs_c)} | **{_delta_fmt(kd_delta)}** | "
                    f"**{_delta_fmt(rl_delta)}** | **{_delta_fmt(total_delta)}** |"
                )

            lines.append("")

            # Per-subject detail
            for student_name in sorted(students.keys()):
                phase_a = students[student_name].get("phase_a", {})
                t_data = students[student_name].get("teachers", {}).get(teacher_name, {})
                phase_b = t_data.get("phase_b", {})
                phase_c = t_data.get("phase_c", {})

                if not phase_c:
                    continue

                lines.append(f"<details><summary>{student_name} — Per-Subject (All Phases, teacher: {teacher_name})</summary>")
                lines.append("")
                lines.append("| Subject | Standalone | KD | KD+RL | KD Δ | RL Δ | Total Δ |")
                lines.append("|---|---|---|---|---|---|---|")

                for sid in sorted(phase_c.keys()):
                    ma = phase_a.get(sid, {})
                    mb = phase_b.get(sid, {})
                    mc = phase_c[sid]

                    acc_a = ma.get("accuracy", 0)
                    acc_b = mb.get("accuracy", 0)
                    acc_c = mc.get("accuracy", 0)

                    lines.append(
                        f"| S{sid:02d} | {_fmt(acc_a)} | {_fmt(acc_b)} | {_fmt(acc_c)} | "
                        f"{_delta_fmt(acc_b - acc_a)} | {_delta_fmt(acc_c - acc_b)} | "
                        f"{_delta_fmt(acc_c - acc_a)} |"
                    )

                lines.append("")
                lines.append("</details>")
                lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 5: Cross-Student × Cross-Teacher Comparison (The Main Table)
    # ══════════════════════════════════════════════════════════════════════════

    if any_phase_c and len(students) > 1:
        lines.append("---")
        lines.append("")
        lines.append("## 5. Cross-Student × Cross-Teacher Comparison")
        lines.append("")
        lines.append("> This is the core results table of the benchmark.")
        lines.append("")

        for teacher_name in sorted(all_teachers):
            lines.append(f"### Teacher: `{teacher_name}`")
            lines.append("")
            lines.append(
                "| Rank | Student | Params | Standalone | KD+RL Acc | "
                "Total Δ | KD Δ | RL Δ | Latency |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")

            # Collect and sort by KD+RL accuracy
            rows = []
            for student_name in sorted(students.keys()):
                phase_a = students[student_name].get("phase_a", {})
                t_data = students[student_name].get("teachers", {}).get(teacher_name, {})
                phase_b = t_data.get("phase_b", {})
                phase_c = t_data.get("phase_c", {})

                if not phase_c:
                    # Fall back to Phase B if C doesn't exist yet
                    if not phase_b:
                        continue
                    accs_final = [m.get("accuracy", 0) for m in phase_b.values()]
                    phase_label = "KD only"
                else:
                    accs_final = [m.get("accuracy", 0) for m in phase_c.values()]
                    phase_label = "KD+RL"

                accs_a = [m.get("accuracy", 0) for m in phase_a.values()]
                accs_b = [m.get("accuracy", 0) for m in phase_b.values()]

                mean_a = np.mean(accs_a) if accs_a else 0
                mean_b = np.mean(accs_b) if accs_b else 0
                mean_final = np.mean(accs_final) if accs_final else 0

                latency = next(
                    (m.get("latency_ms") for m in phase_a.values() if "latency_ms" in m), None
                )

                rows.append({
                    "name": student_name,
                    "params": "—",
                    "standalone": mean_a,
                    "final": mean_final,
                    "total_delta": mean_final - mean_a,
                    "kd_delta": mean_b - mean_a,
                    "rl_delta": mean_final - mean_b if phase_c else 0,
                    "latency": latency,
                })

            # Sort by final accuracy descending
            rows.sort(key=lambda r: r["final"], reverse=True)

            for rank, row in enumerate(rows, 1):
                medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, str(rank))
                lines.append(
                    f"| {medal} | **{row['name']}** | {row['params']} | "
                    f"{_fmt(row['standalone'])} | {_fmt(row['final'])} | "
                    f"**{_delta_fmt(row['total_delta'])}** | "
                    f"{_delta_fmt(row['kd_delta'])} | {_delta_fmt(row['rl_delta'])} | "
                    f"{_fmt(row['latency'], '.3f')} |"
                )

            lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 6: Training Time Breakdown
    # ══════════════════════════════════════════════════════════════════════════

    lines.append("---")
    lines.append("")
    lines.append("## 6. Training Time Breakdown")
    lines.append("")

    has_timing = False
    for student_name in sorted(students.keys()):
        phase_a = students[student_name].get("phase_a", {})
        times_a = [m.get("training_time_s", 0) for m in phase_a.values() if m.get("training_time_s")]

        if not times_a:
            continue
        has_timing = True

        lines.append(f"### {student_name}")
        lines.append("")
        lines.append("| Phase | Total Time | Avg/Subject | Min | Max |")
        lines.append("|---|---|---|---|---|")

        def _time_row(label, times):
            if not times:
                return f"| {label} | — | — | — | — |"
            total = sum(times)
            avg = np.mean(times)
            return (
                f"| {label} | {total:.0f}s ({total/60:.1f}m) | "
                f"{avg:.1f}s | {min(times):.1f}s | {max(times):.1f}s |"
            )

        lines.append(_time_row("Phase A (Standalone)", times_a))

        for teacher_name in sorted(students[student_name].get("teachers", {}).keys()):
            t_data = students[student_name]["teachers"][teacher_name]
            times_b = [m.get("training_time_s", 0) for m in t_data.get("phase_b", {}).values()
                       if m.get("training_time_s")]
            times_c = [m.get("training_time_s", 0) for m in t_data.get("phase_c", {}).values()
                       if m.get("training_time_s")]

            lines.append(_time_row(f"Phase B (KD, {teacher_name})", times_b))
            lines.append(_time_row(f"Phase C (RL, {teacher_name})", times_c))

        lines.append("")

    if not has_timing:
        lines.append("*No training time data available yet.*")
        lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 7: Training Curves Summary
    # ══════════════════════════════════════════════════════════════════════════

    if curves:
        lines.append("---")
        lines.append("")
        lines.append("## 7. Training Logs Parsed")
        lines.append("")
        lines.append("| Log File | Entries | Phases | Subjects |")
        lines.append("|---|---|---|---|")

        for stem, entries in sorted(curves.items()):
            phases = sorted(set(e["phase"] for e in entries))
            subjects = sorted(set(e["subject_id"] for e in entries))
            lines.append(
                f"| `{stem}` | {len(entries)} | {', '.join(str(p) for p in phases)} | "
                f"{', '.join(f'S{s:02d}' for s in subjects)} |"
            )

        lines.append("")

    # ══════════════════════════════════════════════════════════════════════════
    # Section 8: Confusion Matrices
    # ══════════════════════════════════════════════════════════════════════════

    any_cm = False
    for student_name, sdata in students.items():
        for teacher_name, tdata in sdata.get("teachers", {}).items():
            for phase_key in ("phase_b", "phase_c"):
                for sid, m in tdata.get(phase_key, {}).items():
                    if "confusion_matrix" in m:
                        any_cm = True
                        break

    if any_cm:
        lines.append("---")
        lines.append("")
        lines.append("## 8. Confusion Matrices")
        lines.append("")
        lines.append("Classes: Left Hand (0), Right Hand (1), Feet (2), Tongue (3)")
        lines.append("")

        class_labels = ["LH", "RH", "Feet", "Tongue"]

        for student_name in sorted(students.keys()):
            for teacher_name in sorted(students[student_name].get("teachers", {}).keys()):
                t_data = students[student_name]["teachers"][teacher_name]

                # Show Phase C confusion matrix (or B if C not available)
                phase_data = t_data.get("phase_c") or t_data.get("phase_b")
                if not phase_data:
                    continue

                phase_label = "C" if t_data.get("phase_c") else "B"

                # Average confusion matrix across subjects
                cms = [
                    np.array(m["confusion_matrix"])
                    for m in phase_data.values()
                    if "confusion_matrix" in m and m["confusion_matrix"]
                ]

                if not cms:
                    continue

                avg_cm = np.mean(cms, axis=0)

                lines.append(f"### {student_name} (Phase {phase_label}, teacher: {teacher_name}) — Avg Confusion Matrix")
                lines.append("")
                lines.append("| | Pred LH | Pred RH | Pred Feet | Pred Tongue |")
                lines.append("|---|---|---|---|---|")

                for i, label in enumerate(class_labels):
                    row_vals = " | ".join(f"{avg_cm[i][j]:.1f}" for j in range(len(class_labels)))
                    lines.append(f"| **True {label}** | {row_vals} |")

                lines.append("")

    # ── Footer ──
    lines.append("---")
    lines.append("")
    lines.append(f"*Report generated by `generate_report.py` on {now}*")

    report = "\n".join(lines)

    # Write output
    if output_path is None:
        output_path = PROJECT_ROOT / "experiment_report.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Report written to: {output_path}")
    print(f"  Teachers: {n_teachers}")
    print(f"  Students: {n_students}")
    print(f"  Log files: {len(curves)}")

    return report


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    parser = argparse.ArgumentParser(description="Generate experiment report from logs and results.")
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output markdown file path (default: experiment_report.md)",
    )
    args = parser.parse_args()

    output = Path(args.output) if args.output else None
    generate_report(output)
