import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import wandb
import yaml


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_json(path: str, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _is_lower_better(metric_name: str) -> bool:
    lower_keywords = ["loss", "error", "brier", "ece", "risk"]
    return any(k in metric_name.lower() for k in lower_keywords)


def _plot_learning_curve(history: pd.DataFrame, run_id: str, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = False
    if "eval_accuracy" in history.columns:
        ax.plot(history["eval_accuracy"], label="eval_accuracy")
        plotted = True
    if "train_loss" in history.columns:
        ax.plot(history["train_loss"], label="train_loss")
        plotted = True
    if not plotted:
        plt.close(fig)
        return ""
    ax.set_xlabel("step")
    ax.set_ylabel("metric")
    ax.set_title("Learning Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{run_id}_learning_curve.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_overwrite_outcomes(history: pd.DataFrame, run_id: str, out_dir: str) -> str:
    if "eval_a_cot_correct" not in history.columns or "eval_is_correct" not in history.columns:
        return ""
    a_cot = history["eval_a_cot_correct"].fillna(0).astype(int)
    final = history["eval_is_correct"].fillna(0).astype(int)
    overwrite_wrong = int(((a_cot == 1) & (final == 0)).sum())
    keep_correct = int(((a_cot == 1) & (final == 1)).sum())
    overwrite_correct = int(((a_cot == 0) & (final == 1)).sum())
    keep_wrong = int(((a_cot == 0) & (final == 0)).sum())
    labels = ["kept_correct", "overwritten_wrong", "overwritten_correct", "kept_wrong"]
    values = [keep_correct, overwrite_wrong, overwrite_correct, keep_wrong]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=sns.color_palette("deep", len(labels)))
    ax.set_ylabel("count")
    ax.set_title("Overwrite Outcomes")
    ax.set_xticklabels(labels, rotation=30, ha="right")
    for i, v in enumerate(values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{run_id}_overwrite_outcomes.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_confusion_matrix(history: pd.DataFrame, run_id: str, out_dir: str) -> str:
    if "eval_a_cot_correct" not in history.columns or "eval_is_correct" not in history.columns:
        return ""
    y_true = history["eval_a_cot_correct"].fillna(0).astype(int)
    y_pred = history["eval_is_correct"].fillna(0).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Final correctness")
    ax.set_ylabel("CoT correctness")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{run_id}_confusion_matrix.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _compute_calibration_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(probs)
    probs_sorted = probs[order]
    labels_sorted = labels[order]
    bins = np.array_split(np.arange(len(probs_sorted)), n_bins)
    confs, accs, sizes = [], [], []
    for b in bins:
        if len(b) == 0:
            continue
        confs.append(np.mean(probs_sorted[b]))
        accs.append(np.mean(labels_sorted[b]))
        sizes.append(len(b))
    return np.array(confs), np.array(accs), np.array(sizes)


def _plot_reliability(history: pd.DataFrame, run_id: str, out_dir: str) -> str:
    probs = []
    labels = []
    if "eval_prob_cot" in history.columns and "eval_label_cot" in history.columns:
        probs.extend(history["eval_prob_cot"].dropna().tolist())
        labels.extend(history["eval_label_cot"].dropna().astype(int).tolist())
    if "eval_prob_blind" in history.columns and "eval_label_blind" in history.columns:
        probs.extend(history["eval_prob_blind"].dropna().tolist())
        labels.extend(history["eval_label_blind"].dropna().astype(int).tolist())
    if len(probs) == 0:
        return ""
    probs_arr = np.array(probs, dtype=np.float32)
    labels_arr = np.array(labels, dtype=np.int64)
    confs, accs, _ = _compute_calibration_bins(probs_arr, labels_arr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.plot(confs, accs, marker="o", label="Empirical")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability Diagram")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{run_id}_reliability_diagram.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_probability_hist(history: pd.DataFrame, run_id: str, out_dir: str) -> str:
    if "eval_prob_cot" not in history.columns:
        return ""
    probs = history["eval_prob_cot"].dropna().astype(float).values
    labels = history.get("eval_label_cot", pd.Series([0] * len(probs))).dropna().astype(int).values
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(probs[labels == 1], bins=10, alpha=0.6, label="correct")
    ax.hist(probs[labels == 0], bins=10, alpha=0.6, label="incorrect")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Count")
    ax.set_title("Verifier Probability Histogram")
    ax.legend()
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{run_id}_probability_histogram.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_metric_bar(metrics: Dict[str, Dict[str, float]], metric_name: str, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    run_ids = list(metrics.get(metric_name, {}).keys())
    values = [metrics[metric_name][rid] for rid in run_ids]
    ax.bar(run_ids, values, color=sns.color_palette("deep", len(run_ids)))
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} Comparison")
    ax.set_xticklabels(run_ids, rotation=45, ha="right")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"comparison_{metric_name}_bar_chart.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_metric_table(metrics: Dict[str, Dict[str, float]], out_dir: str) -> str:
    if not metrics:
        return ""
    run_ids = sorted({rid for m in metrics.values() for rid in m.keys()})
    metric_names = sorted(metrics.keys())
    table_data = []
    for rid in run_ids:
        row = [rid]
        for metric in metric_names:
            row.append(metrics.get(metric, {}).get(rid, float("nan")))
        table_data.append(row)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(run_ids) + 1))
    ax.axis("off")
    table = ax.table(
        cellText=[[f"{v:.3f}" if isinstance(v, (float, int)) else str(v) for v in row] for row in table_data],
        colLabels=["run_id"] + metric_names,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "comparison_metrics_table.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_paired_diff_histogram(a: np.ndarray, b: np.ndarray, out_dir: str) -> str:
    diffs = a - b
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(diffs, bins=20, color="steelblue", alpha=0.7)
    ax.axvline(0.0, color="red", linestyle="--")
    ax.set_xlabel("Proposed - Baseline (per-example)")
    ax.set_ylabel("Count")
    ax.set_title("Paired Difference Histogram")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "comparison_paired_difference_histogram.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        diffs.append(float(np.mean(a[idx] - b[idx])))
    diffs = np.array(diffs)
    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    p_value = float(np.mean(np.abs(diffs) >= np.abs(np.mean(a - b))))
    return ci_low, ci_high, p_value


def _assert_full_mode(results_dir: str, run_id: str) -> None:
    mode_path = os.path.join(results_dir, run_id, "mode.json")
    if not os.path.exists(mode_path):
        return
    with open(mode_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    mode = payload.get("mode")
    if mode == "trial":
        raise RuntimeError(f"Evaluation cannot run on trial-mode output for run_id={run_id}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=str)
    parser.add_argument("run_ids", type=str)
    args = parser.parse_args()

    with open("config/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("wandb", {}).get("mode") == "disabled":
        raise RuntimeError("Evaluation cannot run when wandb mode is disabled (trial mode).")
    entity = cfg["wandb"]["entity"]
    project = cfg["wandb"]["project"]

    api = wandb.Api()
    run_ids: List[str] = json.loads(args.run_ids)

    comparison_metrics: Dict[str, Dict[str, float]] = {}
    generated_paths: List[str] = []
    per_run_histories: Dict[str, pd.DataFrame] = {}

    for run_id in run_ids:
        _assert_full_mode(args.results_dir, run_id)
        try:
            run = api.run(f"{entity}/{project}/{run_id}")
        except wandb.errors.CommError:
            print(f"Run not found: {run_id}", flush=True)
            continue
        history = run.history()
        summary = run.summary._json_dict
        config = dict(run.config)

        run_dir = os.path.join(args.results_dir, run_id)
        _ensure_dir(run_dir)

        metrics_path = os.path.join(run_dir, "metrics.json")
        _save_json(metrics_path, {"summary": summary, "config": config, "history": history.to_dict(orient="records")})
        generated_paths.append(metrics_path)

        per_run_histories[run_id] = history

        lc_path = _plot_learning_curve(history, run_id, run_dir)
        if lc_path:
            generated_paths.append(lc_path)
        ow_path = _plot_overwrite_outcomes(history, run_id, run_dir)
        if ow_path:
            generated_paths.append(ow_path)
        cm_path = _plot_confusion_matrix(history, run_id, run_dir)
        if cm_path:
            generated_paths.append(cm_path)
        rel_path = _plot_reliability(history, run_id, run_dir)
        if rel_path:
            generated_paths.append(rel_path)
        hist_path = _plot_probability_hist(history, run_id, run_dir)
        if hist_path:
            generated_paths.append(hist_path)

        for k, v in summary.items():
            if isinstance(v, (int, float)):
                comparison_metrics.setdefault(k, {})[run_id] = float(v)

    comparison_dir = os.path.join(args.results_dir, "comparison")
    _ensure_dir(comparison_dir)

    primary_metric = "accuracy"
    proposed_best = {"run_id": None, "value": -float("inf")}
    baseline_best = {"run_id": None, "value": -float("inf")}

    if primary_metric in comparison_metrics:
        for rid, val in comparison_metrics[primary_metric].items():
            if "proposed" in rid:
                if val > proposed_best["value"]:
                    proposed_best = {"run_id": rid, "value": val}
            if "baseline" in rid or "comparative" in rid:
                if val > baseline_best["value"]:
                    baseline_best = {"run_id": rid, "value": val}

    gap = float("nan")
    if proposed_best["run_id"] and baseline_best["run_id"]:
        if _is_lower_better(primary_metric):
            gap = (baseline_best["value"] - proposed_best["value"]) / max(abs(baseline_best["value"]), 1e-8) * 100
        else:
            gap = (proposed_best["value"] - baseline_best["value"]) / max(abs(baseline_best["value"]), 1e-8) * 100

    significance = {}
    paired_hist_path = ""
    if proposed_best["run_id"] and baseline_best["run_id"]:
        h_prop = per_run_histories.get(proposed_best["run_id"])
        h_base = per_run_histories.get(baseline_best["run_id"])
        if h_prop is not None and h_base is not None:
            if "eval_example_idx" in h_prop.columns and "eval_example_idx" in h_base.columns:
                prop = h_prop.set_index("eval_example_idx")["eval_is_correct"]
                base = h_base.set_index("eval_example_idx")["eval_is_correct"]
                shared = prop.index.intersection(base.index)
                if len(shared) > 0:
                    a = prop.loc[shared].astype(float).values
                    b = base.loc[shared].astype(float).values
                    ci_low, ci_high, p_value = _bootstrap_diff(a, b)
                    significance = {
                        "paired_bootstrap_ci": [ci_low, ci_high],
                        "paired_bootstrap_pvalue": p_value,
                        "mean_diff": float(np.mean(a - b)),
                    }
                    paired_hist_path = _plot_paired_diff_histogram(a, b, comparison_dir)
                    if paired_hist_path:
                        generated_paths.append(paired_hist_path)

    aggregated = {
        "primary_metric": primary_metric,
        "metrics": comparison_metrics,
        "best_proposed": proposed_best,
        "best_baseline": baseline_best,
        "gap": gap,
        "significance": significance,
    }
    aggregated_path = os.path.join(comparison_dir, "aggregated_metrics.json")
    _save_json(aggregated_path, aggregated)
    generated_paths.append(aggregated_path)

    for metric_name in comparison_metrics.keys():
        fig_path = _plot_metric_bar(comparison_metrics, metric_name, comparison_dir)
        generated_paths.append(fig_path)

    table_path = _plot_metric_table(comparison_metrics, comparison_dir)
    if table_path:
        generated_paths.append(table_path)

    for path in generated_paths:
        print(path, flush=True)


if __name__ == "__main__":
    main()
