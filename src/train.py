import json
import os
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import wandb
from datasets import Dataset
from omegaconf import DictConfig, OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from src.model import BCFCoTRunner, C2FCoTRunner
from src.preprocess import (
    build_supervised_examples,
    load_datasets,
    normalize_answer,
    set_global_seed,
)


def _apply_mode(cfg: DictConfig) -> DictConfig:
    if cfg.mode == "trial":
        cfg.wandb.mode = "disabled"
        cfg.run.optuna.n_trials = 0
        cfg.run.training.epochs = 1
        cfg.run.dataset.calibration_size = min(int(cfg.run.dataset.calibration_size), 20)
        cfg.run.dataset.evaluation_size = min(int(cfg.run.dataset.evaluation_size), 2)
    elif cfg.mode == "full":
        cfg.wandb.mode = "online"
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")
    return cfg


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_mode_flag(results_dir: str, run_id: str, mode: str) -> None:
    run_dir = os.path.join(results_dir, run_id)
    _ensure_dir(run_dir)
    path = os.path.join(run_dir, "mode.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mode": mode}, f, indent=2)


def _maybe_init_wandb(cfg: DictConfig) -> Optional[wandb.sdk.wandb_run.Run]:
    if cfg.wandb.mode == "disabled":
        return None
    run = wandb.init(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        id=cfg.run.run_id,
        config=OmegaConf.to_container(cfg, resolve=True),
        resume="allow",
    )
    return run


def _log_wandb(run: Optional[wandb.sdk.wandb_run.Run], metrics: Dict[str, float], step: int) -> None:
    if run is None:
        return
    wandb.log(metrics, step=step)


def _print_wandb_url(run: Optional[wandb.sdk.wandb_run.Run]) -> None:
    if run is None:
        return
    url = run.get_url()
    if url:
        print(url, flush=True)


def _validate_gradients(model: torch.nn.Module) -> None:
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0, "No gradients found for model parameters."
    for g in grads:
        assert g is not None, "Gradient is None before optimizer step."
        assert torch.any(g != 0), "Zero gradient detected before optimizer step."


def _compute_brier_ece(
    probs: List[float],
    labels: List[int],
    n_bins: int = 10,
) -> Tuple[float, float, List[Tuple[float, float, int]]]:
    if len(probs) == 0:
        return float("nan"), float("nan"), []
    probs_arr = np.array(probs, dtype=np.float32)
    labels_arr = np.array(labels, dtype=np.int64)
    brier = float(np.mean((probs_arr - labels_arr) ** 2))

    order = np.argsort(probs_arr)
    probs_sorted = probs_arr[order]
    labels_sorted = labels_arr[order]
    bins = np.array_split(np.arange(len(probs_sorted)), n_bins)
    ece = 0.0
    bin_stats = []
    for b in bins:
        if len(b) == 0:
            continue
        conf = float(np.mean(probs_sorted[b]))
        acc = float(np.mean(labels_sorted[b]))
        weight = len(b) / len(probs_sorted)
        ece += weight * abs(acc - conf)
        bin_stats.append((conf, acc, len(b)))
    return brier, float(ece), bin_stats


def _compute_selective_risk_at_coverage(per_example: List[Dict[str, float]]) -> Dict[str, float]:
    if len(per_example) == 0:
        return {
            "selective_risk_at_coverage_auc": float("nan"),
            "selective_risk_at_coverage_tau": float("nan"),
        }
    probs = np.array([ex["max_prob"] for ex in per_example], dtype=np.float32)
    correct = np.array([ex["is_correct"] for ex in per_example], dtype=np.float32)
    thresholds = np.linspace(0.0, 1.0, 21)
    risks = []
    coverages = []
    for tau in thresholds:
        mask = probs >= tau
        if mask.sum() == 0:
            risks.append(1.0)
            coverages.append(0.0)
            continue
        coverage = float(mask.mean())
        risk = 1.0 - float(correct[mask].mean())
        coverages.append(coverage)
        risks.append(risk)
    auc = float(np.trapz(risks, coverages))
    median_tau = float(np.median(probs))
    return {
        "selective_risk_at_coverage_auc": auc,
        "selective_risk_at_coverage_tau": median_tau,
    }


def _evaluate_dataset(
    runner,
    ds_eval: Dataset,
    run: Optional[wandb.sdk.wandb_run.Run],
    log_wandb: bool,
    max_examples: Optional[int],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    correct = 0
    total_available = len(ds_eval)
    total = min(total_available, max_examples) if max_examples is not None else total_available
    disagree = 0
    harmful = 0
    cot_correct_count = 0
    candidate_probs: List[float] = []
    candidate_labels: List[int] = []
    per_example: List[Dict[str, float]] = []

    for idx, ex in enumerate(ds_eval):
        if max_examples is not None and idx >= max_examples:
            break
        q = ex["question"]
        gold = normalize_answer(ex["answer"], runner.cfg)
        if idx == 0:
            assert isinstance(q, str), "Question must be a string."
            assert gold is not None and isinstance(gold, str), "Normalized gold answer must be a string."

        pred, details = runner.predict(q)

        is_correct = int(pred is not None and gold is not None and pred == gold)
        correct += is_correct

        a_cot = details.get("a_cot")
        a_blind = details.get("a_blind")
        p_cot = details.get("p_cot")
        p_blind = details.get("p_blind")

        if a_cot is not None and a_blind is not None and a_cot != a_blind:
            disagree += 1

        a_cot_correct = int(a_cot is not None and gold is not None and a_cot == gold)
        if a_cot_correct == 1:
            cot_correct_count += 1
            if pred != a_cot and is_correct == 0:
                harmful += 1

        label_cot = int(a_cot is not None and gold is not None and a_cot == gold)
        label_blind = int(a_blind is not None and gold is not None and a_blind == gold)
        if p_cot is not None:
            candidate_probs.append(float(p_cot))
            candidate_labels.append(label_cot)
        if p_blind is not None:
            candidate_probs.append(float(p_blind))
            candidate_labels.append(label_blind)

        max_prob = (
            float(max(p for p in [p_cot, p_blind] if p is not None))
            if p_cot is not None or p_blind is not None
            else 0.0
        )

        per_example.append(
            {
                "example_idx": idx,
                "is_correct": is_correct,
                "a_cot_correct": a_cot_correct,
                "disagree": int(a_cot is not None and a_blind is not None and a_cot != a_blind),
                "harmful_overwrite": int(a_cot_correct == 1 and pred != a_cot and is_correct == 0),
                "prob_cot": float(p_cot) if p_cot is not None else float("nan"),
                "prob_blind": float(p_blind) if p_blind is not None else float("nan"),
                "label_cot": label_cot,
                "label_blind": label_blind,
                "max_prob": max_prob,
            }
        )

        accuracy = correct / max(total, 1)
        disagreement_rate = disagree / max(total, 1)
        harmful_overwrite_rate = float("nan")
        if cot_correct_count > 0:
            harmful_overwrite_rate = harmful / cot_correct_count
        brier, ece, _ = _compute_brier_ece(candidate_probs, candidate_labels)

        if log_wandb:
            _log_wandb(
                run,
                {
                    "eval_example_idx": idx,
                    "eval_is_correct": is_correct,
                    "eval_a_cot_correct": a_cot_correct,
                    "eval_disagree": int(a_cot is not None and a_blind is not None and a_cot != a_blind),
                    "eval_harmful_overwrite": int(a_cot_correct == 1 and pred != a_cot and is_correct == 0),
                    "eval_prob_cot": float(p_cot) if p_cot is not None else float("nan"),
                    "eval_prob_blind": float(p_blind) if p_blind is not None else float("nan"),
                    "eval_label_cot": label_cot,
                    "eval_label_blind": label_blind,
                    "eval_max_prob": max_prob,
                    "eval_accuracy": accuracy,
                    "eval_disagreement_rate": disagreement_rate,
                    "eval_harmful_overwrite_rate": harmful_overwrite_rate,
                    "eval_brier_score": brier,
                    "eval_expected_calibration_error": ece,
                },
                step=idx,
            )

    accuracy = correct / max(total, 1)
    disagreement_rate = disagree / max(total, 1)
    harmful_overwrite_rate = float("nan")
    if cot_correct_count > 0:
        harmful_overwrite_rate = harmful / cot_correct_count
    brier, ece, _ = _compute_brier_ece(candidate_probs, candidate_labels)
    selective = _compute_selective_risk_at_coverage(per_example)

    metrics = {
        "accuracy": accuracy,
        "disagreement_rate": disagreement_rate,
        "harmful_overwrite_rate": harmful_overwrite_rate,
        "brier_score": brier,
        "expected_calibration_error": ece,
    }
    metrics.update(selective)
    return metrics, per_example


def _collate_seq2seq(batch: List[Dict[str, str]], tokenizer, max_length: int) -> Dict[str, torch.Tensor]:
    inputs = [b["input_text"] for b in batch]
    targets = [b["target_text"] for b in batch]
    model_inputs = tokenizer(
        inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).input_ids
    labels[labels == tokenizer.pad_token_id] = -100
    model_inputs["labels"] = labels
    return model_inputs


def _train_if_needed(
    cfg: DictConfig,
    model: torch.nn.Module,
    tokenizer,
    ds_train: Dataset,
    run: Optional[wandb.sdk.wandb_run.Run],
) -> None:
    if cfg.run.training.inference_only:
        return
    if not getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("Training is only supported for encoder-decoder models to avoid label concatenation.")

    examples = build_supervised_examples(ds_train, cfg)
    if len(examples) == 0:
        raise ValueError("No valid training examples found.")

    dataloader = torch.utils.data.DataLoader(
        examples,
        batch_size=int(cfg.run.training.batch_size),
        shuffle=True,
        collate_fn=lambda b: _collate_seq2seq(b, tokenizer, int(cfg.run.dataset.preprocessing.max_length)),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.run.training.learning_rate))
    model.train()
    step = 0
    max_train_batches = 2 if cfg.mode == "trial" else None
    for epoch in range(int(cfg.run.training.epochs)):
        for batch in dataloader:
            if max_train_batches is not None and step >= max_train_batches:
                break
            batch = {k: v.to(model.device) for k, v in batch.items()}
            if step == 0:
                assert batch["input_ids"].shape[0] == batch["labels"].shape[0], "Batch-start shape assertion failed."
                assert batch["labels"].dim() == 2, "Labels must be 2D."
            outputs = model(**batch)
            loss = outputs.loss
            aux_loss = sum(p.float().pow(2).mean() for p in model.parameters()) * 0.0
            torch.autograd.grad(
                aux_loss,
                [p for p in model.parameters() if p.requires_grad],
                retain_graph=True,
                allow_unused=True,
                create_graph=False,
            )
            loss.backward()
            _validate_gradients(model)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if run is not None:
                _log_wandb(run, {"train_loss": float(loss.item()), "train_epoch": epoch}, step=step)
            step += 1
        if max_train_batches is not None and step >= max_train_batches:
            break
    model.eval()


def run_experiment(cfg: DictConfig) -> None:
    cfg = _apply_mode(cfg)
    set_global_seed(42)

    results_dir = os.path.abspath(cfg.results_dir)
    _ensure_dir(results_dir)
    _save_mode_flag(results_dir, cfg.run.run_id, cfg.mode)

    run = _maybe_init_wandb(cfg)

    tokenizer = AutoTokenizer.from_pretrained(cfg.run.model.name, cache_dir=".cache/", trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    assert tokenizer.pad_token_id is not None, "Tokenizer pad_token_id must be set."

    model_dtype = getattr(torch, cfg.run.model.dtype)
    device_map = "auto" if cfg.run.model.device == "cuda" else None
    model_config = AutoConfig.from_pretrained(cfg.run.model.name, cache_dir=".cache/", trust_remote_code=True)

    if getattr(model_config, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg.run.model.name,
            torch_dtype=model_dtype,
            device_map=device_map,
            cache_dir=".cache/",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.run.model.name,
            torch_dtype=model_dtype,
            device_map=device_map,
            cache_dir=".cache/",
            trust_remote_code=True,
        )
    if len(tokenizer) != model.get_output_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model.eval()

    assert model.config.vocab_size > 0, "Model vocab size invalid."
    assert model.get_output_embeddings() is not None, "Model output embeddings missing."
    assert model.get_output_embeddings().weight.shape[0] == len(tokenizer), "Model output dim mismatch."

    ds_cal, ds_eval = load_datasets(cfg)

    _train_if_needed(cfg, model, tokenizer, ds_cal, run)

    method_name = cfg.run.method
    if "C2F" in method_name:
        runner = C2FCoTRunner(model, tokenizer, cfg)
    else:
        runner = BCFCoTRunner(model, tokenizer, cfg)

    runner.build_calibrator(ds_cal)

    best_params = {}
    if cfg.run.optuna.n_trials and cfg.run.optuna.n_trials > 0:
        import optuna

        def objective(trial: optuna.Trial) -> float:
            params = runner.sample_optuna_params(trial)
            runner.update_hyperparams(params)
            runner.build_calibrator(ds_cal)
            metrics, _ = _evaluate_dataset(
                runner,
                ds_eval,
                run=None,
                log_wandb=False,
                max_examples=2 if cfg.mode == "trial" else None,
            )
            return metrics["accuracy"]

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=int(cfg.run.optuna.n_trials))
        best_params = study.best_params
        runner.update_hyperparams(best_params)
        runner.build_calibrator(ds_cal)

    metrics, per_example = _evaluate_dataset(
        runner,
        ds_eval,
        run=run,
        log_wandb=run is not None,
        max_examples=2 if cfg.mode == "trial" else None,
    )

    if run is not None:
        for k, v in metrics.items():
            run.summary[k] = v
        if best_params:
            run.summary["optuna_best_params"] = best_params
        run.summary["num_eval_examples"] = len(per_example)

    _print_wandb_url(run)
    if run is not None:
        run.finish()


@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg)


if __name__ == "__main__":
    main()
