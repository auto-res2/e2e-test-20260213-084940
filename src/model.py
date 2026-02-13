import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset
from sklearn.linear_model import LogisticRegression
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.preprocess import extract_last_number, normalize_answer


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-x)))


class BaseRunner:
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, cfg) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = model.device
        self.max_new_tokens_cot = int(cfg.run.training.decoding.max_new_tokens_cot)
        self.max_new_tokens_blind = int(cfg.run.training.decoding.max_new_tokens_blind)
        self.tau = float(getattr(cfg.run, "tau_skepticism_gate", 0.55)) if hasattr(cfg.run, "tau_skepticism_gate") else 0.55
        self.logreg_C = float(getattr(cfg.run, "logreg_C", 1.0)) if hasattr(cfg.run, "logreg_C") else 1.0
        self.calibration_set_size_M = int(getattr(cfg.run, "calibration_set_size_M", cfg.run.dataset.calibration_size))

    def update_hyperparams(self, params: Dict) -> None:
        if "tau_skepticism_gate" in params:
            self.tau = float(params["tau_skepticism_gate"])
        if "max_new_tokens_cot" in params:
            self.max_new_tokens_cot = int(params["max_new_tokens_cot"])
        if "logreg_C" in params:
            self.logreg_C = float(params["logreg_C"])
        if "calibration_set_size_M" in params:
            self.calibration_set_size_M = int(params["calibration_set_size_M"])

    def sample_optuna_params(self, trial) -> Dict:
        params = {}
        for space in self.cfg.run.optuna.search_spaces:
            name = space.param_name
            dist = space.distribution_type
            if dist == "uniform":
                params[name] = trial.suggest_float(name, float(space.low), float(space.high))
            elif dist == "loguniform":
                params[name] = trial.suggest_float(name, float(space.low), float(space.high), log=True)
            elif dist == "categorical":
                params[name] = trial.suggest_categorical(name, list(space.choices))
        return params

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg.run.dataset.preprocessing.max_length,
        ).to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=self.cfg.run.training.decoding.do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)

    @torch.no_grad()
    def seq_logprob(self, prompt: str, completion: str) -> float:
        if getattr(self.model.config, "is_encoder_decoder", False):
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.cfg.run.dataset.preprocessing.max_length,
            ).to(self.device)
            labels = self.tokenizer(completion, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
            labels[labels == self.tokenizer.pad_token_id] = -100
            outputs = self.model(**inputs, labels=labels)
            n_tokens = (labels != -100).sum().item()
            return float(-outputs.loss.item() * max(n_tokens, 1))

        prompt_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg.run.dataset.preprocessing.max_length,
        ).input_ids.to(self.device)
        completion_ids = self.tokenizer(completion, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.ones_like(full_ids)
        labels = full_ids.clone()
        labels[:, : prompt_ids.shape[1]] = -100
        outputs = self.model(full_ids, attention_mask=attention_mask, labels=labels)
        n_tokens = (labels != -100).sum().item()
        return float(-outputs.loss.item() * max(n_tokens, 1))

    def margin_yes_no(self, prompt: str) -> float:
        lp_yes = self.seq_logprob(prompt, " yes")
        lp_no = self.seq_logprob(prompt, " no")
        return lp_yes - lp_no

    def zero_shot(self, q: str) -> Optional[str]:
        prompt = f"Q: {q}\nA:"
        return extract_last_number(self.generate(prompt, max_new_tokens=32))

    def zero_shot_cot(self, q: str) -> Tuple[Optional[str], str]:
        p1 = f"Q: {q}\nA: Let's think step by step."
        z = self.generate(p1, max_new_tokens=self.max_new_tokens_cot)
        p2 = f"Q: {q}\nA: {z}\nTherefore, the answer (arabic numerals) is"
        a = extract_last_number(self.generate(p2, max_new_tokens=16))
        return a, z

    def blind_solve(self, q: str) -> Optional[str]:
        p = "Solve quickly. Output ONLY the final number.\n" + f"Problem: {q}"
        return extract_last_number(self.generate(p, max_new_tokens=self.max_new_tokens_blind))

    def verifier_features(self, q: str, a: str) -> np.ndarray:
        p_correct = (
            "You are a strict verifier. Reply with exactly 'yes' or 'no'.\n"
            f"Problem: {q}\nProposed answer: {a}\n"
            "Is the proposed answer correct?"
        )
        p_violate = (
            "You are a strict verifier. Reply with exactly 'yes' or 'no'.\n"
            f"Problem: {q}\nProposed answer: {a}\n"
            "Does the proposed answer violate any constraint in the problem?"
        )
        m_correct = self.margin_yes_no(p_correct)
        m_violate = self.margin_yes_no(p_violate)
        return np.array([m_correct, -m_violate], dtype=np.float32)

    def build_calibrator(self, cal_ds: Dataset):
        X = []
        y = []
        M = min(self.calibration_set_size_M, len(cal_ds))
        for ex in cal_ds.select(range(M)):
            q = ex["question"]
            gold = normalize_answer(ex["answer"], self.cfg)
            a_cot, _ = self.zero_shot_cot(q)
            a_blind = self.blind_solve(q)
            for a in [a_cot, a_blind]:
                if a is None or gold is None:
                    continue
                X.append(self.verifier_features(q, a))
                y.append(1 if a == gold else 0)
        if len(set(y)) < 2:
            return None
        clf = LogisticRegression(solver="liblinear", C=self.logreg_C)
        clf.fit(np.stack(X), np.array(y))
        return clf

    def predict(self, q: str) -> Tuple[Optional[str], Dict]:
        pred = self.zero_shot(q)
        return pred, {"a_cot": None, "a_blind": None, "p_cot": None, "p_blind": None}


class C2FCoTRunner(BaseRunner):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, cfg) -> None:
        super().__init__(model, tokenizer, cfg)
        self.calibrator = None

    def build_calibrator(self, cal_ds: Dataset):
        self.calibrator = super().build_calibrator(cal_ds)
        return self.calibrator

    def calibrated_prob(self, feats: np.ndarray) -> float:
        if self.calibrator is None:
            return _sigmoid(float(feats[0]))
        return float(self.calibrator.predict_proba(feats.reshape(1, -1))[0, 1])

    def predict(self, q: str) -> Tuple[Optional[str], Dict]:
        a_cot, _ = self.zero_shot_cot(q)
        a_blind = self.blind_solve(q)
        if a_cot is None:
            return a_blind, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": None, "p_blind": None}
        if a_blind is None:
            return a_cot, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": None, "p_blind": None}

        p_cot = self.calibrated_prob(self.verifier_features(q, a_cot))
        p_blind = self.calibrated_prob(self.verifier_features(q, a_blind))

        if a_cot == a_blind:
            return a_cot, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": p_cot, "p_blind": p_blind}

        if max(p_cot, p_blind) < self.tau:
            pred = a_cot
        else:
            pred = a_cot if p_cot >= p_blind else a_blind

        details = {"a_cot": a_cot, "a_blind": a_blind, "p_cot": p_cot, "p_blind": p_blind}
        return pred, details


class BCFCoTRunner(BaseRunner):
    def build_calibrator(self, cal_ds: Dataset):
        return None

    def predict(self, q: str) -> Tuple[Optional[str], Dict]:
        a_cot, _ = self.zero_shot_cot(q)
        a_blind = self.blind_solve(q)
        if a_cot is None:
            return a_blind, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": None, "p_blind": None}
        if a_blind is None:
            return a_cot, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": None, "p_blind": None}

        p_correct_cot = _sigmoid(self.verifier_features(q, a_cot)[0])
        p_correct_blind = _sigmoid(self.verifier_features(q, a_blind)[0])

        if a_cot == a_blind:
            return a_cot, {"a_cot": a_cot, "a_blind": a_blind, "p_cot": p_correct_cot, "p_blind": p_correct_blind}

        pred = a_cot if p_correct_cot >= p_correct_blind else a_blind
        details = {"a_cot": a_cot, "a_blind": a_blind, "p_cot": p_correct_cot, "p_blind": p_correct_blind}
        return pred, details
