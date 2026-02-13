import random
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset, load_dataset
from omegaconf import DictConfig


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_last_number(text: str) -> Optional[str]:
    if text is None:
        return None
    nums = re.findall(r"-?\d[\d,]*", text)
    if not nums:
        return None
    return nums[-1].replace(",", "")


def normalize_gsm8k_answer(ans: str) -> Optional[str]:
    if ans is None:
        return None
    m = re.search(r"####\s*(-?\d[\d,]*)", ans)
    if m:
        return m.group(1).replace(",", "")
    return extract_last_number(ans)


def normalize_answer(ans: str, cfg: DictConfig) -> Optional[str]:
    scheme = cfg.run.dataset.preprocessing.answer_normalization
    if scheme == "gsm8k_last_number":
        return normalize_gsm8k_answer(ans)
    raise ValueError(f"Unknown answer normalization: {scheme}")


def _select_split(ds: Dataset, size: int) -> Dataset:
    if size <= 0:
        return ds.select([])
    size = min(size, len(ds))
    return ds.select(range(size))


def _validate_dataset_schema(ds: Dataset, required_fields: List[str]) -> None:
    for field in required_fields:
        if field not in ds.column_names:
            raise ValueError(f"Dataset missing required field: {field}")
    for idx, ex in enumerate(ds):
        for field in required_fields:
            if ex.get(field) is None:
                raise ValueError(f"Missing {field} at index {idx}")


def load_datasets(cfg: DictConfig) -> Tuple[Dataset, Dataset]:
    name = cfg.run.dataset.name
    subset = cfg.run.dataset.subset
    cal_split = cfg.run.dataset.split.calibration
    eval_split = cfg.run.dataset.split.evaluation
    ds_cal = load_dataset(name, subset, split=cal_split, cache_dir=".cache/")
    ds_eval = load_dataset(name, subset, split=eval_split, cache_dir=".cache/")
    ds_cal = _select_split(ds_cal, int(cfg.run.dataset.calibration_size))
    ds_eval = _select_split(ds_eval, int(cfg.run.dataset.evaluation_size))
    _validate_dataset_schema(ds_cal, ["question", "answer"])
    _validate_dataset_schema(ds_eval, ["question", "answer"])
    return ds_cal, ds_eval


def build_supervised_examples(ds: Dataset, cfg: DictConfig) -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    for idx, ex in enumerate(ds):
        q = ex.get("question")
        gold = normalize_answer(ex.get("answer"), cfg)
        if q is None or gold is None:
            raise ValueError(f"Invalid example at index {idx}")
        prompt = f"Q: {q}\nA:"
        examples.append({"input_text": prompt, "target_text": gold})
    return examples
