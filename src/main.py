import os
import subprocess
import sys

import hydra
from omegaconf import DictConfig


def _apply_mode(cfg: DictConfig) -> None:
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


@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    _apply_mode(cfg)
    results_dir = os.path.abspath(cfg.results_dir)
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        f"run={cfg.run.run_id}",
        f"results_dir={results_dir}",
        f"mode={cfg.mode}",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
