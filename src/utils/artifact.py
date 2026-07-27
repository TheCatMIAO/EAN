import os
import json
import yaml
import logging
import hashlib
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Union, Optional

# torch is imported lazily inside save_model so the base framework can run in
# sklearn-only environments without a torch install.


class ArtifactManager:










    def __init__(self, exp_name: str, base_dir: str = "results", timestamp: Optional[str] = None):
        # 1. Use provided timestamp (batch mode) or generate new one (single mode)
        self.timestamp = timestamp if timestamp is not None else datetime.now().strftime("%Y%m%d_%H%M%S")

        # Handle batch mode: exp_name like "batch_pdv_models/KNN_PDV"
        if "/" in exp_name:
            parts = exp_name.split("/", 1)
            batch_name = parts[0]
            sub_exp_name = parts[1] if len(parts) > 1 else ""

            # Create parent batch directory
            batch_dir = Path(base_dir) / f"{self.timestamp}_{batch_name}"
            batch_dir.mkdir(parents=True, exist_ok=True)

            # Create subdirectory for individual experiment
            self.exp_dir = batch_dir / sub_exp_name
        else:
            # Single experiment mode
            self.exp_dir = Path(base_dir) / f"{self.timestamp}_{exp_name}"


        self.ckpt_dir = self.exp_dir / "checkpoints"
        self.pred_dir = self.exp_dir / "predictions"


        self._create_dirs()


        self.logger = self._setup_logger()

        self.logger.info(f"Experiment initialized at: {self.exp_dir}")

    def _create_dirs(self):

        for d in [self.exp_dir, self.ckpt_dir, self.pred_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _setup_logger(self):

        exp_fingerprint = hashlib.md5(str(self.exp_dir).encode('utf-8')).hexdigest()[:10]
        logger = logging.getLogger(f"Exp_{self.timestamp}_{exp_fingerprint}")
        logger.setLevel(logging.INFO)


        if logger.handlers:
            return logger

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')


        fh = logging.FileHandler(self.exp_dir / "train.log", mode='w')
        fh.setFormatter(formatter)
        logger.addHandler(fh)


        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        return logger

    def save_config(self, config: Dict[str, Any]):

        save_path = self.exp_dir / "config.yaml"
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        self.logger.info(f"Config saved to {save_path}")

    def save_metrics(self, metrics: Dict[str, float], filename: str = "metrics.json"):

        save_path = self.exp_dir / filename
        with open(save_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        self.logger.info(f"Metrics saved to {save_path}")

    def save_model(self, model: Any, name: str = "model_best.pt"):





        save_path = self.ckpt_dir / name

        try:
            if hasattr(model, 'save'):

                model.save(str(save_path))
            else:
                # 2. Lazy-load torch only when needed so sklearn-only envs work.
                try:
                    import torch
                except ImportError:
                    torch = None

                if torch is not None and isinstance(model, torch.nn.Module):
                    torch.save(model.state_dict(), save_path)
                elif torch is not None and isinstance(model, dict):
                    torch.save(model, save_path)
                else:

                    joblib.dump(model, save_path)

            self.logger.info(f"Model checkpoint saved to {save_path}")

        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            raise e

    def save_predictions(self,
                         ids: list,
                         y_true: list,
                         y_pred: list,
                         y_score: Optional[list] = None,
                         subset: str = "test"):










        data = {"id": ids, "y_true": y_true, "y_pred": y_pred}


        if y_score is not None:


            data["y_score"] = y_score

        df = pd.DataFrame(data)
        csv_path = self.pred_dir / f"preds_{subset}.csv"
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Predictions for {subset} saved to {csv_path}")
