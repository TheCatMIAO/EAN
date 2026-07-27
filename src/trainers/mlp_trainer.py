import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from src.core.registry import LOSSES, TRAINERS
from src.trainers.base import BaseTrainer
from src.training.prediction_saver import standardize_molecule_predictions


@TRAINERS.register("MLPTrainer")
class MLPTrainer(BaseTrainer):





    def __init__(self, model, config, artifact_manager, evaluator=None):







        super().__init__(model, config, evaluator, artifact_manager=artifact_manager)


        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)
        self.artifact.logger.info(f"Model moved to {self.device}")


        self.task_type = config.get('task_type', 'regression')
        self.artifact.logger.info(f"Task type: {self.task_type}")


        loss_cfg = config.get('loss', {}).copy()


        if 'type' not in loss_cfg:
            if self.task_type == 'classification':
                loss_cfg['type'] = 'BCEWithLogits'
            else:
                loss_cfg['type'] = 'MSE'

        self.criterion = LOSSES.build(loss_cfg).to(self.device)
        self.artifact.logger.info(f"Loss function: {loss_cfg['type']}")


        # Optional trainer-level settings:
        #   - optimizer: "Adam" (default) | "AdamW"
        #   - weight_decay: 0 (default) | float — only effective with AdamW
        #   - lr_scheduler: "none" (default) | "cosine" | "step"
        #   - pos_weight: 1.0 (default) | float — multiply BCE loss for positives
        #   - label_smoothing: 0 (default) | float in [0, 0.3] — soften BCE targets
        lr = config.get('params', {}).get('lr', 0.001)
        opt_name = config.get('params', {}).get('optimizer', 'Adam')
        weight_decay = float(config.get('params', {}).get('weight_decay', 0.0))
        if opt_name.lower() == 'adamw':
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.artifact.logger.info(f"Optimizer: {opt_name}, lr={lr}, weight_decay={weight_decay}")

        # LR scheduler (built lazily in run() since it needs total epochs)
        self._scheduler_name = config.get('params', {}).get('lr_scheduler', 'none')
        self._scheduler = None

        # Optional class-balanced BCE via pos_weight (binary classification only).
        # pos_weight > 1 weights positives more (use when negatives dominate).
        # Wraps existing criterion with a positive-class scaling factor.
        self.pos_weight = float(config.get('params', {}).get('pos_weight', 1.0))
        if self.pos_weight != 1.0 and self.task_type == 'classification':
            self._pos_weight_tensor = torch.tensor([self.pos_weight], device=self.device)
            self.artifact.logger.info(f"BCE pos_weight enabled: {self.pos_weight}")
        else:
            self._pos_weight_tensor = None

        # Optional label smoothing for BCE — softens hard targets to (1-eps, eps).
        self.label_smoothing = float(config.get('params', {}).get('label_smoothing', 0.0))
        if self.label_smoothing > 0.0 and self.task_type == 'classification':
            self.artifact.logger.info(f"Label smoothing enabled: {self.label_smoothing}")

        # 5. EAN aux α-regularizer (regression only).
        # When > 0, adds L_aux = E[Σ_m α_m · (ŷ_m - y)²] to MSE loss.
        # Gives the gate a direct per-expert reliability signal beyond the
        # fused-prediction MSE — helps when softmax can't fully suppress
        # systematically biased experts on regression.
        self.aux_alpha_weight = float(config.get('params', {}).get('aux_alpha_weight', 0.0))
        if self.aux_alpha_weight > 0.0:
            self.artifact.logger.info(
                f"EAN aux α-regularizer enabled: λ = {self.aux_alpha_weight} "
                f"(task_type={self.task_type})"
            )

    def _get_model_state(self):
        """Return the state dict used for checkpointing/inference reload."""
        return self.model.state_dict()

    def _load_model_state(self, state):
        """Load a checkpoint state dict back into the model."""
        self.model.load_state_dict(state)

    def _build_dataloader(self, records, shuffle=False):





        valid_records = [r for r in records if r.features is not None]

        if len(valid_records) == 0:
            raise ValueError("No valid records found - all features are None!")


        features = np.stack([r.features for r in valid_records])
        targets = np.array([r.target for r in valid_records])


        X = torch.FloatTensor(features)
        y = torch.FloatTensor(targets)


        dataset = TensorDataset(X, y)
        batch_size = self.config.get('params', {}).get('batch_size', 64)
        seed = int(self.config.get('params', {}).get('seed', self.config.get('seed', 42)))
        generator = torch.Generator().manual_seed(seed) if shuffle else None
        loader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=shuffle, generator=generator)

        return loader, valid_records

    def run(self, train_records, valid_records=None, test_records=None):

        train_loader, _ = self._build_dataloader(train_records, shuffle=True)
        valid_loader, _ = self._build_dataloader(valid_records, shuffle=False) if valid_records else (None, None)

        params = self.config.get('params', {})
        epochs = params.get('epochs', 100)
        early_stopping_patience = int(params.get('early_stopping_patience', 0))
        early_stopping_metric = str(params.get('early_stopping_metric', 'loss')).lower()
        if early_stopping_metric not in ('loss', 'roc_auc', 'mcc'):
            early_stopping_metric = 'loss'
        best_val_loss = float('inf')
        best_val_score = -float('inf')  # for roc_auc / mcc (higher is better)

        # Initialize LR scheduler now that total epochs is known.
        if self._scheduler_name == 'cosine':
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs, eta_min=0.0)
            self.artifact.logger.info(f"LR scheduler: cosine over {epochs} epochs")
        elif self._scheduler_name == 'step':
            step_size = max(1, epochs // 3)
            self._scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=0.5)
            self.artifact.logger.info(f"LR scheduler: step every {step_size} epochs, γ=0.5")
        best_epoch = 0

        for epoch in range(epochs):
            # --- Training ---
            train_loss = self._train_epoch(train_loader)

            # --- Validation ---
            if valid_loader is not None:
                val_loss, val_roc, val_mcc = self._valid_epoch(valid_loader)

                # --- Logging ---
                extras = ""
                if val_roc is not None: extras += f" | Val ROC: {val_roc:.4f}"
                if val_mcc is not None: extras += f" | Val MCC: {val_mcc:.4f}"
                self.artifact.logger.info(
                    f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}{extras}")

                # --- Checkpointing: pick by configured metric ---
                if early_stopping_metric == 'roc_auc' and val_roc is not None:
                    if val_roc > best_val_score:
                        best_val_score = val_roc
                        best_epoch = epoch
                        self.artifact.save_model(self._get_model_state(), "best_model.pt")
                elif early_stopping_metric == 'mcc' and val_mcc is not None:
                    if val_mcc > best_val_score:
                        best_val_score = val_mcc
                        best_epoch = epoch
                        self.artifact.save_model(self._get_model_state(), "best_model.pt")
                else:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch = epoch
                        self.artifact.save_model(self._get_model_state(), "best_model.pt")

                # --- Early stopping (mirrors MaskedMultiTaskMLPTrainer) ---
                if early_stopping_patience > 0 and (epoch - best_epoch) >= early_stopping_patience:
                    self.artifact.logger.info(
                        f"Early stop at epoch {epoch+1} (no val improvement for {early_stopping_patience} epochs, best @ {best_epoch+1})")
                    break
            else:
                self.artifact.logger.info(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}")

            # LR scheduler step (after each epoch).
            if self._scheduler is not None:
                self._scheduler.step()

        if valid_loader is not None:
            best_model_path = self.artifact.ckpt_dir / "best_model.pt"
            if best_model_path.exists():
                state = torch.load(best_model_path, map_location=self.device, weights_only=False)
                self._load_model_state(state)
                self.artifact.logger.info("Loaded best model from checkpoint")


        return self._evaluate(train_records, valid_records, test_records)

    def _train_epoch(self, loader):

        self.model.train()
        total_loss = 0

        for X, y in loader:
            X = X.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            # Forward
            pred = self.model(X)

            # Loss Calculation
            # pred: [batch, 1], y: [batch] -> y.view(-1, 1)
            y_target = y.view(-1, 1)
            # Optional label smoothing (classification only): soften 0/1 → (eps, 1-eps).
            if self.label_smoothing > 0.0 and self.task_type == 'classification':
                eps = self.label_smoothing
                y_target = y_target * (1 - eps) + 0.5 * eps
            # Optional pos_weight (classification only): rescale BCE for positives.
            if self._pos_weight_tensor is not None:
                # Use functional BCE with pos_weight directly (criterion's pos_weight
                # is set at construction time, so we apply manually here).
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    pred, y_target, pos_weight=self._pos_weight_tensor)
            else:
                loss = self.criterion(pred, y_target)

            # EAN aux α-regularizer: L_aux = E[Σ_m α_m · (ŷ_m - y)²]. The
            # gate gets a direct per-expert reliability signal beyond the
            # fused-prediction MSE — penalizes α on bad experts even when
            # the fused prediction happens to be correct.
            if self.aux_alpha_weight > 0.0:
                # MUST use the *_train (non-detached) views — _last_alpha and
                # _last_expert_pred are detached for inspection scripts; using
                # them here would make aux loss a zero-gradient constant.
                alpha = getattr(self.model, '_last_alpha_train', None)
                expert_pred = getattr(self.model, '_last_expert_pred_train', None)
                if alpha is not None and expert_pred is not None:
                    # expert_pred: (B, M, T); alpha: (B, M) or (B, M, T)
                    y_target = y.view(-1, 1, 1).expand_as(expert_pred)  # (B, M, T)
                    if self.task_type == 'classification':
                        # expert_pred holds per-expert probabilities; use BCE.
                        eps = 1e-6
                        p = expert_pred.clamp(eps, 1.0 - eps)
                        per_expert = -(y_target * torch.log(p) +
                                       (1.0 - y_target) * torch.log(1.0 - p))  # (B, M, T)
                    else:
                        per_expert = (expert_pred - y_target).pow(2)  # (B, M, T)
                    if alpha.dim() == 2:
                        alpha_b = alpha.unsqueeze(-1)  # (B, M, 1) → broadcast over T
                    else:
                        alpha_b = alpha  # (B, M, T)
                    aux = (alpha_b * per_expert).sum(dim=1).mean()
                    loss = loss + self.aux_alpha_weight * aux

            # Backward
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * X.size(0)

        return total_loss / len(loader.dataset)

    def _valid_epoch(self, loader):
        """Validation epoch returns (loss, roc_auc, mcc) — last two only for classification."""
        self.model.eval()
        total_loss = 0
        all_y, all_logits = [], []
        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                y = y.to(self.device)
                pred = self.model(X)
                loss = self.criterion(pred, y.view(-1, 1))
                total_loss += loss.item() * X.size(0)
                all_y.append(y.detach().cpu().numpy())
                all_logits.append(pred.detach().cpu().numpy())
        avg_loss = total_loss / len(loader.dataset)
        roc_auc, mcc = None, None
        if self.task_type == 'classification' and all_y:
            y_arr = np.concatenate(all_y).reshape(-1)
            z_arr = np.concatenate(all_logits).reshape(-1)
            prob = 1.0 / (1.0 + np.exp(-z_arr))
            pred_bin = (prob >= 0.5).astype(int)
            try:
                from sklearn.metrics import roc_auc_score, matthews_corrcoef
                if len(np.unique(y_arr)) > 1:
                    roc_auc = float(roc_auc_score(y_arr, prob))
                    mcc = float(matthews_corrcoef(y_arr, pred_bin))
            except Exception:
                pass
        return avg_loss, roc_auc, mcc

    def _evaluate(self, train_records, valid_records=None, test_records=None):


        unified_metrics = {"standard": {}}
        flat_metrics = {}


        if valid_records:
            print(">>> [Trainer] Evaluating on Validation Set...")
            y_true, y_pred, y_score = self.predict(valid_records)


            if self.evaluator:
                valid_metrics = self.evaluator(y_true=y_true, y_pred=y_pred, y_score=y_score)
                for metric_name, value in valid_metrics.items():
                    flat_metrics[f'valid_{metric_name}'] = value
                    unified_metrics['standard'][f'valid_{metric_name}'] = value
                    print(f"    Validation {metric_name}: {value:.4f}")

            print(f"    Sample Preds: {y_pred[:3]}")
            print(f"    Sample True:  {y_true[:3]}")

            # Save validation predictions (data only - no plots)


        if test_records:
            print(">>> [Trainer] Evaluating on Test Set...")
            y_true, y_pred, y_score = self.predict(test_records)


            if self.evaluator:
                test_metrics = self.evaluator(y_true=y_true, y_pred=y_pred, y_score=y_score)
                for metric_name, value in test_metrics.items():
                    flat_metrics[f'test_{metric_name}'] = value
                    unified_metrics['standard'][f'test_{metric_name}'] = value
                    print(f"    Test {metric_name}: {value:.4f}")

            print(f"    Sample Preds: {y_pred[:3]}")
            print(f"    Sample True:  {y_true[:3]}")

            # Save test predictions (data only - no plots)
            if self.artifact:
                # Save model
                self.artifact.save_model(self._get_model_state(), name="model.pt")


        # ============================================================

        # ============================================================
        if self.artifact and (train_records or valid_records or test_records):
            import pandas as pd
            all_records = []
            all_preds = []
            all_scores = []
            all_subsets = []

            if train_records:
                _, train_valid = self._build_dataloader(train_records, shuffle=False)
                _, train_preds, train_scores = self.predict(train_records)
                for record, pred, score in zip(train_valid, train_preds, train_scores):
                    all_records.append(record)
                    all_preds.append(pred)
                    all_scores.append(score)
                all_subsets.extend(['train'] * len(train_valid))

            if valid_records:
                _, valid_valid = self._build_dataloader(valid_records, shuffle=False)
                _, valid_preds, valid_scores = self.predict(valid_records)
                for record, pred, score in zip(valid_valid, valid_preds, valid_scores):
                    all_records.append(record)
                    all_preds.append(pred)
                    all_scores.append(score)
                all_subsets.extend(['valid'] * len(valid_valid))

            if test_records:
                _, test_valid = self._build_dataloader(test_records, shuffle=False)
                _, test_preds, test_scores = self.predict(test_records)
                for record, pred, score in zip(test_valid, test_preds, test_scores):
                    all_records.append(record)
                    all_preds.append(pred)
                    all_scores.append(score)
                all_subsets.extend(['test'] * len(test_valid))

            molecule_df = pd.DataFrame({
                'mol_id': [r.mol_id for r in all_records],
                'smiles': [r.smiles for r in all_records],
                'true_value': [r.target for r in all_records],
                'predicted_value': all_preds,
                'predicted_score': all_scores,
                'subset': all_subsets
            })
            molecule_df = standardize_molecule_predictions(molecule_df, self.config)
            pred_path = self.artifact.pred_dir / "molecule_predictions.csv"
            molecule_df.to_csv(pred_path, index=False)
            print(f">>> [Trainer] Saved all molecule predictions to {pred_path}")


        if self.artifact:

            n_train = len(train_records) if train_records else 0
            n_valid = len(valid_records) if valid_records else 0
            n_test = len(test_records) if test_records else 0

            unified_metrics['experiment_name'] = self.config.get('experiment_name', 'unknown')
            unified_metrics['timestamp'] = self.artifact.timestamp
            unified_metrics['dataset_info'] = {
                "n_train": n_train,
                "n_valid": n_valid,
                "n_test": n_test
            }
            self.artifact.save_metrics(unified_metrics, filename="metrics.json")
            print(f"\n>>> [Trainer] Saved unified metrics to metrics.json")

        return flat_metrics

    def predict(self, records):



        loader, valid_records = self._build_dataloader(records, shuffle=False)
        self.model.eval()

        y_true_list = []
        y_pred_list = []
        y_score_list = []

        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                logits = self.model(X)  # [batch, 1]


                y_true_list.extend(y.cpu().numpy())




                if self.task_type == 'classification':
                    probs = torch.sigmoid(logits)
                    preds = torch.round(probs)
                    y_score_list.extend(probs.cpu().numpy().flatten())
                    y_pred_list.extend(preds.cpu().numpy().flatten())
                else:
                    y_pred_list.extend(logits.cpu().numpy().flatten())
                    y_score_list.extend(logits.cpu().numpy().flatten())

        return y_true_list, y_pred_list, y_score_list
