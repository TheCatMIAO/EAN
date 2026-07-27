"""PyTorch trainer for graph neural network models.

Supports PyG Data objects from MolGraph featurizer.
Used by the released AttentiveFP baseline.
"""

import torch
import torch.nn as nn
import numpy as np
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.core.registry import TRAINERS, LOSSES
from src.trainers.base import BaseTrainer
from src.training.prediction_saver import standardize_molecule_predictions


@TRAINERS.register("DLTrainer")
class DLTrainer(BaseTrainer):
    def __init__(self, model, config, artifact_manager, evaluator=None):
        """
        Args:
            model: PyTorch nn.Module (GNNBase subclass)
            config: Experiment config containing lr, batch_size, epochs, task_type, loss
            artifact_manager: ArtifactManager for logging and saving
            evaluator: Standard evaluator for computing metrics
        """
        self.model = model
        self.config = config
        self.artifact = artifact_manager
        self.evaluator = evaluator

        # Device setup
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self._get_pytorch_model().to(self.device)
        if self.artifact:
            self.artifact.logger.info(f"Model moved to {self.device}")

        # Task type
        self.task_type = config.get('task_type', 'regression')
        if self.artifact:
            self.artifact.logger.info(f"Task type: {self.task_type}")

        # Loss function
        loss_cfg = config.get('loss', {})
        if 'type' not in loss_cfg:
            loss_cfg['type'] = 'MSE' if self.task_type == 'regression' else 'BCEWithLogits'
        self.criterion = LOSSES.build(loss_cfg).to(self.device)
        if self.artifact:
            self.artifact.logger.info(f"Loss function: {loss_cfg['type']}")

        # Optimizer
        lr = config.get('params', {}).get('lr', 0.001)
        self.optimizer = torch.optim.Adam(self._get_pytorch_model().parameters(), lr=lr)
        if self.artifact:
            self.artifact.logger.info(f"Learning rate: {lr}")

        # Training parameters
        self.epochs = config.get('params', {}).get('epochs', 100)
        self.batch_size = config.get('params', {}).get('batch_size', 32)
        self.early_stopping_patience = config.get('params', {}).get('early_stopping_patience', 50)

        # Seed: prefer trainer-level seed, fall back to experiment/global seed.
        self.seed = int(config.get('params', {}).get('seed', config.get('seed', 42)))

    def _build_dataloader(self, records, shuffle=False):
        """Build PyG DataLoader from records. When shuffle=True, use a seeded
        generator so batch ordering is reproducible across runs."""
        graph_data_list = [r.features for r in records if r.features is not None]
        generator = torch.Generator().manual_seed(self.seed) if shuffle else None
        return DataLoader(graph_data_list, batch_size=self.batch_size,
                          shuffle=shuffle, generator=generator)

    def run(self, train_records, valid_records=None, test_records=None):
        """
        Run the training loop.

        Args:
            train_records: Training DataRecords
            valid_records: Validation DataRecords (optional)
            test_records: Test DataRecords (optional)

        Returns:
            Dictionary of metrics
        """
        if self.artifact:
            self.artifact.logger.info(">>> Starting training...")

        train_loader = self._build_dataloader(train_records, shuffle=True)

        valid_loader = None
        if valid_records:
            valid_loader = self._build_dataloader(valid_records, shuffle=False)

        # Training loop
        best_monitor_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        for epoch in range(self.epochs):
            train_loss = self._train_epoch(train_loader)

            valid_loss = None
            if valid_loader:
                valid_loss = self._valid_epoch(valid_loader)

            if self.artifact:
                log_msg = f"Epoch {epoch+1}/{self.epochs} | Train Loss: {train_loss:.4f}"
                if valid_loss is not None:
                    log_msg += f" | Valid Loss: {valid_loss:.4f}"
                self.artifact.logger.info(log_msg)

            # When no validation set is available in random train/test experiments,
            # fall back to training loss so a best checkpoint is still produced.
            monitor_loss = valid_loss if valid_loss is not None else train_loss
            monitor_name = "valid" if valid_loss is not None else "train"

            if monitor_loss < best_monitor_loss:
                best_monitor_loss = monitor_loss
                best_epoch = epoch
                patience_counter = 0
                if self.artifact:
                    self.artifact.save_model(self._get_model_state(), "best_model.pt")
                    self.artifact.logger.info(
                        f"Saved best model checkpoint using {monitor_name} loss at epoch {epoch+1}"
                    )
            elif valid_loss is not None:
                patience_counter += 1

            # Early stopping still only applies when a validation set exists.
            if valid_loss is not None and patience_counter >= self.early_stopping_patience:
                if self.artifact:
                    self.artifact.logger.info(f">>> Early stopping at epoch {epoch+1}")
                break

        # Load best model
        if self.artifact:
            best_model_path = self.artifact.ckpt_dir / "best_model.pt"
            if best_model_path.exists():
                state = torch.load(best_model_path, map_location=self.device)
                self._load_model_state(state)
                if self.artifact:
                    self.artifact.logger.info("Loaded best model from checkpoint")

        # Save all molecule predictions BEFORE running extra evaluators
        # This is required for MMP/AC evaluation which reads molecule_predictions.csv
        if self.artifact and (train_records or valid_records or test_records):
            all_predictions = []
            self._get_pytorch_model().eval()

            with torch.no_grad():
                # Collect train predictions
                if train_records:
                    train_records_filtered = [r for r in train_records if r.features is not None]
                    train_loader = self._build_dataloader(train_records, shuffle=False)
                    record_idx = 0
                    for batch in train_loader:
                        batch = batch.to(self.device)
                        pred = self.model(batch)
                        if self.task_type == 'classification':
                            probs = torch.sigmoid(pred).cpu().numpy().flatten()
                            pred_values = (probs >= 0.5).astype(float)
                            score_values = probs
                        else:
                            pred_values = pred.cpu().numpy().flatten()
                            score_values = pred_values
                        for pred_val, score_val in zip(pred_values, score_values):
                            if record_idx < len(train_records_filtered):
                                record = train_records_filtered[record_idx]
                                all_predictions.append({
                                    'mol_id': record.mol_id,
                                    'smiles': record.smiles,
                                    'true_value': record.target,
                                    'predicted_value': float(pred_val),
                                    'predicted_score': float(score_val),
                                    'subset': 'train'
                                })
                                record_idx += 1

                # Collect valid predictions
                if valid_records:
                    valid_records_filtered = [r for r in valid_records if r.features is not None]
                    valid_loader = self._build_dataloader(valid_records, shuffle=False)
                    record_idx = 0
                    for batch in valid_loader:
                        batch = batch.to(self.device)
                        pred = self.model(batch)
                        if self.task_type == 'classification':
                            probs = torch.sigmoid(pred).cpu().numpy().flatten()
                            pred_values = (probs >= 0.5).astype(float)
                            score_values = probs
                        else:
                            pred_values = pred.cpu().numpy().flatten()
                            score_values = pred_values
                        for pred_val, score_val in zip(pred_values, score_values):
                            if record_idx < len(valid_records_filtered):
                                record = valid_records_filtered[record_idx]
                                all_predictions.append({
                                    'mol_id': record.mol_id,
                                    'smiles': record.smiles,
                                    'true_value': record.target,
                                    'predicted_value': float(pred_val),
                                    'predicted_score': float(score_val),
                                    'subset': 'valid'
                                })
                                record_idx += 1

                # Collect test predictions
                if test_records:
                    test_records_filtered = [r for r in test_records if r.features is not None]
                    test_loader = self._build_dataloader(test_records, shuffle=False)
                    record_idx = 0
                    for batch in test_loader:
                        batch = batch.to(self.device)
                        pred = self.model(batch)
                        if self.task_type == 'classification':
                            probs = torch.sigmoid(pred).cpu().numpy().flatten()
                            pred_values = (probs >= 0.5).astype(float)
                            score_values = probs
                        else:
                            pred_values = pred.cpu().numpy().flatten()
                            score_values = pred_values
                        for pred_val, score_val in zip(pred_values, score_values):
                            if record_idx < len(test_records_filtered):
                                record = test_records_filtered[record_idx]
                                all_predictions.append({
                                    'mol_id': record.mol_id,
                                    'smiles': record.smiles,
                                    'true_value': record.target,
                                    'predicted_value': float(pred_val),
                                    'predicted_score': float(score_val),
                                    'subset': 'test'
                                })
                                record_idx += 1

            # Save unified molecule_predictions.csv
            import pandas as pd
            pred_path = self.artifact.pred_dir / "molecule_predictions.csv"
            molecule_df = pd.DataFrame(all_predictions)
            molecule_df = standardize_molecule_predictions(molecule_df, self.config)
            molecule_df.to_csv(pred_path, index=False)
            if self.artifact:
                self.artifact.logger.info(f">>> Saved molecule predictions to {pred_path} ({len(all_predictions)} molecules)")

        # Initialize unified metrics structure
        unified_metrics = {"standard": {}}
        flat_metrics = {}

        # Evaluate on valid and test sets
        for subset_name, subset_records in [("valid", valid_records), ("test", test_records)]:
            if subset_records:
                subset_metrics = self._evaluate(subset_records, subset_name)
                for key, value in subset_metrics.items():
                    flat_metrics[key] = value
                    if key.startswith(f"{subset_name}_"):
                        unified_metrics['standard'][key] = value

        # Save unified metrics
        if self.artifact:
            unified_metrics['experiment_name'] = self.config.get('experiment_name', 'unknown')
            unified_metrics['timestamp'] = self.artifact.timestamp
            n_train = len(train_records) if train_records else 0
            n_valid = len(valid_records) if valid_records else 0
            n_test = len(test_records) if test_records else 0
            unified_metrics['dataset_info'] = {"n_train": n_train, "n_valid": n_valid, "n_test": n_test}
            self.artifact.save_metrics(unified_metrics, filename="metrics.json")
            self.artifact.logger.info(f">>> Saved unified metrics to metrics.json")

        return flat_metrics

    def _get_pytorch_model(self):
        """Get the actual PyTorch nn.Module, handling nested model structure."""
        return self.model.model if hasattr(self.model, 'model') else self.model

    def _get_model_state(self):
        """Get model state dict."""
        return self._get_pytorch_model().state_dict()

    def _load_model_state(self, state):
        """Load model state dict."""
        self._get_pytorch_model().load_state_dict(state)

    def _train_epoch(self, loader):
        """Train for one epoch."""
        self._get_pytorch_model().train()
        total_loss = 0
        num_graphs = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            pred = self.model(batch)
            loss = self.criterion(pred, batch.y.view(-1, 1))

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            num_graphs += batch.num_graphs

        return total_loss / num_graphs if num_graphs > 0 else 0

    def _valid_epoch(self, loader):
        """Validate for one epoch."""
        self._get_pytorch_model().eval()
        total_loss = 0
        num_graphs = 0

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                pred = self.model(batch)
                loss = self.criterion(pred, batch.y.view(-1, 1))
                total_loss += loss.item() * batch.num_graphs
                num_graphs += batch.num_graphs

        return total_loss / num_graphs if num_graphs > 0 else 0

    def _evaluate(self, records, subset_name):
        """Evaluate on a dataset and compute metrics."""
        loader = self._build_dataloader(records, shuffle=False)
        self._get_pytorch_model().eval()

        y_true_list = []
        y_pred_list = []
        y_score_list = []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                pred = self.model(batch)

                if self.task_type == 'classification':
                    probs = torch.sigmoid(pred)
                    preds = (probs >= 0.5).float()
                    y_pred_list.extend(preds.cpu().numpy().flatten())
                    y_score_list.extend(probs.cpu().numpy().flatten())
                else:
                    regression_preds = pred.cpu().numpy().flatten()
                    y_pred_list.extend(regression_preds)
                    y_score_list.extend(regression_preds)

                y_true_list.extend(batch.y.cpu().numpy())

        y_true = np.array(y_true_list)
        y_pred = np.array(y_pred_list)

        metrics = {}
        if self.evaluator:
            subset_metrics = self.evaluator(y_true=y_true, y_pred=y_pred, y_score=np.array(y_score_list))
            for metric_name, value in subset_metrics.items():
                metrics[f'{subset_name}_{metric_name}'] = value

        if self.artifact:
            self.artifact.logger.info(f">>> {subset_name.capitalize()} Evaluation:")
            for metric_name, value in metrics.items():
                self.artifact.logger.info(f"    {metric_name}: {value:.4f}")

        return metrics
