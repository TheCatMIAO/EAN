"""
DLArrayTrainer: A PyTorch trainer for models that work with numpy array features.

This trainer is designed for PyTorch models (like GINRegressor, GINClassifier) that
expect pre-extracted numpy array features rather than PyG Data objects.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.core.registry import TRAINERS, LOSSES
from src.trainers.base import BaseTrainer
from src.training.prediction_saver import standardize_molecule_predictions


class ArrayDataset(Dataset):
    """PyTorch Dataset for numpy array features."""

    def __init__(self, records):
        """
        Args:
            records: List of DataRecord with numpy array features
        """
        # Filter out records with None features
        self.valid_records = [r for r in records if r.features is not None]

        if len(self.valid_records) == 0:
            raise ValueError("No valid records found - all features are None")

        # Extract features and targets
        self.features = np.array([r.features for r in self.valid_records])
        self.targets = np.array([r.target for r in self.valid_records])

        # Convert to torch tensors
        self.features = torch.FloatTensor(self.features)
        self.targets = torch.FloatTensor(self.targets)

        # For classification, targets need to be LongTensor
        if len(self.targets.shape) == 1:
            # Regression or binary classification
            pass
        elif len(self.targets.shape) > 1:
            # Multi-class or one-hot encoded
            self.targets = torch.FloatTensor(self.targets)

    def __len__(self):
        return len(self.valid_records)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


@TRAINERS.register("DLArrayTrainer")
class DLArrayTrainer(BaseTrainer):
    """
    PyTorch trainer for models using numpy array features.

    This trainer handles PyTorch models (like GINRegressor, GINClassifier)
    that work with pre-extracted numpy array features from featurizers
    like GINFeaturizer.
    """

    def __init__(self, model, config, artifact_manager=None, evaluator=None):
        """
        Args:
            model: PyTorch nn.Module (e.g., GINRegressor, GINClassifier)
            config: Configuration dict containing:
                - task_type: 'regression' or 'classification'
                - device: 'cuda' or 'cpu'
                - params: dict with 'lr', 'epochs', 'batch_size', etc.
                - loss: optional loss config
            artifact_manager: ArtifactManager for logging and saving
            evaluator: Standard Evaluator for metrics
        """
        super().__init__(model, config, evaluator, artifact_manager=artifact_manager)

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
        loss_cfg = config.get('loss', {}).copy()
        if 'type' not in loss_cfg:
            if self.task_type == 'classification':
                loss_cfg['type'] = self._infer_default_classification_loss()
            else:
                loss_cfg['type'] = 'MSE'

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
        self.early_stopping_patience = config.get('params', {}).get('early_stopping_patience', 10)
        # Seed for reproducible DataLoader shuffling
        self.seed = int(config.get('params', {}).get('seed', config.get('seed', 42)))

    def _get_pytorch_model(self):
        """Get the actual PyTorch nn.Module, handling wrapper-style models."""
        return self.model.model if hasattr(self.model, 'model') else self.model

    def _get_model_state(self):
        """Get model state dict."""
        return self._get_pytorch_model().state_dict()

    def _infer_default_classification_loss(self):
        """Infer a sane default loss for binary vs. multi-class classification."""
        pytorch_model = self._get_pytorch_model()

        num_classes = getattr(pytorch_model, 'num_classes', None)
        if isinstance(num_classes, int):
            return 'BCEWithLogits' if num_classes <= 1 else 'CrossEntropy'

        output_dim = getattr(pytorch_model, 'output_dim', None)
        if isinstance(output_dim, int):
            return 'BCEWithLogits' if output_dim == 1 else 'CrossEntropy'

        for module in reversed(list(pytorch_model.modules())):
            if isinstance(module, nn.Linear):
                return 'BCEWithLogits' if module.out_features == 1 else 'CrossEntropy'

        return 'BCEWithLogits'

    def _load_model_state(self, state):
        """Load model state dict."""
        self._get_pytorch_model().load_state_dict(state)

    def _build_dataloader(self, records, shuffle=False):
        """Build PyTorch DataLoader from records. Seeded generator for shuffle."""
        dataset = ArrayDataset(records)
        generator = torch.Generator().manual_seed(self.seed) if shuffle else None
        return DataLoader(dataset, batch_size=self.batch_size,
                          shuffle=shuffle, generator=generator)

    def run(self, train_records, valid_records=None, test_records=None):
        """Run the training loop."""
        if self.artifact:
            self.artifact.logger.info(">>> Starting training...")

        # Build dataloaders
        train_loader = self._build_dataloader(train_records, shuffle=True)

        valid_loader = None
        if valid_records:
            valid_loader = self._build_dataloader(valid_records, shuffle=False)

        # Training loop
        best_monitor_loss = float('inf')
        best_epoch = 0

        for epoch in range(self.epochs):
            # Training
            train_loss = self._train_epoch(train_loader)

            # Validation
            valid_loss = None
            if valid_loader:
                valid_loss = self._valid_epoch(valid_loader)

            # Logging
            if self.artifact:
                log_msg = f"Epoch {epoch+1}/{self.epochs} | Train Loss: {train_loss:.4f}"
                if valid_loss is not None:
                    log_msg += f" | Valid Loss: {valid_loss:.4f}"
                self.artifact.logger.info(log_msg)

            monitor_loss = valid_loss if valid_loss is not None else train_loss
            monitor_name = "valid" if valid_loss is not None else "train"

            # Checkpointing
            if monitor_loss < best_monitor_loss:
                best_monitor_loss = monitor_loss
                best_epoch = epoch
                if self.artifact:
                    self.artifact.save_model(self._get_model_state(), "best_model.pt")
                    self.artifact.logger.info(
                        f"Saved best model checkpoint using {monitor_name} loss at epoch {epoch+1}"
                    )

            # Early stopping
            if valid_loss is not None and epoch - best_epoch >= self.early_stopping_patience:
                if self.artifact:
                    self.artifact.logger.info(f"Early stopping at epoch {epoch+1}")
                break

        # Load best model
        if self.artifact:
            best_model_path = self.artifact.ckpt_dir / "best_model.pt"
            if best_model_path.exists():
                state = torch.load(best_model_path, map_location=self.device)
                self._load_model_state(state)
                if self.artifact:
                    self.artifact.logger.info("Loaded best model from checkpoint")


        unified_metrics = {"standard": {}}
        flat_metrics = {}

        if valid_records:
            valid_metrics = self._evaluate(valid_records, "valid")

            for key, value in valid_metrics.items():
                flat_metrics[key] = value
                if key.startswith('valid_'):
                    unified_metrics['standard'][key] = value

        if test_records:
            test_metrics = self._evaluate(test_records, "test")

            for key, value in test_metrics.items():
                flat_metrics[key] = value
                if key.startswith('test_'):
                    unified_metrics['standard'][key] = value

        # ============================================================

        # ============================================================
        if self.artifact and (train_records or valid_records or test_records):
            import pandas as pd
            all_records = []
            all_preds = []
            all_scores = []
            all_subsets = []

            # Collect train predictions
            if train_records:
                train_valid = ArrayDataset(train_records).valid_records
                train_preds, train_scores = self._predict_dataset_outputs(train_records)
                for record, pred, score in zip(train_valid, train_preds, train_scores):
                    all_records.append(record)
                    all_preds.append(pred)
                    all_scores.append(score)
                all_subsets.extend(['train'] * len(train_valid))

            # Collect valid predictions
            if valid_records:
                valid_valid = ArrayDataset(valid_records).valid_records
                valid_preds, valid_scores = self._predict_dataset_outputs(valid_records)
                for record, pred, score in zip(valid_valid, valid_preds, valid_scores):
                    all_records.append(record)
                    all_preds.append(pred)
                    all_scores.append(score)
                all_subsets.extend(['valid'] * len(valid_valid))

            # Collect test predictions
            if test_records:
                test_valid = ArrayDataset(test_records).valid_records
                test_preds, test_scores = self._predict_dataset_outputs(test_records)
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
            if self.artifact:
                self.artifact.logger.info(f">>> [Trainer] Saved all molecule predictions to {pred_path}")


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
            self.artifact.logger.info(f"Saved unified metrics to metrics.json")

        return flat_metrics

    def _train_epoch(self, loader):
        """Train for one epoch."""
        self._get_pytorch_model().train()
        total_loss = 0
        num_samples = 0

        for features, targets in loader:
            features = features.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            predictions = self.model(features)

            # Compute loss
            if self.task_type == 'classification':
                # For classification, targets should be LongTensor for CrossEntropy
                if predictions.shape[1] == 1:
                    # Binary classification
                    targets = targets.view(-1, 1)
                else:
                    # Multi-class classification
                    targets = targets.long()

            loss = self._compute_loss(predictions, targets)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * features.size(0)
            num_samples += features.size(0)

        return total_loss / num_samples

    def _valid_epoch(self, loader):
        """Validate for one epoch."""
        self._get_pytorch_model().eval()
        total_loss = 0
        num_samples = 0

        with torch.no_grad():
            for features, targets in loader:
                features = features.to(self.device)
                targets = targets.to(self.device)

                predictions = self.model(features)

                if self.task_type == 'classification' and predictions.shape[1] > 1:
                    targets = targets.long()

                loss = self._compute_loss(predictions, targets)

                total_loss += loss.item() * features.size(0)
                num_samples += features.size(0)

        return total_loss / num_samples

    def _predict_dataset_outputs(self, records):
        """Run inference on a dataset and return label/prediction and score lists."""
        loader = self._build_dataloader(records, shuffle=False)
        self._get_pytorch_model().eval()
        preds_list = []
        scores_list = []
        with torch.no_grad():
            for features, _ in loader:
                features = features.to(self.device)
                outputs = self.model(features)
                if self.task_type == 'classification':
                    if outputs.shape[1] == 1:
                        probs = torch.sigmoid(outputs)
                        preds_list.extend((probs >= 0.5).cpu().numpy().astype(float).flatten())
                        scores_list.extend(probs.cpu().numpy().flatten())
                    else:
                        probs = torch.softmax(outputs, dim=1)
                        preds_list.extend(torch.argmax(probs, dim=1).cpu().numpy().astype(float).flatten())
                        scores_list.extend(np.max(probs.cpu().numpy(), axis=1).tolist())
                else:
                    regression_preds = outputs.cpu().numpy().flatten()
                    preds_list.extend(regression_preds)
                    scores_list.extend(regression_preds)
        return preds_list, scores_list

    def _compute_loss(self, predictions, targets):
        """Compute loss based on task type."""
        if self.task_type == 'classification':
            if predictions.shape[1] == 1:
                # Binary classification with BCEWithLogits
                return self.criterion(predictions, targets.view(-1, 1))
            else:
                # Multi-class classification
                return self.criterion(predictions, targets)
        else:
            # Regression
            return self.criterion(predictions, targets.view(-1, 1))

    def _evaluate(self, records, subset_name):
        """Evaluate on a dataset."""
        loader = self._build_dataloader(records, shuffle=False)
        self._get_pytorch_model().eval()

        y_true_list = []
        y_pred_list = []
        y_score_list = []

        with torch.no_grad():
            for features, targets in loader:
                features = features.to(self.device)

                # Forward pass
                outputs = self.model(features)

                # Process outputs based on task type
                if self.task_type == 'classification':
                    if outputs.shape[1] == 1:
                        # Binary classification
                        probs = torch.sigmoid(outputs)
                        preds = (probs >= 0.5).float()
                        y_score_list.extend(probs.cpu().numpy().flatten())
                    else:
                        # Multi-class classification
                        probs = torch.softmax(outputs, dim=1)
                        preds = torch.argmax(probs, dim=1).float()
                        y_score_list.extend(probs.cpu().numpy())

                    y_pred_list.extend(preds.cpu().numpy())
                else:
                    # Regression
                    y_pred_list.extend(outputs.cpu().numpy().flatten())
                    y_score_list.extend(outputs.cpu().numpy().flatten())

                y_true_list.extend(targets.cpu().numpy())

        # Convert to numpy arrays
        y_true = np.array(y_true_list)
        y_pred = np.array(y_pred_list)

        # Compute metrics
        metrics = {}
        if self.evaluator:
            subset_metrics = self.evaluator(
                y_true=y_true,
                y_pred=y_pred,
                y_score=np.array(y_score_list),
            )
            for metric_name, value in subset_metrics.items():
                metrics[f'{subset_name}_{metric_name}'] = value

        # Print results
        if self.artifact:
            self.artifact.logger.info(f">>> {subset_name.capitalize()} Evaluation:")
            for metric_name, value in metrics.items():
                self.artifact.logger.info(f"    {metric_name}: {value:.4f}")

        # Save predictions
        if self.artifact:
            # Save model
            if subset_name == "test":
                self.artifact.save_model(self._get_model_state(), "model.pt")

        return metrics
