# src/trainers/ml_trainer.py
import numpy as np
from sklearn.metrics import mean_squared_error

from src.training.prediction_saver import standardize_molecule_predictions

from src.core.registry import TRAINERS
from src.trainers.base import BaseTrainer


@TRAINERS.register("MLTrainer")
class MLTrainer(BaseTrainer):
    def __init__(self, model, config, evaluator=None, task=None, artifact_manager=None):
        """Classical ML trainer."""
        super().__init__(model, config, evaluator, task, artifact_manager)

    def run(self, train_data, valid_data=None, test_data=None):
        print(">>> [Trainer] Start Fitting...")

        self.model.fit(train_data)
        print(">>> [Trainer] Fit Complete.")

        unified_metrics = {"standard": {}}
        flat_metrics = {}

        if valid_data:
            print(">>> [Trainer] Evaluating on Validation Set...")
            preds = self.model.predict(valid_data)
            scores = self._predict_scores(valid_data, preds)
            targets = np.array([d.target for d in valid_data])

            if self.evaluator:
                valid_metrics = self.evaluator(y_true=targets, y_pred=preds, y_score=scores)
                for metric_name, value in valid_metrics.items():
                    flat_metrics[f'valid_{metric_name}'] = value
                    unified_metrics['standard'][f'valid_{metric_name}'] = value
                    print(f"    Validation {metric_name}: {value:.4f}")
            else:
                mse = mean_squared_error(targets, preds)
                from math import sqrt
                flat_metrics['valid_rmse'] = sqrt(mse)
                unified_metrics['standard']['valid_rmse'] = sqrt(mse)
                print(f"    Validation RMSE: {flat_metrics['valid_rmse']:.4f}")

            print(f"    Sample Preds: {preds[:3]}")
            print(f"    Sample True:  {targets[:3]}")

        if test_data:
            print(">>> [Trainer] Evaluating on Test Set...")
            preds = self.model.predict(test_data)
            scores = self._predict_scores(test_data, preds)
            targets = np.array([d.target for d in test_data])

            if self.evaluator:
                test_metrics = self.evaluator(y_true=targets, y_pred=preds, y_score=scores)
                for metric_name, value in test_metrics.items():
                    flat_metrics[f'test_{metric_name}'] = value
                    unified_metrics['standard'][f'test_{metric_name}'] = value
                    print(f"    Test {metric_name}: {value:.4f}")
            else:
                mse = mean_squared_error(targets, preds)
                from math import sqrt
                flat_metrics['test_rmse'] = sqrt(mse)
                unified_metrics['standard']['test_rmse'] = sqrt(mse)
                print(f"    Test RMSE: {flat_metrics['test_rmse']:.4f}")

            print(f"    Sample Preds: {preds[:3]}")
            print(f"    Sample True:  {targets[:3]}")

            if self.artifact:
                self.artifact.save_model(self.model, name="model.pkl")

        # `save_train_predictions` defaults True for backwards compat. Set to
        # False in yamls for expensive models (e.g. Uni-Mol) where predicting
        # the full OGB train split regenerates ETKDG conformers + GPU forward
        # — the BBBP 17-minute-timeout culprit. Valid/test predictions are
        # always written because the paper's per-mol error analysis needs them.
        save_train_preds = bool(self.config.get('save_train_predictions',
                                                self.config.get('params', {}).get('save_train_predictions', True)))

        if self.artifact and (train_data or valid_data or test_data):
            import pandas as pd
            all_records = []
            all_preds = []
            all_scores = []
            all_subsets = []

            if train_data and save_train_preds:
                train_preds = self.model.predict(train_data)
                train_scores = self._predict_scores(train_data, train_preds)
                for record, pred in zip(train_data, train_preds):
                    all_records.append(record)
                    all_preds.append(pred)
                all_scores.extend(train_scores)
                all_subsets.extend(['train'] * len(train_data))

            if valid_data:
                valid_preds = self.model.predict(valid_data)
                valid_scores = self._predict_scores(valid_data, valid_preds)
                for record, pred in zip(valid_data, valid_preds):
                    all_records.append(record)
                    all_preds.append(pred)
                all_scores.extend(valid_scores)
                all_subsets.extend(['valid'] * len(valid_data))

            if test_data:
                test_preds = self.model.predict(test_data)
                test_scores = self._predict_scores(test_data, test_preds)
                for record, pred in zip(test_data, test_preds):
                    all_records.append(record)
                    all_preds.append(pred)
                all_scores.extend(test_scores)
                all_subsets.extend(['test'] * len(test_data))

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
            n_train = len(train_data) if train_data else 0
            n_valid = len(valid_data) if valid_data else 0
            n_test = len(test_data) if test_data else 0

            unified_metrics['experiment_name'] = self.config.get('experiment_name', 'unknown')
            unified_metrics['timestamp'] = self.artifact.timestamp
            unified_metrics['dataset_info'] = {
                "n_train": n_train,
                "n_valid": n_valid,
                "n_test": n_test
            }
            self.artifact.save_metrics(unified_metrics, filename="metrics.json")
            print("\n>>> [Trainer] Saved unified metrics to metrics.json")

        return flat_metrics

    def _predict_scores(self, dataset, preds):
        task_type = str(self.config.get('task_type', 'regression')).lower()
        if task_type != 'classification':
            return np.asarray(preds, dtype=float)

        if hasattr(self.model, 'predict_proba'):
            proba = np.asarray(self.model.predict_proba(dataset))
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return proba[:, 1]
            return proba.reshape(-1)

        raw_model = getattr(self.model, 'model', None)
        if raw_model is not None and hasattr(raw_model, 'predict_proba'):
            proba = np.asarray(raw_model.predict_proba(self.model._collate_features(dataset)))
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return proba[:, 1]
            return proba.reshape(-1)

        if raw_model is not None and hasattr(raw_model, 'decision_function'):
            decision = np.asarray(raw_model.decision_function(self.model._collate_features(dataset)))
            return decision.reshape(-1)

        return np.asarray(preds, dtype=float)
