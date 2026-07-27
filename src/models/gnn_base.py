"""
GNN base class for benchmark-style graph models.
Provides training, prediction, and testing infrastructure.
"""

import os
import pickle
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import List, Optional
from numpy.typing import ArrayLike


class GNNBase:
    """Base class for benchmark-style graph neural network models."""

    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.epoch = 0
        self.epochs = 300
        self.save_path = os.path.join('.', 'best_model.pkl')

        self.model = None
        self.device = None
        self.loss_fn = None
        self.optimizer = None
        self.name = 'GNN'

    def train(self, x_train: List[Data], y_train: List[float],
              x_val: Optional[List[Data]] = None, y_val: Optional[List[float]] = None,
              early_stopping_patience: Optional[int] = None, epochs: Optional[int] = None,
              print_every_n: int = 100):
        """
        Train a graph neural network.

        Args:
            x_train: List of PyG Data objects for training
            y_train: List of bioactivities for training
            x_val: List of PyG Data objects for validation
            y_val: List of bioactivities for validation
            early_stopping_patience: Early stopping patience
            epochs: Number of epochs to train
            print_every_n: Print progress every n epochs
        """
        if epochs is None:
            epochs = self.epochs
        train_loader = self._graphs_to_loader(x_train, y_train)
        patience = None if early_stopping_patience is None else 0

        for epoch in range(epochs):
            # If we reached the end of our patience, load the best model and stop training
            if patience is not None and patience >= early_stopping_patience:
                if print_every_n < epochs:
                    print('Stopping training early')
                try:
                    with open(self.save_path, 'rb') as handle:
                        self.model = pickle.load(handle)
                    os.remove(self.save_path)
                except Exception:
                    print('Could not load best model, keeping the current weights instead')
                break

            # As long as the model is still improving, continue training
            else:
                loss = self._one_epoch(train_loader)
                self.train_losses.append(loss)

                val_loss = 0
                if x_val is not None:
                    val_pred = self.predict(x_val)
                    val_loss = self.loss_fn(self._squeeze_if_needed(val_pred), torch.tensor(y_val))
                self.val_losses.append(val_loss)

                self.epoch += 1

                # Pickle model if it's the best
                if val_loss <= min(self.val_losses):
                    with open(self.save_path, 'wb') as handle:
                        pickle.dump(self.model, handle, protocol=pickle.HIGHEST_PROTOCOL)
                    patience = 0
                else:
                    patience += 1

                if self.epoch % print_every_n == 0:
                    print(f"Epoch {self.epoch} | Train Loss {loss} | Val Loss {val_loss}")

    def _one_epoch(self, train_loader):
        """Perform one forward pass through the training data."""
        for idx, batch in enumerate(train_loader):
            # Move batch to device
            batch.to(self.device)

            # Reset gradients
            self.optimizer.zero_grad()

            # Forward pass
            y_hat = self.model(batch.x.float(), batch.edge_index, (batch.edge_attr.float() if batch.edge_attr is not None else None), batch.batch)

            # Calculate loss and gradients
            loss = self.loss_fn(self._squeeze_if_needed(y_hat), self._squeeze_if_needed(batch.y))

            # Backpropagation
            loss.backward()
            self.optimizer.step()

        return loss

    def test(self, x_test: List[Data], y_test: List[float]):
        """
        Test the model.

        Args:
            x_test: List of PyG Data objects for testing
            y_test: List of bioactivities for testing

        Returns:
            Tuple of (predicted, true) as 1D tensors
        """
        data_loader = self._graphs_to_loader(x_test, y_test, shuffle=False)
        y_pred, y = [], []

        with torch.no_grad():
            for batch in data_loader:
                batch.to(self.device)
                y_hat = self.model(batch.x.float(), batch.edge_index, (batch.edge_attr.float() if batch.edge_attr is not None else None), batch.batch)
                y_hat = self._squeeze_if_needed(y_hat).tolist()
                if isinstance(y_hat, list):
                    y_pred.extend(y_hat)
                    y.extend(self._squeeze_if_needed(batch.y).tolist())
                else:
                    y_pred.append(y_hat)
                    y.append(self._squeeze_if_needed(batch.y).tolist())

        return torch.tensor(y_pred), torch.tensor(y)

    def predict(self, x, batch_size: int = 32):
        """
        Predict bioactivity on molecular graphs.

        Args:
            x: List of PyG Data objects
            batch_size: Batch size for prediction

        Returns:
            1D tensor of predicted values
        """
        loader = DataLoader(x, batch_size=batch_size, shuffle=False)
        y_pred = []

        with torch.no_grad():
            for batch in loader:
                batch.to(self.device)
                y_hat = self.model(batch.x.float(), batch.edge_index, (batch.edge_attr.float() if batch.edge_attr is not None else None), batch.batch)
                y_hat = self._squeeze_if_needed(y_hat).tolist()
                if isinstance(y_hat, list):
                    y_pred.extend(y_hat)
                else:
                    y_pred.append(y_hat)

        return torch.tensor(y_pred)

    def _graphs_to_loader(self, x: List[Data], y: List[float], batch_size: int = 64, shuffle: bool = False):
        """Turn a list of graph objects and labels into a DataLoader.

        When shuffle is True, uses ``self.seed`` (set by trainers via
        ``set_seed``, defaulting to 42) to seed the generator so batch order
        is reproducible across runs.
        """
        for graph, label in zip(x, y):
            graph.y = torch.tensor(label)
        if shuffle:
            seed = int(getattr(self, 'seed', 42))
            generator = torch.Generator().manual_seed(seed)
            return DataLoader(x, batch_size=batch_size, shuffle=True, generator=generator)
        return DataLoader(x, batch_size=batch_size, shuffle=False)

    def __call__(self, batch):
        """
        Forward pass compatible with DLTrainer.

        Args:
            batch: PyG Batch object with x, edge_index, edge_attr, batch attributes

        Returns:
            Predictions [batch_size, 1]
        """
        return self.model(batch.x.float(), batch.edge_index, (batch.edge_attr.float() if batch.edge_attr is not None else None), batch.batch)

    def _squeeze_if_needed(self, tensor):
        """Squeeze tensor if needed."""
        if len(tensor.shape) > 1 and tensor.shape[1] == 1:
            tensor = tensor.squeeze()
        return tensor

    def __repr__(self):
        return f"{self.name} - Benchmark GNN Model"