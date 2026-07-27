"""
Neural-network base class for benchmark-style SMILES models.
Provides training, prediction, and testing infrastructure for numpy arrays.
"""

import os
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional
from numpy.typing import ArrayLike


class NNBase:
    """Base class for benchmark-style neural models (CNN, LSTM, Transformer)."""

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
        self.name = 'NN'

    def parameters(self):
        """Return model parameters for optimizer."""
        return self.model.parameters()

    def to(self, device):
        """Move model to device."""
        if self.model is not None:
            self.model = self.model.to(device)
        return self

    def train(self):
        """Set model to training mode (PyTorch API compatibility)."""
        if self.model is not None:
            self.model.train()

    def eval(self):
        """Set model to evaluation mode (PyTorch API compatibility)."""
        if self.model is not None:
            self.model.eval()

    def train_model(self, x_train: ArrayLike, y_train: List[float],
              x_val: Optional[ArrayLike] = None, y_val: Optional[List[float]] = None,
              early_stopping_patience: Optional[int] = None, epochs: Optional[int] = None,
              print_every_n: int = 100):
        """
        Train a neural network.

        Args:
            x_train: Training features (numpy array)
            y_train: Training labels
            x_val: Validation features
            y_val: Validation labels
            early_stopping_patience: Early stopping patience
            epochs: Number of epochs to train
            print_every_n: Print progress every n epochs
        """
        if epochs is None:
            epochs = self.epochs
        train_loader = self._numpy_loader(x_train, y_train)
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
            x = batch[0].to(self.device)
            y = batch[1].to(self.device)

            # Reset gradients
            self.optimizer.zero_grad()

            # Forward pass
            y_hat = self.model(x.float())

            # Calculate loss and gradients
            loss = self.loss_fn(self._squeeze_if_needed(y_hat), self._squeeze_if_needed(y))

            # Backpropagation
            loss.backward()
            self.optimizer.step()

        return loss

    def test(self, x_test: ArrayLike, y_test: List[float]):
        """
        Test the model.

        Args:
            x_test: Test features
            y_test: Test labels

        Returns:
            Tuple of (predicted, true) as 1D tensors
        """
        data_loader = self._numpy_loader(x_test, y_test)
        y_pred, y_true = [], []

        with torch.no_grad():
            for batch in data_loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                y_hat = self.model(x.float())
                if isinstance(y_hat, list):
                    y_pred.extend(y_hat)
                    y_true.extend(self._squeeze_if_needed(y).tolist())
                else:
                    y_pred.append(y_hat)
                    y_true.append(self._squeeze_if_needed(y).tolist())

        return torch.tensor(y_pred), torch.tensor(y_true)

    def predict(self, x, batch_size: int = 32):
        """
        Predict on features.

        Args:
            x: Features (numpy array)
            batch_size: Batch size for prediction

        Returns:
            1D tensor of predicted values
        """
        data_loader = self._numpy_loader(x, batch_size=batch_size)
        y_pred = []

        with torch.no_grad():
            for batch in data_loader:
                x = batch[0].to(self.device)
                y_hat = self.model(x.float())
                y_hat = self._squeeze_if_needed(y_hat).tolist()

                if isinstance(y_hat, list):
                    y_pred.extend(y_hat)
                else:
                    y_pred.append(y_hat)

        return torch.tensor(y_pred)

    def _numpy_loader(self, x: ArrayLike, y: Optional[List[float]] = None, batch_size: int = 32, shuffle: bool = False):
        """Create a DataLoader from numpy arrays. Seeded generator when shuffle=True."""
        dataset = NumpyDataset(x, y)
        if shuffle:
            seed = int(getattr(self, 'seed', 42))
            generator = torch.Generator().manual_seed(seed)
            return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def __call__(self, x):
        """
        Forward pass compatible with DLArrayTrainer.

        Args:
            x: Input features [batch_size, ...] (numpy array or tensor)

        Returns:
            Predictions [batch_size, 1]
        """
        return self.model(x.float())

    def _squeeze_if_needed(self, tensor):
        """Squeeze tensor if needed."""
        if len(tensor.shape) > 1 and tensor.shape[1] == 1:
            tensor = tensor.squeeze()
        return tensor

    def __repr__(self):
        return f"{self.name} - Benchmark NN Model"


class NumpyDataset(Dataset):
    """Dataset for numpy arrays."""

    def __init__(self, x: ArrayLike, y: Optional[List[float]] = None):
        """Create a dataset from numpy arrays."""
        super().__init__()

        if y is None:
            y = [0] * len(x)
        self.y = torch.tensor(y).unsqueeze(1)
        self.x = torch.tensor(x).float()

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def __len__(self):
        return len(self.y)