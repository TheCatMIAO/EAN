"""
Benchmark-focused AttentiveFP model.

Reference:
    Xiong et al. (2020). Pushing the Boundaries of Molecular Representation for Drug Discovery
    with the Graph Attention Mechanism
"""

import torch
from torch_geometric.nn.models import AttentiveFP

from src.models.gnn_base import GNNBase
from src.core.registry import MODELS


@MODELS.register("BenchmarkAFP")
class AFP(GNNBase):
    """Benchmark-focused AttentiveFP model with training infrastructure."""

    def __init__(self, in_channels: int = 37, edge_dim: int = 6, hidden_channels: int = 128,
                 num_layers: int = 4, num_timesteps: int = 3, dropout: float = 0.2,
                 lr: float = 0.0005, epochs: int = 300, out_channels: int = 1, **kwargs):
        """
        Initialize AttentiveFP model.

        Args:
            in_channels: Input node feature dimension
            edge_dim: Edge feature dimension
            hidden_channels: Hidden dimension
            num_layers: Number of GNN layers
            num_timesteps: Number of timesteps for attentive aggregation
            dropout: Dropout rate
            lr: Learning rate
            epochs: Number of training epochs
        """
        super().__init__()

        self.model = AttentiveFP(
            in_channels=in_channels,
            edge_dim=edge_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout
        )
        self.out_channels = out_channels

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = epochs
        self.name = 'BenchmarkAFP'

        # Move model to device
        self.model = self.model.to(self.device)

    def __repr__(self):
        return f"Benchmark AttentiveFP Model:\n{self.model}"