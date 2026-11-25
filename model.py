"""A small edge-aware message-passing GNN for molecular regression."""
from __future__ import annotations
import torch
from torch import nn



class MolecularGNN(nn.Module):
    """Message-passing network followed by mean pooling and a regression head."""
    def __init__(self, atom_feature_dim: int = 27, bond_feature_dim: int = 4, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.atom_encoder = nn.Linear(atom_feature_dim, hidden_dim)
        self.message_layers = nn.ModuleList()
        self.update_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.message_layers.append(nn.Sequential(
                nn.Linear(hidden_dim * 2 + bond_feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            self.update_layers.append(nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, graph_index, num_graphs: int):
        h = torch.relu(self.atom_encoder(x))
        source, destination = edge_index
        for message_layer, update_layer in zip(self.message_layers, self.update_layers):
            if source.numel() > 0:
                message_input = torch.cat([h[source], h[destination], edge_attr], dim=1)
                messages = message_layer(message_input)
                aggregated = torch.zeros_like(h)
                aggregated.index_add_(0, destination, messages)
            else:
                aggregated = torch.zeros_like(h)
            h = h + self.dropout(update_layer(torch.cat([h, aggregated], dim=1)))
            h = torch.relu(h)

        # Mean-pool atom representations into one vector per molecule.
        graph_embeddings = torch.zeros((num_graphs, h.shape[1]), device=h.device, dtype=h.dtype)
        graph_embeddings.index_add_(0, graph_index, h)
        counts = torch.bincount(graph_index, minlength=num_graphs).clamp(min=1).unsqueeze(1)
        graph_embeddings = graph_embeddings / counts
        return self.regressor(graph_embeddings).squeeze(-1)
