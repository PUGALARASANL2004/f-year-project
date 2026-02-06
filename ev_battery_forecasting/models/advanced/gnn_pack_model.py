"""
Graph Neural Network for Battery Pack Modeling
Models interconnections between battery cells in multi-cell packs
Predicts pack-level health by considering cell-to-cell interactions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import numpy as np
from typing import Dict, List, Tuple, Optional


class BatteryCellEncoder(nn.Module):
    """Encodes individual battery cell features"""
    
    def __init__(self, input_dim: int = 7, hidden_dim: int = 64, output_dim: int = 64):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class GraphConvBlock(nn.Module):
    """Graph convolutional block with residual connection"""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        num_heads: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Graph Attention Network layer
        self.gat = GATConv(
            in_channels, 
            out_channels // num_heads, 
            heads=num_heads,
            dropout=dropout,
            concat=True
        )
        
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        self.residual = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        
        # Graph convolution
        h = self.gat(x, edge_index)
        h = self.norm(h)
        h = F.relu(h)
        h = self.dropout(h)
        
        # Residual connection
        return h + self.residual(x)


class BatteryPackGNN(nn.Module):
    """
    Graph Neural Network for Battery Pack Modeling
    
    Models multi-cell battery packs where:
    - Nodes = individual battery cells
    - Edges = electrical/thermal connections between cells
    - Node features = cell voltage, current, temperature, SOC, SOH, etc.
    - Edge features = resistance, temperature difference, current flow
    """
    
    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        num_gnn_layers: int = 4,
        num_heads: int = 4,
        output_dim: int = 3,  # Pack SOC, SOH, RUL
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Encode individual cell features
        self.cell_encoder = BatteryCellEncoder(input_dim, hidden_dim, hidden_dim)
        
        # Graph convolutional layers
        self.gnn_layers = nn.ModuleList()
        
        for i in range(num_gnn_layers):
            in_ch = hidden_dim
            out_ch = hidden_dim
            
            self.gnn_layers.append(
                GraphConvBlock(in_ch, out_ch, num_heads, dropout)
            )
        
        # Global pooling and readout
        self.global_pool = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Linear(hidden_dim, hidden_dim // 2)
        ])
        
        # Pack-level prediction head
        self.pack_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Individual cell health prediction
        self.cell_health_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # Cell SOC, SOH
        )
        
        # Anomaly detection head
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Anomaly probability
        )
    
    def forward(
        self, 
        data: Data,
        return_cell_predictions: bool = False,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GNN
        
        Args:
            data: PyTorch Geometric Data object with:
                - x: Node features [num_nodes, input_dim]
                - edge_index: Edge connectivity [2, num_edges]
                - edge_attr: Edge features [num_edges, edge_dim] (optional)
                - batch: Batch assignment [num_nodes] (for batched graphs)
            return_cell_predictions: Whether to return individual cell predictions
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with pack and cell predictions
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.shape[0], dtype=torch.long)
        
        # Encode cell features
        h = self.cell_encoder(x)  # [num_nodes, hidden_dim]
        
        # Apply GNN layers
        attention_weights = []
        
        for gnn_layer in self.gnn_layers:
            h = gnn_layer(h, edge_index)
            
            if return_attention and hasattr(gnn_layer.gat, 'alpha'):
                attention_weights.append(gnn_layer.gat.alpha)
        
        # Global pooling for pack-level features
        h_mean = global_mean_pool(h, batch)  # [num_graphs, hidden_dim]
        h_max = global_max_pool(h, batch)    # [num_graphs, hidden_dim]
        
        # Apply learned pooling
        h_mean_weighted = F.relu(self.global_pool[0](h_mean))
        h_max_weighted = F.relu(self.global_pool[1](h_max))
        
        h_pack = torch.cat([h_mean_weighted, h_max_weighted], dim=-1)  # [num_graphs, hidden_dim]
        
        # Pack-level predictions
        pack_pred = self.pack_head(h_pack)  # [num_graphs, 3]
        
        results = {
            'pack_soc': pack_pred[:, 0] * 100,
            'pack_soh': pack_pred[:, 1] * 100,
            'pack_rul': pack_pred[:, 2] * 2000,
            'embeddings': h_pack
        }
        
        # Cell-level predictions
        if return_cell_predictions:
            cell_health = self.cell_health_head(h)  # [num_nodes, 2]
            cell_anomaly = self.anomaly_head(h)     # [num_nodes, 1]
            
            results['cell_soc'] = cell_health[:, 0] * 100
            results['cell_soh'] = cell_health[:, 1] * 100
            results['cell_anomaly_prob'] = cell_anomaly.squeeze(-1)
        
        # Attention weights
        if return_attention and attention_weights:
            results['attention_weights'] = attention_weights
        
        return results
    
    def detect_weak_cells(
        self, 
        data: Data,
        threshold: float = 0.7
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Identify weak or failing cells in the pack
        
        Args:
            data: Battery pack graph
            threshold: Anomaly probability threshold
            
        Returns:
            Tuple of (weak_cell_indices, anomaly_scores)
        """
        self.eval()
        
        with torch.no_grad():
            output = self(data, return_cell_predictions=True)
            
            anomaly_probs = output['cell_anomaly_prob']
            weak_cells = torch.where(anomaly_probs > threshold)[0]
            
        return weak_cells, anomaly_probs
    
    def predict_imbalance(
        self, 
        data: Data
    ) -> Dict[str, float]:
        """
        Predict cell imbalance metrics
        
        Args:
            data: Battery pack graph
            
        Returns:
            Dictionary with imbalance metrics
        """
        self.eval()
        
        with torch.no_grad():
            output = self(data, return_cell_predictions=True)
            
            cell_soc = output['cell_soc']
            cell_soh = output['cell_soh']
            
            metrics = {
                'soc_std': cell_soc.std().item(),
                'soc_range': (cell_soc.max() - cell_soc.min()).item(),
                'soh_std': cell_soh.std().item(),
                'soh_range': (cell_soh.max() - cell_soh.min()).item(),
                'num_weak_cells': (cell_soh < 70).sum().item(),
                'imbalance_index': (cell_soc.std() + cell_soh.std()).item()
            }
            
        return metrics


class BatteryPackGraphBuilder:
    """Utility class to build battery pack graphs"""
    
    @staticmethod
    def create_series_pack(
        num_cells: int,
        cell_features: np.ndarray
    ) -> Data:
        """
        Create graph for series-connected pack
        
        Args:
            num_cells: Number of cells in series
            cell_features: Features for each cell [num_cells, feature_dim]
            
        Returns:
            PyTorch Geometric Data object
        """
        # Series connection: each cell connects to next
        edge_index = []
        for i in range(num_cells - 1):
            edge_index.append([i, i + 1])
            edge_index.append([i + 1, i])  # Bidirectional
        
        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        x = torch.tensor(cell_features, dtype=torch.float)
        
        return Data(x=x, edge_index=edge_index)
    
    @staticmethod
    def create_parallel_pack(
        num_strings: int,
        cells_per_string: int,
        cell_features: np.ndarray
    ) -> Data:
        """
        Create graph for parallel strings of series cells
        
        Args:
            num_strings: Number of parallel strings
            cells_per_string: Cells per string
            cell_features: Features for all cells
            
        Returns:
            PyTorch Geometric Data object
        """
        edge_index = []
        
        # Within each string (series connections)
        for string_idx in range(num_strings):
            offset = string_idx * cells_per_string
            
            for i in range(cells_per_string - 1):
                edge_index.append([offset + i, offset + i + 1])
                edge_index.append([offset + i + 1, offset + i])
        
        # Between strings (parallel connections at same position)
        for pos in range(cells_per_string):
            for s1 in range(num_strings):
                for s2 in range(s1 + 1, num_strings):
                    cell1 = s1 * cells_per_string + pos
                    cell2 = s2 * cells_per_string + pos
                    edge_index.append([cell1, cell2])
                    edge_index.append([cell2, cell1])
        
        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        x = torch.tensor(cell_features, dtype=torch.float)
        
        return Data(x=x, edge_index=edge_index)
    
    @staticmethod
    def create_custom_topology(
        cell_features: np.ndarray,
        adjacency_matrix: np.ndarray
    ) -> Data:
        """
        Create graph from custom adjacency matrix
        
        Args:
            cell_features: Features for each cell
            adjacency_matrix: Connection matrix [num_cells, num_cells]
            
        Returns:
            PyTorch Geometric Data object
        """
        edge_index = torch.tensor(
            np.array(np.nonzero(adjacency_matrix)), 
            dtype=torch.long
        )
        x = torch.tensor(cell_features, dtype=torch.float)
        
        return Data(x=x, edge_index=edge_index)


if __name__ == "__main__":
    print("🧪 Testing Battery Pack GNN...")
    
    # Create sample battery pack (10 cells in series)
    num_cells = 10
    feature_dim = 7
    
    cell_features = np.random.randn(num_cells, feature_dim)
    
    # Build graph
    pack_graph = BatteryPackGraphBuilder.create_series_pack(num_cells, cell_features)
    
    # Create model
    model = BatteryPackGNN(
        input_dim=feature_dim,
        hidden_dim=128,
        num_gnn_layers=3
    )
    
    # Forward pass
    output = model(pack_graph, return_cell_predictions=True)
    
    print("\n✅ Model Output:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape {value.shape}")
    
    # Test weak cell detection
    weak_cells, scores = model.detect_weak_cells(pack_graph)
    print(f"\n🔍 Weak cells detected: {len(weak_cells)}")
    
    # Test imbalance prediction
    imbalance = model.predict_imbalance(pack_graph)
    print(f"\n📊 Imbalance metrics:")
    for key, value in imbalance.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n✅ Battery Pack GNN ready!")
