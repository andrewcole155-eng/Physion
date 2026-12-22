# app/ml/gnn.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.ml.gnn")

class SubsurfaceGCN(torch.nn.Module):
    """
    A 2-Layer Physics-Informed Graph Convolutional Network.
    Now utilizes dynamic geomechanical edge weights (transmissibility, slip tendency)
    to classify node states based on actual stress rather than just geometric proximity.
    """
    def __init__(self, num_node_features: int, num_classes: int = 2):
        super(SubsurfaceGCN, self).__init__()
        # First layer expands features to a hidden dimension of 16
        self.conv1 = GCNConv(num_node_features, 16)
        # Second layer reduces to the number of classes (0: STABLE, 1: ANOMALOUS)
        self.conv2 = GCNConv(16, num_classes)

    def forward(self, data):
        # Extract features, structure, and the newly injected dynamic edge weights
        x = data.x
        edge_index = data.edge_index
        edge_weight = getattr(data, 'edge_weight', None)
        
        # Spatial convolution 1 (Physics-informed via edge_weight)
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        
        # Spatial convolution 2
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        
        # Output log probabilities for classification
        return F.log_softmax(x, dim=1)