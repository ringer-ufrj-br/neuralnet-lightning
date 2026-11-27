import torch.nn as nn

from neuralnet_lightning.binary.model import BaseBinaryClassifier
from neuralnet_lightning.models.registry import register_model
from neuralnet_lightning.preprocess.mlp import PreprocessMLP


@register_model("CNN1D")
class ModelCNN1D(BaseBinaryClassifier):
    """1D CNN over the 50 selected rings (norm1), treated as a single-channel sequence."""

    preprocessor = PreprocessMLP

    def build_network(self, input_dim: int = 50) -> nn.Module:
        """(Batch, input_dim) -> (Batch, 1) logits; input_dim comes from PreprocessMLP."""
        features = nn.Sequential(
            # Convolutional Block 1
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Convolutional Block 2
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Derived rather than hardcoded, so changing the kernel/pool sizes or the ring
        # selection does not silently produce a shape mismatch in the first linear.
        flat_dim = 64 * (input_dim // 2)

        return nn.Sequential(
            nn.Unflatten(1, (1, input_dim)),  # (Batch, input_dim) -> (Batch, 1, input_dim)
            features,
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
