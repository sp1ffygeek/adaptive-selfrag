"""
Trainer class for Dynamic Weight Learning.

This module contains the training loop and related functionality.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
import json

from ..dynamic_weight.feature_extractor import QueryFeatureExtractor
from ..dynamic_weight.predictor import DynamicWeightPredictor
from ..dynamic_weight.dataset import WeightLearningDataset


class WeightLearningTrainer:
    """Trainer for the dynamic weight predictor."""

    def __init__(
            self,
            model: DynamicWeightPredictor,
            learning_rate: float = 1e-3,
            weight_decay: float = 0.01,
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize trainer.

        Args:
            model: DynamicWeightPredictor model
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            device: Device to train on
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )

        logger.info(f"Trainer initialized on device: {device}")
        logger.info(f"Learning rate: {learning_rate}")
        logger.info(f"Weight decay: {weight_decay}")

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_weight_loss = 0
        total_conf_loss = 0

        for batch_idx, (features, target_weights, target_conf) in enumerate(dataloader):
            features = features.to(self.device)
            target_weights = target_weights.to(self.device)
            target_conf = target_conf.to(self.device)

            # Forward pass
            pred_weights, pred_conf = self.model(features)

            # Weighted MSE loss for weights
            weight_loss = F.mse_loss(pred_weights, target_weights)

            # Confidence loss
            conf_loss = F.binary_cross_entropy(pred_conf, target_conf)

            # Combined loss
            loss = weight_loss + 0.1 * conf_loss

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            total_weight_loss += weight_loss.item()
            total_conf_loss += conf_loss.item()

            if (batch_idx + 1) % 10 == 0:
                logger.debug(
                    f"Batch {batch_idx + 1}/{len(dataloader)}: "
                    f"Loss={loss.item():.4f}"
                )

        n_batches = len(dataloader)
        return {
            'total_loss': total_loss / n_batches,
            'weight_loss': total_weight_loss / n_batches,
            'conf_loss': total_conf_loss / n_batches
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for features, target_weights, target_conf in dataloader:
                features = features.to(self.device)
                target_weights = target_weights.to(self.device)

                pred_weights, _ = self.model(features)

                loss = F.mse_loss(pred_weights, target_weights)
                total_loss += loss.item()

                all_preds.append(pred_weights.cpu().numpy())
                all_targets.append(target_weights.cpu().numpy())

        import numpy as np
        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)

        # Calculate metrics
        mse = np.mean((all_preds - all_targets) ** 2)
        mae = np.mean(np.abs(all_preds - all_targets))

        return {
            'loss': total_loss / len(dataloader),
            'mse': mse,
            'mae': mae
        }

    def fit(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int = 50,
            patience: int = 10,
            checkpoint_dir: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """
        Train the model with early stopping.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            patience: Early stopping patience
            checkpoint_dir: Directory to save checkpoints

        Returns:
            Dictionary with training history
        """
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mse': [],
            'val_mae': []
        }

        best_val_loss = float('inf')
        patience_counter = 0

        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Early stopping patience: {patience}")

        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.evaluate(val_loader)

            # Update learning rate
            self.scheduler.step(val_metrics['loss'])

            # Save history
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_mse'].append(val_metrics['mse'])
            history['val_mae'].append(val_metrics['mae'])

            # Log progress
            logger.info(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_metrics['total_loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val MAE: {val_metrics['mae']:.4f}"
            )

            # Save checkpoint if improved
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0

                if checkpoint_dir:
                    checkpoint_path = checkpoint_dir / 'best_model.pt'
                    self.model.save(str(checkpoint_path))
                    logger.info(f"Saved best model to {checkpoint_path}")
            else:
                patience_counter += 1
                logger.debug(f"No improvement. Patience: {patience_counter}/{patience}")

                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

        logger.success("Training completed!")
        return history

    def save_checkpoint(self, path: str, epoch: int, metrics: Dict):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
        }
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str) -> Dict:
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info(f"Checkpoint loaded from {path}")
        return checkpoint


def train_weight_predictor(
        data_file: str,
        output_dir: str,
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        config: Optional[Dict] = None
) -> DynamicWeightPredictor:
    """
    High-level function to train the weight predictor.

    Args:
        data_file: Path to training data JSON file
        output_dir: Directory to save the trained model
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        config: Optional configuration dictionary

    Returns:
        Trained model
    """
    logger.info("Loading training data...")

    # Load data
    with open(data_file, 'r') as f:
        data = json.load(f)

    queries = data['queries']
    optimal_weights = data['optimal_weights']

    logger.info(f"Loaded {len(queries)} training samples")

    # Create feature extractor and dataset
    feature_extractor = QueryFeatureExtractor()
    dataset = WeightLearningDataset(queries, optimal_weights, feature_extractor)

    # Print dataset statistics
    dataset.print_statistics()

    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    logger.info(f"Train size: {train_size}, Val size: {val_size}")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Create model
    input_dim = dataset.features[0].shape[0]
    model = DynamicWeightPredictor(input_dim=input_dim)

    logger.info(f"Model has {model.get_num_parameters():,} parameters")

    # Create trainer
    trainer = WeightLearningTrainer(model, learning_rate=learning_rate)

    # Train
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=epochs,
        patience=10,
        checkpoint_dir=str(output_path)
    )

    # Save final model
    final_model_path = output_path / 'final_model.pt'
    model.save(str(final_model_path))
    logger.success(f"Final model saved to {final_model_path}")

    # Save training history (convert numpy types to native Python types)
    history_path = output_path / 'training_history.json'
    history_serializable = {
        key: [float(val) for val in values]
        for key, values in history.items()
    }
    with open(history_path, 'w') as f:
        json.dump(history_serializable, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    return model