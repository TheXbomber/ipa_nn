import torch

class GCNTrainer:
    def __init__(self, model, optimizer, criterion, scheduler, device):
        """
        Trainer class to encapsulate GCN training and evaluation.
        
        Args:
            model: The neural network model (GCNRouter).
            optimizer: PyTorch optimizer (e.g. Adam).
            criterion: Loss function (e.g. CrossEntropyLoss).
            scheduler: Learning rate scheduler.
            device: torch.device (cpu or cuda).
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device

    def train_epoch(self, loader) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()

            # Forward pass
            logits = self.model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=getattr(data, 'student_x', None))
            loss = self.criterion(logits, data.y)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Accuracy tracking
            preds = logits.argmax(dim=-1)
            correct += (preds == data.y).sum().item()
            total_samples += data.y.size(0)
            total_loss += loss.item()

        acc = correct / total_samples if total_samples > 0 else 0.0
        avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
        return avg_loss, acc

    @torch.no_grad()
    def evaluate(self, loader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for data in loader:
            data = data.to(self.device)
            logits = self.model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=getattr(data, 'student_x', None))
            loss = self.criterion(logits, data.y)

            preds = logits.argmax(dim=-1)
            correct += (preds == data.y).sum().item()
            total_samples += data.y.size(0)
            total_loss += loss.item()

        acc = correct / total_samples if total_samples > 0 else 0.0
        avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
        return avg_loss, acc
