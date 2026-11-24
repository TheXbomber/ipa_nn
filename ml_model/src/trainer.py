import torch

try:
    from port_mask import loss_port_mask, router_port_mask
except ImportError:  # imported as a package (src.trainer)
    from .port_mask import loss_port_mask, router_port_mask


class GCNTrainer:
    def __init__(self, model, optimizer, criterion, scheduler, device):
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

            hop_x = getattr(data, 'student_x', None)
            logits = self.model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=hop_x)

            if hop_x is not None and hop_x.size(0) == logits.size(0):
                loss_logits = logits.masked_fill(~loss_port_mask(hop_x, data.y, logits.shape[-1]), -1e9)
                acc_logits = logits.masked_fill(~router_port_mask(hop_x, logits.shape[-1]), -1e9)
            else:
                loss_logits = acc_logits = logits

            loss = self.criterion(loss_logits, data.y)
            loss.backward()
            self.optimizer.step()

            preds = acc_logits.argmax(dim=-1)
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
            hop_x = getattr(data, 'student_x', None)
            logits = self.model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=hop_x)

            if hop_x is not None and hop_x.size(0) == logits.size(0):
                loss_logits = logits.masked_fill(~loss_port_mask(hop_x, data.y, logits.shape[-1]), -1e9)
                acc_logits = logits.masked_fill(~router_port_mask(hop_x, logits.shape[-1]), -1e9)
            else:
                loss_logits = acc_logits = logits

            loss = self.criterion(loss_logits, data.y)

            preds = acc_logits.argmax(dim=-1)
            correct += (preds == data.y).sum().item()
            total_samples += data.y.size(0)
            total_loss += loss.item()

        acc = correct / total_samples if total_samples > 0 else 0.0
        avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
        return avg_loss, acc
