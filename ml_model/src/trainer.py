import torch

def valid_port_mask(student_x: torch.Tensor, y: torch.Tensor, num_ports: int = 8) -> torch.Tensor:
    """Boolean [N, num_ports] mask: True where a port is usable (link up, non-crankback ingress)."""
    if_states = student_x[:, :num_ports]
    valid = if_states != 0
    ingress_norm = student_x[:, num_ports]
    ingress_idx = (ingress_norm * (num_ports + 1)).round().long() - 1
    rows = torch.arange(student_x.size(0), device=student_x.device)
    ok = (ingress_idx >= 0) & (ingress_idx < num_ports) & (valid.sum(dim=-1) > 1)
    valid[rows[ok], ingress_idx[ok]] = False
    valid[rows, y] = True
    return valid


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
                valid = valid_port_mask(hop_x, data.y, logits.shape[-1])
                logits = logits.masked_fill(~valid, -1e9)

            loss = self.criterion(logits, data.y)
            loss.backward()
            self.optimizer.step()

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
            hop_x = getattr(data, 'student_x', None)
            logits = self.model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=hop_x)

            if hop_x is not None and hop_x.size(0) == logits.size(0):
                valid = valid_port_mask(hop_x, data.y, logits.shape[-1])
                logits = logits.masked_fill(~valid, -1e9)

            loss = self.criterion(logits, data.y)

            preds = logits.argmax(dim=-1)
            correct += (preds == data.y).sum().item()
            total_samples += data.y.size(0)
            total_loss += loss.item()

        acc = correct / total_samples if total_samples > 0 else 0.0
        avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
        return avg_loss, acc
