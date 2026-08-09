import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from src.model import GCNRouter
    from src.dataset import SatelliteDataset, collate_snapshots
    from src.trainer import GCNTrainer
except ImportError:
    from model import GCNRouter
    from dataset import SatelliteDataset, collate_snapshots
    from trainer import GCNTrainer

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    full_dataset = SatelliteDataset("topology_dataset.jsonl", "routing_dataset.jsonl")
    
    # Time-based split (80% Train, 20% Validation)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_snapshots)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    # Initialize Hyperparameters & Models
    model = GCNRouter(in_features=6, hidden_dim=64, num_ports=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Instantiate Trainer
    trainer = GCNTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device
    )

    epochs = 30
    best_val_loss = float('inf')

    print("\n--- Starting Model Training ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = trainer.train_epoch(train_loader)
        val_loss, val_acc = trainer.evaluate(val_loader)

        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        # Save Best Model Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "gcn_router_teacher.pt")

    print("\nTraining Complete! Best GCN Teacher checkpoint saved to 'gcn_router_teacher.pt'.")