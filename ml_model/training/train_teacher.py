import os
import sys
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GNN Router Teacher Model (GATv2 / GCN).")
    parser.add_argument("--epochs", "-e", type=int, default=500, help="Number of training epochs (default: 500).")
    parser.add_argument("--patience", "-p", type=int, default=10, help="Number of epochs without validation accuracy improvement before early stopping (0 to disable, default: 10).")
    parser.add_argument("--dir", "-d", type=str, nargs="+", required=True, help="Space-separated directories or file paths containing dataset files.")
    parser.add_argument("--model-type", type=str, default="gcn", choices=["gat", "gcn"], help="Teacher model architecture: 'gat' (ResGATRouter) or 'gcn' (GCNRouter). Default: gcn.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument("--hidden-dim", type=int, default=256, help="GNN hidden dimension size (default: 256).")
    parser.add_argument("--heads", type=int, default=4, help="Number of GATv2 attention heads (default: 4).")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of GNN layers (default: 6).")
    parser.add_argument("--loss-weighting", type=str, default="none", choices=["none", "legacy"], help="Cross-entropy weighting: 'none' for plain CE, 'legacy' for the original [2,2,2,2,1,1,1,1] per-port weights (default: none).")
    parser.add_argument("--output-model", "--output", "-o", type=str, default=None, help="Output name/path for trained Teacher model (.pt). Default: checkpoints/teacher_gatv2.pt")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for the 80/20 train/validation split, model initialization and DataLoader shuffling. Use the same seed in the evaluation script so its validation split is the held-out 20%% from training (default: None, unseeded).")
    parser.add_argument("--normalize-scale", action="store_true", help="Use scale-invariant normalized features (default: False, uses legacy scale).")
    args = parser.parse_args()

    import random
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        print(f"Using random seed: {args.seed}", flush=True)
    else:
        print("Warning: no --seed provided; the 80/20 split, model initialization and DataLoader shuffling are unseeded.", flush=True)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_model_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(ml_model_dir)
    src_dir = os.path.join(ml_model_dir, "src")

    for p in [project_root, ml_model_dir, src_dir, script_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from src.model import GCNRouter, ResGATRouter
        from src.dataset import SatelliteDataset, collate_snapshots
        from src.trainer import GCNTrainer
    except ImportError:
        from model import GCNRouter, ResGATRouter
        from dataset import SatelliteDataset, collate_snapshots
        from trainer import GCNTrainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    default_ckpt_dir = os.path.join(project_root, "checkpoints")
    
    if args.output_model is None:
        default_name = f"teacher_gatv2_{args.hidden_dim}h.pt" if args.model_type == "gat" else f"gcn_router_teacher_{args.hidden_dim}h.pt"
        output_ckpt_path = os.path.join(default_ckpt_dir, default_name)
    else:
        out_path = args.output_model
        if not os.path.isabs(out_path) and os.path.dirname(out_path) == "":
            out_path = os.path.join(default_ckpt_dir, out_path)
        output_ckpt_path = out_path

    os.makedirs(os.path.dirname(os.path.abspath(output_ckpt_path)), exist_ok=True)
    data_dir = args.dir

    print(f"Loading dataset from: {data_dir}")
    full_dataset = SatelliteDataset(data_dir, normalize_scale=args.normalize_scale)
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    split_generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=split_generator
    )

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_snapshots)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    # Initialize Hyperparameters & Models (num_ports=8 for 8 interfaces, no DROP class)
    if args.model_type == "gat":
        model = ResGATRouter(in_features=6, hidden_dim=args.hidden_dim, heads=args.heads, num_layers=args.num_layers, num_ports=8).to(device)
        print(f"Initialized ResGATRouter Teacher Model ({args.num_layers} GATv2 layers, {args.heads} heads, hidden_dim={args.hidden_dim}).")
    else:
        model = GCNRouter(in_features=6, hidden_dim=args.hidden_dim, num_layers=args.num_layers, num_ports=8).to(device)
        print(f"Initialized GCNRouter Teacher Model ({args.num_layers} GCN layers, hidden_dim={args.hidden_dim}).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.loss_weighting == "legacy":
        class_weights = torch.tensor([2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0], device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Using legacy per-port class weights: [2, 2, 2, 2, 1, 1, 1, 1]", flush=True)
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using unweighted cross-entropy loss.", flush=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    trainer = GCNTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device
    )

    epochs = args.epochs
    best_val_acc = 0.0
    patience_counter = 0

    print(f"\n--- Starting Model Training ({epochs} epochs, patience={args.patience}) ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = trainer.train_epoch(train_loader)
        val_loss, val_acc = trainer.evaluate(val_loader)

        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), output_ckpt_path)
        else:
            patience_counter += 1
            if args.patience > 0 and patience_counter >= args.patience:
                print(f"\nEarly stopping triggered at epoch {epoch:02d}! No validation accuracy improvement for {args.patience} consecutive epochs.")
                break

    print(f"\nTraining Complete! Best GCN Teacher checkpoint saved to '{os.path.abspath(output_ckpt_path)}' (Val Acc: {best_val_acc*100:.2f}%).")