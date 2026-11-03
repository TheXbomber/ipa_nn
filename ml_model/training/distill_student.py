import os
import sys
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
ml_model_dir = os.path.dirname(script_dir)
project_root = os.path.dirname(ml_model_dir)
src_dir = os.path.join(ml_model_dir, "src")

for p in [project_root, ml_model_dir, src_dir, script_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

def distill_epoch(teacher, student, loader, optimizer, temperature, alpha, device, student_in_features=33):
    """
    Runs one epoch of knowledge distillation training for the student MLP.
    """
    import torch
    import torch.nn.functional as F

    teacher.eval()
    student.train()
    
    total_loss = 0.0
    correct = 0
    total_samples = 0
    
    for data in loader:
        if not hasattr(data, 'student_x') or data.student_x.size(0) == 0:
            continue
        data = data.to(device)
        optimizer.zero_grad()
        
        # Get teacher soft predictions
        with torch.no_grad():
            teacher_logits = teacher(data.x, data.edge_index, data.src_idx, data.dst_idx)
            
        # Student forward pass on per-hop IPA features
        student_x_sliced = data.student_x[:, :student_in_features]
        student_logits = student(student_x_sliced)
        
        # Compute Distillation Loss (weighted hard loss for class 8 DROP imbalance)
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction="batchmean"
        ) * (temperature * temperature)
        
        hard_loss = F.cross_entropy(student_logits, data.y)

        # Combine the two loss functions so that the model can learn to use backup ports
        # when the optimal port is not available (by learning from the teacher's soft predictions)
        loss = alpha * soft_loss + (1 - alpha) * hard_loss

        loss.backward()
        optimizer.step()

        preds = student_logits.argmax(dim=-1)
        correct += (preds == data.y).sum().item()
        total_samples += data.y.size(0)
        total_loss += loss.item()

    acc = correct / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
    return avg_loss, acc

def evaluate_student(teacher, student, loader, device, student_in_features=33):
    """
    Evaluates both teacher and student models on the validation set.
    """
    import torch

    teacher.eval()
    student.eval()
    
    student_correct = 0
    teacher_correct = 0
    total_samples = 0
    
    for data in loader:
        if not hasattr(data, 'student_x') or data.student_x.size(0) == 0:
            continue
        data = data.to(device)
        
        teacher_logits = teacher(data.x, data.edge_index, data.src_idx, data.dst_idx)
        teacher_preds = teacher_logits.argmax(dim=-1)
        teacher_correct += (teacher_preds == data.y).sum().item()
        
        student_x_sliced = data.student_x[:, :student_in_features]
        student_logits = student(student_x_sliced)
        student_preds = student_logits.argmax(dim=-1)
        student_correct += (student_preds == data.y).sum().item()
        
        total_samples += data.y.size(0)
        
    student_acc = student_correct / total_samples if total_samples > 0 else 0.0
    teacher_acc = teacher_correct / total_samples if total_samples > 0 else 0.0
    return student_acc, teacher_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distill Knowledge from GCN Teacher to Student MLP.")
    parser.add_argument("--epochs", "-e", type=int, default=500, help="Number of distillation epochs (default: 500).")
    parser.add_argument("--patience", "-p", type=int, default=10, help="Number of epochs without validation accuracy improvement before early stopping (0 to disable, default: 10).")
    parser.add_argument("--dir", "-d", type=str, nargs="+", required=True, help="Space-separated directories or file paths containing dataset files.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for student optimization (default: 1e-3).")
    parser.add_argument("--temperature", "-t", type=float, default=4.0, help="Distillation soft softmax temperature T (default: 4.0).")
    parser.add_argument("--alpha", "-a", type=float, default=0.4, help="Distillation loss weight alpha (soft vs hard) (default: 0.4).")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Student MLP hidden dimension size (default: 128).")
    parser.add_argument("--in-features", type=int, default=42, choices=[21, 25, 33, 42], help="Number of per-hop input features (21=compact, 25=cartesian, 33=full clean, 42=enhanced, default: 42).")
    parser.add_argument("--teacher-model", "--teacher", "-i", type=str, required=True, help="Input path for trained GCN Teacher model checkpoint (.pt).")
    parser.add_argument("--output-model", "--output", "-o", type=str, default=None, help="Output name/path for distilled Student MLP model (.pt). Default: checkpoints/student_router.pt")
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

    try:
        from src.model import GCNRouter, ResGATRouter
        from src.dataset import SatelliteDataset, collate_snapshots
        from src.student_model import MLPRouter
    except ImportError:
        from model import GCNRouter, ResGATRouter
        from dataset import SatelliteDataset, collate_snapshots
        from student_model import MLPRouter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    default_ckpt_dir = os.path.join(project_root, "checkpoints")

    teacher_checkpoint = args.teacher_model
    if not os.path.exists(teacher_checkpoint):
        print(f"Error: Teacher checkpoint '{teacher_checkpoint}' not found.")
        sys.exit(1)

    if args.output_model is None:
        student_ckpt_path = os.path.join(default_ckpt_dir, "student_router.pt")
    else:
        out_path = args.output_model
        if not os.path.isabs(out_path) and os.path.dirname(out_path) == "":
            out_path = os.path.join(default_ckpt_dir, out_path)
        student_ckpt_path = out_path

    os.makedirs(os.path.dirname(os.path.abspath(student_ckpt_path)), exist_ok=True)

    data_dir = args.dir
    print(f"Loading datasets from: {data_dir}")
    full_dataset = SatelliteDataset(data_dir, normalize_scale=args.normalize_scale)
        
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    split_generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=split_generator
    )

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_snapshots)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    print("Initializing Teacher Model...")
    teacher_state = torch.load(teacher_checkpoint, map_location=device)
    is_gat = any('att' in k for k in teacher_state)

    if is_gat:
        in_features = teacher_state['in_proj.weight'].shape[1] if 'in_proj.weight' in teacher_state else 6
        teacher_hidden_dim = teacher_state['in_proj.weight'].shape[0] if 'in_proj.weight' in teacher_state else 256
        num_ports = teacher_state['classifier.3.weight'].shape[0] if 'classifier.3.weight' in teacher_state else 8
        conv_indices = set(int(k.split('.')[1]) for k in teacher_state if k.startswith('convs.') and '.' in k[6:])
        num_layers = len(conv_indices) if conv_indices else 6
        heads = 4
        for att_key in ['convs.0.att', 'convs.0.att_src']:
            if att_key in teacher_state:
                att_tensor = teacher_state[att_key]
                heads = att_tensor.shape[1] if att_tensor.dim() > 1 else att_tensor.shape[0]
                break
        teacher = ResGATRouter(in_features=in_features, hidden_dim=teacher_hidden_dim, heads=heads, num_layers=num_layers, num_ports=num_ports).to(device)
        print(f"Loaded Teacher ResGATRouter checkpoint (in_features={in_features}, hidden_dim={teacher_hidden_dim}, heads={heads}, layers={num_layers}, num_ports={num_ports}).")
    else:
        in_features = teacher_state['in_proj.weight'].shape[1] if 'in_proj.weight' in teacher_state else 6
        teacher_hidden_dim = teacher_state['in_proj.weight'].shape[0] if 'in_proj.weight' in teacher_state else 256
        num_ports = teacher_state['classifier.3.weight'].shape[0] if 'classifier.3.weight' in teacher_state else 8
        conv_indices = set(int(k.split('.')[1]) for k in teacher_state if k.startswith('convs.') and '.' in k[6:])
        num_layers = len(conv_indices) if conv_indices else 6
        teacher = GCNRouter(in_features=in_features, hidden_dim=teacher_hidden_dim, num_layers=num_layers, num_ports=num_ports).to(device)
        print(f"Loaded Teacher GCNRouter checkpoint (in_features={in_features}, hidden_dim={teacher_hidden_dim}, layers={num_layers}, num_ports={num_ports}).")

    teacher.load_state_dict(teacher_state)
    print("Teacher loaded successfully.")

    # Determine student input features from dataset / args
    sample_snap = train_dataset[0]
    avail_features = sample_snap.student_x.shape[1] if hasattr(sample_snap, 'student_x') and sample_snap.student_x.size(0) > 0 else 33
    student_in_features = min(args.in_features, avail_features)

    print(f"Initializing Student MLP (in_features={student_in_features}, hidden_dim={args.hidden_dim}, num_ports={num_ports}, use_norm=True)...")
    student = MLPRouter(in_features=student_in_features, hidden_dim=args.hidden_dim, num_ports=num_ports, use_norm=True).to(device)

    epochs = args.epochs
    temperature = args.temperature
    alpha = args.alpha
    learning_rate = args.lr

    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    print(f"\n--- Starting Knowledge Distillation ({epochs} epochs, patience={args.patience}) ---")
    best_student_acc = 0.0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = distill_epoch(
            teacher=teacher,
            student=student,
            loader=train_loader,
            optimizer=optimizer,
            temperature=temperature,
            alpha=alpha,
            device=device,
            student_in_features=student_in_features
        )
        
        student_val_acc, teacher_val_acc = evaluate_student(
            teacher=teacher,
            student=student,
            loader=val_loader,
            device=device,
            student_in_features=student_in_features
        )
        
        scheduler.step(student_val_acc)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | "
              f"Student Train Acc: {train_acc*100:.2f}% | "
              f"Student Val Acc: {student_val_acc*100:.2f}% | "
              f"Teacher Val Acc: {teacher_val_acc*100:.2f}%")

        if student_val_acc > best_student_acc + 1e-4:
            best_student_acc = student_val_acc
            patience_counter = 0
            torch.save(student.state_dict(), student_ckpt_path)
        else:
            patience_counter += 1
            if args.patience > 0 and patience_counter >= args.patience:
                print(f"\nEarly stopping triggered at epoch {epoch:02d}! No validation accuracy improvement for {args.patience} consecutive epochs.")
                break

    print(f"\nDistillation Complete! Best Student MLP checkpoint saved to '{os.path.abspath(student_ckpt_path)}' (Val Acc: {best_student_acc*100:.2f}%).")
