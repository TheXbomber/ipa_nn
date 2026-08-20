import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
import sys

try:
    from src.model import GCNRouter
    from src.dataset import SatelliteDataset, collate_snapshots
    from src.student_model import MLPRouter
except ImportError:
    from model import GCNRouter
    from dataset import SatelliteDataset, collate_snapshots
    from student_model import MLPRouter

def distill_epoch(teacher, student, loader, optimizer, temperature, alpha, device):
    """
    Runs one epoch of knowledge distillation training for the student MLP.
    """
    teacher.eval()
    student.train()
    
    total_loss = 0.0
    correct = 0
    total_samples = 0
    
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        
        # 1. Get teacher soft predictions (no gradient calculation)
        with torch.no_grad():
            teacher_logits = teacher(data.x, data.edge_index, data.src_idx, data.dst_idx)
            
        # 2. Extract raw source and destination node features for student input
        x_src = data.x[data.src_idx]
        x_dst = data.x[data.dst_idx]
        student_input = torch.cat([x_src, x_dst], dim=-1)
        
        # 3. Student forward pass
        student_logits = student(student_input)
        
        # 4. Compute Distillation Loss
        # Soft loss: KL divergence of softened probability distributions
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction="batchmean"
        ) * (temperature * temperature)
        
        # Hard loss: Cross entropy against ground truth labels
        hard_loss = F.cross_entropy(student_logits, data.y)
        
        # Combined loss
        loss = alpha * soft_loss + (1 - alpha) * hard_loss
        
        # 5. Backpropagation
        loss.backward()
        optimizer.step()
        
        # Metric tracking
        preds = student_logits.argmax(dim=-1)
        correct += (preds == data.y).sum().item()
        total_samples += data.y.size(0)
        total_loss += loss.item()
        
    acc = correct / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
    return avg_loss, acc

@torch.no_grad()
def evaluate_student(teacher, student, loader, device):
    """
    Evaluates both teacher and student models on the validation set.
    """
    teacher.eval()
    student.eval()
    
    student_correct = 0
    teacher_correct = 0
    total_samples = 0
    
    for data in loader:
        data = data.to(device)
        
        # Teacher accuracy
        teacher_logits = teacher(data.x, data.edge_index, data.src_idx, data.dst_idx)
        teacher_preds = teacher_logits.argmax(dim=-1)
        teacher_correct += (teacher_preds == data.y).sum().item()
        
        # Student accuracy
        x_src = data.x[data.src_idx]
        x_dst = data.x[data.dst_idx]
        student_input = torch.cat([x_src, x_dst], dim=-1)
        
        student_logits = student(student_input)
        student_preds = student_logits.argmax(dim=-1)
        student_correct += (student_preds == data.y).sum().item()
        
        total_samples += data.y.size(0)
        
    student_acc = student_correct / total_samples if total_samples > 0 else 0.0
    teacher_acc = teacher_correct / total_samples if total_samples > 0 else 0.0
    return student_acc, teacher_acc

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Verify that teacher model exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    teacher_checkpoint = "gcn_router_teacher.pt"
    if not os.path.exists(teacher_checkpoint):
        teacher_checkpoint = os.path.join(script_dir, "gcn_router_teacher.pt")
        if not os.path.exists(teacher_checkpoint):
            print("Error: 'gcn_router_teacher.pt' not found. Please train the teacher GCN model first by running:")
            print("    python src/main.py")
            sys.exit(1)

    # 1. Load Dataset
    print("Loading datasets...")
    data_dir = os.path.join(os.path.dirname(script_dir), "data")
    if not os.path.exists(data_dir):
        data_dir = os.path.join(script_dir, "data")
        if not os.path.exists(data_dir):
            data_dir = "../data"  # fallback
    try:
        full_dataset = SatelliteDataset(data_dir)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure 'topology_dataset.jsonl' and 'routing_dataset.jsonl' are present in the root directory.")
        sys.exit(1)
        
    # Time-based split (80% Train, 20% Validation)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_snapshots)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    # 2. Instantiate and load pre-trained GCN Teacher
    print("Initializing GCN Teacher...")
    teacher = GCNRouter(in_features=6, hidden_dim=64, num_ports=8).to(device)
    teacher.load_state_dict(torch.load(teacher_checkpoint, map_location=device))
    print("Teacher loaded successfully.")

    # 3. Instantiate Student MLP
    print("Initializing Student MLP...")
    student = MLPRouter(in_features=12, hidden_dim=8, num_ports=8).to(device)

    # 4. Hyperparameters
    epochs = 40
    temperature = 3.0
    alpha = 0.7  # Weighing parameter for soft distillation targets
    learning_rate = 1e-3

    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    print("\n--- Starting Knowledge Distillation ---")
    best_student_acc = 0.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = distill_epoch(
            teacher=teacher,
            student=student,
            loader=train_loader,
            optimizer=optimizer,
            temperature=temperature,
            alpha=alpha,
            device=device
        )
        
        student_val_acc, teacher_val_acc = evaluate_student(
            teacher=teacher,
            student=student,
            loader=val_loader,
            device=device
        )
        
        scheduler.step(student_val_acc)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | "
              f"Student Train Acc: {train_acc*100:.2f}% | "
              f"Student Val Acc: {student_val_acc*100:.2f}% | "
              f"Teacher Val Acc: {teacher_val_acc*100:.2f}%")

        # Save Best Student Checkpoint
        if student_val_acc > best_student_acc:
            best_student_acc = student_val_acc
            torch.save(student.state_dict(), "student_router.pt")

    print(f"\nDistillation Complete! Best Student MLP checkpoint saved to 'student_router.pt' (Val Acc: {best_student_acc*100:.2f}%).")
