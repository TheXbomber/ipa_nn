import os
import argparse
import numpy as np
import torch
import onnxruntime as ort
from torch.utils.data import DataLoader
import sys

# Ensure ml_model directory is on pythonpath for src module imports
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

try:
    from src.dataset import SatelliteDataset, collate_snapshots
    from src.student_model import MLPRouter
except ImportError:
    from dataset import SatelliteDataset, collate_snapshots
    from student_model import MLPRouter

def test_onnx_model(onnx_path=None, pytorch_path=None, data_dir="data_fixed", max_degree=8):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_onnx_dir = os.path.join(project_root, "onnx_out")
    default_ckpt_dir = os.path.join(project_root, "checkpoints")

    if onnx_path is None:
        onnx_path = os.path.join(default_onnx_dir, "student_router_quant.onnx")

    if not os.path.exists(onnx_path):
        # Fallback to unquantized model or legacy ml_model directory
        fallback_paths = [
            os.path.join(default_onnx_dir, "student_router.onnx"),
            os.path.join(script_dir, "student_router_quant.onnx"),
            os.path.join(script_dir, "student_router.onnx")
        ]
        found = False
        for f_path in fallback_paths:
            if os.path.exists(f_path):
                onnx_path = f_path
                found = True
                break
        if not found:
            print(f"Error: ONNX model file '{onnx_path}' not found. Run export_onnx.py first.")
            return

    print("=" * 70)
    print(f"       TESTING ONNX ROUTER MODEL WITH ONNX RUNTIME")
    print("=" * 70)
    print(f"ONNX Model File:  {os.path.abspath(onnx_path)}")
    print(f"Dataset Directory: {os.path.abspath(data_dir)}")
    print("=" * 70)

    # 1. Initialize ONNX Runtime Session
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print(f"ONNX Session initialized successfully! Input: '{input_name}', Output: '{output_name}'")

    # 2. Load PyTorch model checkpoint for parity comparison
    pt_checkpoint = pytorch_path if pytorch_path is not None else os.path.join(default_ckpt_dir, "student_router.pt")
    if not os.path.exists(pt_checkpoint):
        legacy_pt = os.path.join(script_dir, "student_router.pt")
        if os.path.exists(legacy_pt):
            pt_checkpoint = legacy_pt

    pytorch_model = None
    if os.path.exists(pt_checkpoint):
        state_dict = torch.load(pt_checkpoint, map_location="cpu")
        hidden_dim = state_dict["fc1.weight"].shape[0] if "fc1.weight" in state_dict else 24
        pytorch_model = MLPRouter(in_features=22, hidden_dim=hidden_dim, num_ports=9)
        pytorch_model.load_state_dict(state_dict)
        pytorch_model.eval()

    # 3. Load Evaluation Dataset
    dataset = SatelliteDataset(data_dir)
    if len(dataset) == 0:
        print(f"Warning: No dataset found in '{data_dir}'. Running single dummy packet test...")
        run_dummy_test(session, input_name)
        return

    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    total_samples = 0
    pytorch_onnx_matches = 0
    ground_truth_matches = 0
    abs_errors = []

    for snap_idx, data in enumerate(loader):
        if not hasattr(data, 'student_x') or data.student_x.size(0) == 0:
            continue

        inputs_np = data.student_x.numpy().astype(np.float32)
        targets_np = data.y.numpy()

        # Run ONNX Runtime Inference
        onnx_outputs = session.run([output_name], {input_name: inputs_np})[0]
        onnx_preds = np.argmax(onnx_outputs, axis=-1)

        total_samples += len(targets_np)
        ground_truth_matches += np.sum(onnx_preds == targets_np)

        if pytorch_model is not None:
            with torch.no_grad():
                pt_logits = pytorch_model(data.student_x).numpy()
                pt_preds = np.argmax(pt_logits, axis=-1)
                pytorch_onnx_matches += np.sum(onnx_preds == pt_preds)
                abs_errors.extend(np.abs(onnx_outputs - pt_logits).flatten())

    onnx_gt_acc = (ground_truth_matches / total_samples) * 100.0 if total_samples > 0 else 0.0

    print("\n" + "-" * 70)
    print("                ONNX INFERENCE VERIFICATION RESULTS")
    print("-" * 70)
    print(f"Total Samples Evaluated:        {total_samples}")
    print(f"ONNX Accuracy vs Ground Truth:  {ground_truth_matches} / {total_samples} ({onnx_gt_acc:.2f}%)")

    if pytorch_model is not None:
        pt_match_acc = (pytorch_onnx_matches / total_samples) * 100.0 if total_samples > 0 else 0.0
        mae = float(np.mean(abs_errors)) if abs_errors else 0.0
        print(f"PyTorch vs ONNX Top-1 Match:    {pytorch_onnx_matches} / {total_samples} ({pt_match_acc:.2f}%)")
        print(f"Mean Logit Absolute Error:      {mae:.5f}")

    print("=" * 70 + "\n")

    # 4. Demonstrate single dummy packet execution
    run_dummy_test(session, input_name)

def run_dummy_test(session, input_name):
    print("--- Single Packet Forwarding Demonstration ---")
    dummy_input = np.array([[
        1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.111,
        0.900,
        0.1, 0.2, 0.3, 1.0, 0.0, 0.1,
        0.5, 0.6, 0.7, 1.0, 3.0, 0.2
    ]], dtype=np.float32)

    output = session.run(None, {input_name: dummy_input})[0][0]
    predicted_port = int(np.argmax(output))

    print(f"Input IPA Header Shape: {dummy_input.shape}")
    print(f"ONNX Output Logits:     {output.round(3)}")
    if predicted_port < 8:
        print(f"Routing Decision:       FORWARD packet out interface Port {predicted_port}")
    else:
        print(f"Routing Decision:       EXPLICIT DROP (No route available)")
    print("-" * 70 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test exported ONNX IPA router model.")
    parser.add_argument("--onnx", "-ox", type=str, default=None, help="Path to input ONNX model file (.onnx).")
    parser.add_argument("--pytorch-model", "-m", type=str, default=None, help="Path to PyTorch Student model checkpoint (.pt) for parity check.")
    parser.add_argument("--dir", "-d", type=str, default=None, help="Directory containing dataset files.")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    data_dir = args.dir if args.dir is not None else os.path.join(project_root, "data")

    test_onnx_model(onnx_path=args.onnx, pytorch_path=args.pytorch_model, data_dir=data_dir)
