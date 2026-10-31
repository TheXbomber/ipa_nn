import os
import sys
import numpy as np

def test_onnx_model(onnx_path, pytorch_path=None, data_dir="data", max_degree=8, normalize_scale=False):

    import torch
    import onnxruntime as ort
    from torch.utils.data import DataLoader

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_model_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(ml_model_dir)
    src_dir = os.path.join(ml_model_dir, "src")

    for p in [project_root, ml_model_dir, src_dir, script_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from src.dataset import SatelliteDataset, collate_snapshots
        from src.student_model import MLPRouter
    except ImportError:
        from dataset import SatelliteDataset, collate_snapshots
        from student_model import MLPRouter

    if not os.path.exists(onnx_path):
        print(f"Error: ONNX model file '{onnx_path}' not found.")
        return

    print("=" * 70)
    print(f"       TESTING ONNX ROUTER MODEL WITH ONNX RUNTIME")
    print("=" * 70)
    print(f"ONNX Model File:  {os.path.abspath(onnx_path)}")
    print(f"Dataset Directory: {os.path.abspath(data_dir)}")
    print("=" * 70)

    # Initialize ONNX Runtime Session
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print(f"ONNX Session initialized successfully! Input: '{input_name}', Output: '{output_name}'")

    # Load PyTorch model checkpoint for parity comparison (if provided)
    pytorch_model = None
    if pytorch_path is not None and os.path.exists(pytorch_path):
        state_dict = torch.load(pytorch_path, map_location="cpu")
        hidden_dim = state_dict["fc1.weight"].shape[0] if "fc1.weight" in state_dict else 256
        in_features = state_dict["fc1.weight"].shape[1] if "fc1.weight" in state_dict else 42
        num_ports = state_dict["fc3.weight"].shape[0] if "fc3.weight" in state_dict else 8
        has_norm = "norm.weight" in state_dict
        pytorch_model = MLPRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports, use_norm=has_norm)
        pytorch_model.load_state_dict(state_dict)
        pytorch_model.eval()

    # Load Evaluation Dataset
    target_data_path = data_dir
    if os.path.isdir(data_dir):
        import glob
        topo_patterns = [
            os.path.join(data_dir, "*topology*.jsonl"),
            os.path.join(data_dir, "topology_*.jsonl")
        ]
        topo_files = []
        for pattern in topo_patterns:
            topo_files.extend(glob.glob(pattern))
        topo_files = sorted(list(set(topo_files)))
        if topo_files:
            target_data_path = topo_files[0]
            print(f"⚡ Fast ONNX verification mode: Loading single snapshot file '{os.path.basename(target_data_path)}' (from {len(topo_files)} available in '{data_dir}')...")

    dataset = SatelliteDataset(target_data_path, normalize_scale=normalize_scale)
    if len(dataset) == 0:
        print(f"Warning: No dataset found in '{target_data_path}'. Running single dummy packet test...")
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

        in_feat = session.get_inputs()[0].shape[1] if isinstance(session.get_inputs()[0].shape[1], int) else data.student_x.size(1)
        inputs_np = data.student_x[:, :in_feat].numpy().astype(np.float32)
        targets_np = data.y.numpy()

        # Run ONNX Runtime Inference
        onnx_outputs = session.run([output_name], {input_name: inputs_np})[0]
        onnx_preds = np.argmax(onnx_outputs, axis=-1)

        total_samples += len(targets_np)
        ground_truth_matches += np.sum(onnx_preds == targets_np)

        if pytorch_model is not None:
            with torch.no_grad():
                pt_logits = pytorch_model(data.student_x[:, :in_feat]).numpy()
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

    # Demonstrate single dummy packet execution
    run_dummy_test(session, input_name, in_features=dataset[0].student_x.size(1))

def run_dummy_test(session, input_name, in_features=None):
    print("--- Single Packet Forwarding Demonstration ---")
    shape_dim = session.get_inputs()[0].shape[1]
    in_dim = shape_dim if isinstance(shape_dim, int) else (in_features or 42)
    dummy_input = np.random.randn(1, in_dim).astype(np.float32)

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
    import argparse
    parser = argparse.ArgumentParser(description="Test exported ONNX IPA router model.")
    parser.add_argument("--onnx-model", "-ox", type=str, required=True, help="Path to input ONNX model file (.onnx).")
    parser.add_argument("--pytorch-model", "-m", type=str, default=None, help="Path to PyTorch Student model checkpoint (.pt) for parity check.")
    parser.add_argument("--dir", "-d", type=str, required=True, help="Directory containing dataset files.")
    parser.add_argument("--normalize-scale", action="store_true", help="Use scale-invariant normalized features (must match training).")
    args = parser.parse_args()

    test_onnx_model(
        onnx_path=args.onnx_model,
        pytorch_path=args.pytorch_model,
        data_dir=args.dir,
        normalize_scale=args.normalize_scale,
    )
