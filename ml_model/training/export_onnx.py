import os
import sys

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export and Quantize Student MLP Model to ONNX.")
    parser.add_argument("--input-model", "-i", type=str, required=True, help="Input path for PyTorch Student model checkpoint (.pt).")
    parser.add_argument("--output-onnx", "-ox", type=str, default=None, help="Output path for exported unquantized ONNX model (.onnx). Default: input checkpoint path with a .onnx extension.")
    parser.add_argument("--output-quant", "-oq", type=str, default=None, help="Output path for quantized ONNX model (.onnx). Default: the unquantized output path with a _quant suffix.")
    args = parser.parse_args()

    import torch

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_model_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(ml_model_dir)
    src_dir = os.path.join(ml_model_dir, "src")

    for p in [project_root, ml_model_dir, src_dir, script_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from src.student_model import MLPRouter
    except ImportError:
        from student_model import MLPRouter

    try:
        import onnxruntime
        from onnxruntime.quantization import quantize_dynamic, QuantType
        ORT_AVAILABLE = True
    except ImportError:
        ORT_AVAILABLE = False

    default_ckpt_dir = os.path.join(project_root, "checkpoints")
    default_onnx_dir = os.path.join(project_root, "onnx_out")

    model_checkpoint = args.input_model
    if not os.path.exists(model_checkpoint):
        print(f"Error: Model checkpoint '{model_checkpoint}' not found.")
        sys.exit(1)

    model_state = torch.load(model_checkpoint, map_location="cpu")
    if "fc1.weight" in model_state:
        auto_hidden_dim = model_state["fc1.weight"].shape[0]
        auto_in_features = model_state["fc1.weight"].shape[1]
    else:
        auto_hidden_dim = 256
        auto_in_features = 42

    if "fc3.weight" in model_state:
        auto_num_ports = model_state["fc3.weight"].shape[0]
    else:
        auto_num_ports = 8

    has_norm = "norm.weight" in model_state
    print(f"Initializing Student MLP (auto-detected in_features={auto_in_features}, hidden_dim={auto_hidden_dim}, num_ports={auto_num_ports}, use_norm={has_norm})...")
    model = MLPRouter(in_features=auto_in_features, hidden_dim=auto_hidden_dim, num_ports=auto_num_ports, use_norm=has_norm)
    model.load_state_dict(model_state)
    model.eval()

    # Calculate parameter count and IPA Header Footprint
    total_params = sum(p.numel() for p in model.parameters())
    fixed_header_bytes = 106  # From IPA paper
    weights_8bit_bytes = total_params
    weights_6bit_bytes = int(total_params * 6 / 8)  # If we later use 6-bit serialization
    
    total_header_8bit = fixed_header_bytes + weights_8bit_bytes
    total_header_6bit = fixed_header_bytes + weights_6bit_bytes

    print("\n" + "="*60)
    print("        IPA PACKET HEADER OVERHEAD ANALYSIS")
    print("="*60)
    print(f"Total Student Model Parameters:     {total_params}")
    print(f"Fixed IPA Metadata Header Size:     {fixed_header_bytes} bytes")
    print(f"Serialized Weights Footprint (8-bit): {weights_8bit_bytes} bytes")
    print(f"Serialized Weights Footprint (6-bit): {weights_6bit_bytes} bytes")
    print(f"Total IPA Header Size (8-bit):      {total_header_8bit} bytes ({total_header_8bit/1500*100:.1f}% of 1500B MTU)")
    print(f"Total IPA Header Size (6-bit):      {total_header_6bit} bytes ({total_header_6bit/1500*100:.1f}% of 1500B MTU)")
    print("="*60 + "\n")

    # Export to ONNX format
    dummy_input = torch.randn(1, auto_in_features, dtype=torch.float32)
    if args.output_onnx is None:
        # Mirror the checkpoint path/name: checkpoints/st_x.pt -> checkpoints/st_x.onnx
        onnx_filename = os.path.splitext(model_checkpoint)[0] + ".onnx"
    else:
        out_path = args.output_onnx
        if not os.path.isabs(out_path) and os.path.dirname(out_path) == "":
            out_path = os.path.join(default_onnx_dir, out_path)
        onnx_filename = out_path

    os.makedirs(os.path.dirname(os.path.abspath(onnx_filename)), exist_ok=True)
    
    print(f"Exporting PyTorch model to {onnx_filename}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_filename,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        dynamo=False
    )
    print("ONNX export complete.")

    # Dynamic Quantization (FP32 -> INT8) => Shrinks the model to a quarter of its size
    if ORT_AVAILABLE:
        if args.output_quant is not None:
            out_q = args.output_quant
            if not os.path.isabs(out_q) and os.path.dirname(out_q) == "":
                out_q = os.path.join(default_onnx_dir, out_q)
            quant_filename = out_q
        else:
            base, ext = os.path.splitext(onnx_filename)
            quant_filename = f"{base}_quant{ext}"

        os.makedirs(os.path.dirname(os.path.abspath(quant_filename)), exist_ok=True)
        print(f"\nQuantizing ONNX model to {quant_filename}...")
        
        quantize_dynamic(
            model_input=onnx_filename,
            model_output=quant_filename,
            weight_type=QuantType.QInt8
        )
        print("ONNX dynamic quantization complete.")
        
        session = onnxruntime.InferenceSession(quant_filename)
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        
        print(f"  Input Name: {input_meta.name}")
        print(f"  Input Shape: {input_meta.shape}")
        print(f"  Output Name: {output_meta.name}")
        print(f"  Output Shape: {output_meta.shape}")
        
        import numpy as np
        test_input = np.random.randn(1, auto_in_features).astype(np.float32)
        outputs = session.run([output_meta.name], {input_meta.name: test_input})
        
        print(f"  Test logits: {outputs[0]}")
        print("Quantized ONNX model verified successfully!")
    else:
        print("\n[WARNING] 'onnxruntime' is not installed.")
