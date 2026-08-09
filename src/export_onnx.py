import torch
import os
import sys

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

if __name__ == "__main__":
    # 1. Load Student model
    model_checkpoint = "student_router.pt"
    if not os.path.exists(model_checkpoint):
        print(f"Error: checkpoint '{model_checkpoint}' not found.")
        print("Please train the student model first by running:")
        print("    python src/distill.py")
        sys.exit(1)

    print("Initializing Student MLP...")
    model = MLPRouter(in_features=12, hidden_dim=64, num_ports=8)
    model.load_state_dict(torch.load(model_checkpoint, map_location="cpu"))
    model.eval()

    # 2. Export to ONNX format
    dummy_input = torch.randn(1, 12, dtype=torch.float32)
    onnx_filename = "student_router.onnx"
    
    print(f"Exporting PyTorch model to {onnx_filename}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_filename,
        export_params=True,        # Store the trained parameter weights inside the model
        opset_version=11,          # ONNX opset version
        do_constant_folding=True,  # Run constant folding optimization
        input_names=['input'],     # Define input tensor names
        output_names=['output'],   # Define output tensor names
        dynamic_axes={
            'input': {0: 'batch_size'},   # Allow dynamic batch sizes
            'output': {0: 'batch_size'}
        }
    )
    print("ONNX export complete.")

    # 3. Dynamic Quantization (FP32 -> INT8)
    if ORT_AVAILABLE:
        quant_filename = "student_router_quant.onnx"
        print(f"\nQuantizing ONNX model to {quant_filename}...")
        
        quantize_dynamic(
            model_input=onnx_filename,
            model_output=quant_filename,
            weight_type=QuantType.QInt8
        )
        print("ONNX dynamic quantization complete.")
        
        # Verify the quantized model using an ONNX Runtime inference session
        print("\nVerifying quantized model with ONNX Runtime...")
        import numpy as np
        
        session = onnxruntime.InferenceSession(quant_filename)
        
        # Get input/output metadata
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        
        print(f"  Input Name: {input_meta.name}")
        print(f"  Input Shape: {input_meta.shape}")
        print(f"  Output Name: {output_meta.name}")
        print(f"  Output Shape: {output_meta.shape}")
        
        # Perform test inference
        test_input = np.random.randn(1, 12).astype(np.float32)
        outputs = session.run([output_meta.name], {input_meta.name: test_input})
        
        print(f"  Test inputs: {test_input}")
        print(f"  Test logits: {outputs[0]}")
        print("Quantized ONNX model verified successfully!")
    else:
        print("\n[WARNING] 'onnxruntime' is not installed, so INT8 quantization could not be completed.")
        print("Please install it using 'pip install onnxruntime' and run this script again to quantize.")
