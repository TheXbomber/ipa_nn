import os
import numpy as np
import torch
import torch.nn as nn

class ONNXRouterWrapper(nn.Module):
    """
    Wraps an ONNX model session to expose the exact same interface as PyTorch MLPRouter
    for verify_routing, eval_all, and interactive simulator.
    """
    def __init__(self, onnx_path: str, num_threads: int = None):
        super().__init__()
        import onnxruntime as ort
        self.onnx_path = onnx_path
        if num_threads:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(num_threads)
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
        else:
            self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Determine in_features and num_ports from ONNX metadata
        in_shape = self.session.get_inputs()[0].shape
        self.in_features = in_shape[1] if (len(in_shape) > 1 and isinstance(in_shape[1], int)) else 42

        out_shape = self.session.get_outputs()[0].shape
        self.num_ports = out_shape[1] if (len(out_shape) > 1 and isinstance(out_shape[1], int)) else 8

        # Mock fc1 so getattr(model, 'fc1', None) works in verify_routing
        class MockFC1:
            def __init__(self, in_features):
                self.in_features = in_features
        self.fc1 = MockFC1(self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy().astype(np.float32)
            device = x.device
        elif isinstance(x, np.ndarray):
            x_np = x.astype(np.float32)
            device = torch.device('cpu')
        else:
            x_np = np.array(x, dtype=np.float32)
            device = torch.device('cpu')

        # Slice to in_features if input has more features (e.g. 42 vs 33)
        if x_np.ndim == 2:
            if x_np.shape[1] > self.in_features:
                x_np = x_np[:, :self.in_features]
        elif x_np.ndim == 1:
            if len(x_np) > self.in_features:
                x_np = x_np[:self.in_features]
            x_np = np.expand_dims(x_np, axis=0)

        outputs = self.session.run([self.output_name], {self.input_name: x_np})[0]
        return torch.from_numpy(outputs).to(device)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def eval(self):
        return self

    def to(self, device):
        return self
