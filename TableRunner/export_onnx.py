from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch

IMG_SIZE = 256
WEIGHTS_PATH = Path("best_tabletop_model.pt")
ONNX_PATH = Path("tabletop_binary.onnx")

model = smp.Unet(
    encoder_name="mobilenet_v2",
    encoder_weights=None,  # Weights come from best_tabletop_model.pt
    in_channels=3,
    classes=1,
)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
model.cpu().eval()

dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy_input,
    str(ONNX_PATH),
    input_names=["input"],
    output_names=["logits"],
    opset_version=17,
    do_constant_folding=True,
)

onnx.checker.check_model(onnx.load(str(ONNX_PATH)))
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
out = sess.run(None, {"input": np.zeros((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)})[0]
print(f"Exported {ONNX_PATH} successfully | Output shape: {out.shape}")
