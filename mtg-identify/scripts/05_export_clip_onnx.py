"""
Export the CLIP ViT-B/32 visual encoder to ONNX and optionally quantize to INT8.
Requires the 'finetune' optional dependency group:
    pip install -e ".[finetune]"

Usage:
    python scripts/05_export_clip_onnx.py [--no-quantize]
"""
import argparse
import sys
from pathlib import Path

DATA_DIR = Path("data")
MODELS_DIR = DATA_DIR / "models"


def main(quantize: bool):
    try:
        import torch
        from transformers import CLIPModel
        from optimum.onnxruntime import ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
    except ImportError:
        print("Install finetune extras: pip install -e '.[finetune]'", file=sys.stderr)
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = MODELS_DIR / "clip_vit_b32_visual_fp32.onnx"
    final_path = MODELS_DIR / "clip_vit_b32_visual.onnx"

    print("Loading CLIP ViT-B/32 from HuggingFace...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    vision = model.vision_model
    proj = model.visual_projection

    class VisionWithProjection(torch.nn.Module):
        def __init__(self, vision_model, visual_projection):
            super().__init__()
            self.vision_model = vision_model
            self.visual_projection = visual_projection

        def forward(self, pixel_values):
            outputs = self.vision_model(pixel_values=pixel_values)
            pooled = outputs.pooler_output
            projected = self.visual_projection(pooled)
            return projected

    wrapped = VisionWithProjection(vision, proj)
    wrapped.eval()

    dummy = torch.zeros(1, 3, 224, 224)
    print(f"Exporting to {fp32_path}...")
    torch.onnx.export(
        wrapped,
        (dummy,),
        str(fp32_path),
        input_names=["pixel_values"],
        output_names=["pooler_output"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "pooler_output": {0: "batch_size"}},
        opset_version=17,
    )
    print("FP32 export complete")

    if quantize:
        print("Applying dynamic INT8 quantization (MatMul/GEMM ops)...")
        quantizer = ORTQuantizer.from_pretrained(str(fp32_path))
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=str(MODELS_DIR), quantization_config=qconfig)
        # optimum saves to model_quantized.onnx — rename to our expected path
        quantized = MODELS_DIR / "model_quantized.onnx"
        if quantized.exists():
            quantized.rename(final_path)
            print(f"INT8 model saved to {final_path}")
        else:
            fp32_path.rename(final_path)
            print("Quantization produced unexpected output; using FP32 model")
    else:
        fp32_path.rename(final_path)
        print(f"FP32 model saved to {final_path}")

    print("Done. Run scripts/04_build_faiss_index.py next.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 quantization")
    args = parser.parse_args()
    main(quantize=not args.no_quantize)
