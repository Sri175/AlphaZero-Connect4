import torch
import os
import onnx
from model import ResNet
from game import Connect4Game


def export_model():
    game = Connect4Game()
    model = ResNet(game, num_resBlocks=10, num_hidden=128)

    try:
        model.load_state_dict(torch.load("final_model.pt", map_location="cpu"))
        print("Loaded trained weights!")
    except FileNotFoundError:
        print("No checkpoint found. Exporting random weights.")

    model.eval()
    dummy_input = torch.randn(1, 3, 6, 7, dtype=torch.float32)

    if not os.path.exists("models"):
        os.makedirs("models")

    output_path = "models/best_model.onnx"

    print("Exporting model with Opset 19...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=19,
        input_names=["input"],
        output_names=["policy", "value"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "policy": {0: "batch_size"},
            "value": {0: "batch_size"},
        },
    )

    model_proto = onnx.load(output_path)
    model_proto.ir_version = 9
    onnx.save(model_proto, output_path)

    print(f"Success! Model exported to {output_path} (Opset 19, IR 9)")


if __name__ == "__main__":
    export_model()
