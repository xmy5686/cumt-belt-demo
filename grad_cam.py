import argparse
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

from prompt_resnet18 import build_prompt_resnet18


matplotlib.use("Agg")

TEST_IMAGE_PATH = "./dummy_CUMT-BelT/test/Anchor_test/大块测试集_100400_0229.jpg"
BASELINE_WEIGHTS = "./outputs/best_model.pth"
PROPOSED_WEIGHTS = "./outputs/seed_42/best_model.pth"
TARGET_CLASS_IDX = 2
OUTPUT_PATH = "grad_cam_comparison.png"

device = torch.device("cpu")


class LogitsOnlyModel(nn.Module):
    """Grad-CAM expects a tensor output; PromptResNet18 returns (logits, features)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(x)
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Baseline vs Proposed Grad-CAM comparison.")
    parser.add_argument("--image", default=TEST_IMAGE_PATH, help="Test image path.")
    parser.add_argument("--baseline-weights", default=BASELINE_WEIGHTS, help="Baseline checkpoint path.")
    parser.add_argument("--proposed-weights", default=PROPOSED_WEIGHTS, help="Proposed checkpoint path.")
    parser.add_argument("--target-class", type=int, default=TARGET_CLASS_IDX, help="Target class index.")
    parser.add_argument("--output", default=OUTPUT_PATH, help="Output comparison figure path.")
    return parser.parse_args()


def load_image(img_path: str) -> tuple[np.ndarray, torch.Tensor]:
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    rgb_img = Image.open(img_path).convert("RGB")
    rgb_img_resized = rgb_img.resize((224, 224))
    rgb_img_float = np.float32(rgb_img_resized) / 255.0

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    input_tensor = transform(rgb_img).unsqueeze(0)
    return rgb_img_float, input_tensor


def load_model(weight_path: str) -> nn.Module:
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Checkpoint not found: {weight_path}")

    model = build_prompt_resnet18(num_classes=3, pretrained=False)
    checkpoint = torch.load(weight_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_target_layers(model: nn.Module) -> list[nn.Module]:
    # backbone = [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]
    return [model.backbone[-1][-1]]


def generate_heatmap(model: nn.Module, input_tensor: torch.Tensor, rgb_img_float: np.ndarray, target_class: int) -> np.ndarray:
    logits_model = LogitsOnlyModel(model)
    targets = [ClassifierOutputTarget(target_class)]
    with GradCAM(model=logits_model, target_layers=get_target_layers(model)) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    return show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)


def main() -> None:
    args = parse_args()
    print(f"Image: {args.image}")
    print(f"Baseline weights: {args.baseline_weights}")
    print(f"Proposed weights: {args.proposed_weights}")

    rgb_bg, tensor_img = load_image(args.image)

    baseline_model = load_model(args.baseline_weights)
    baseline_cam = generate_heatmap(baseline_model, tensor_img, rgb_bg, args.target_class)

    proposed_model = load_model(args.proposed_weights)
    proposed_cam = generate_heatmap(proposed_model, tensor_img, rgb_bg, args.target_class)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)
    axes[0].imshow(rgb_bg)
    axes[0].set_title("Original Image\n(Difficult Anchor Sample)", fontweight="bold", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(baseline_cam)
    axes[1].set_title("Baseline\n(5-Shot CE)", fontweight="bold", fontsize=14, color="#003049")
    axes[1].axis("off")

    axes[2].imshow(proposed_cam)
    axes[2].set_title("Proposed\n(Robust Decoupling Loss)", fontweight="bold", fontsize=14, color="#d62828")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
