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

from model import PromptDrivenResNet18


matplotlib.use("Agg")

TEST_IMAGE_PATHS = [
    "./dummy_CUMT-BelT/test/Gangue_test/锚杆测试集_000345_0652.jpg",
]
BASELINE_WEIGHTS = "./outputs/baseline_seed_42/best_model.pth"
PROPOSED_WEIGHTS = "./outputs/proposed_seed_42/best_model.pth"
TARGET_CLASS_IDX = 1
OUTPUT_PATH = "grad_cam_comparison.png"
CAM_PERCENTILE = 99.0
CAM_GAMMA = 0.45
IMAGE_WEIGHT = 0.35
HEATMAP_WEIGHT = 0.65

device = torch.device("cpu")


class LogitsOnlyModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        if isinstance(output, tuple):
            return output[0]
        return output


def load_image(img_path: str) -> tuple[np.ndarray, torch.Tensor]:
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    bgr_img = cv2.imread(img_path)
    if bgr_img is None:
        raise RuntimeError(f"OpenCV failed to read image: {img_path}")
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)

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

    rgb_img_resized = cv2.resize(rgb_img, (224, 224))
    rgb_img_float = np.float32(rgb_img_resized) / 255.0
    input_tensor = transform(pil_img).unsqueeze(0)
    return rgb_img_float, input_tensor


def load_model(weight_path: str) -> nn.Module:
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Checkpoint not found: {weight_path}")

    model = PromptDrivenResNet18(num_classes=3, pretrained=False)
    checkpoint = torch.load(weight_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_last_conv_layer(module: nn.Module) -> nn.Module:
    if hasattr(module, "backbone"):
        last_stage = module.backbone[-1]
        last_block = last_stage[-1]
        if hasattr(last_block, "conv2"):
            return last_block.conv2

    last_conv = None
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            last_conv = child
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM target layer.")
    return last_conv


def enhance_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    high = np.percentile(cam, CAM_PERCENTILE)
    if high > 1e-8:
        cam = np.clip(cam / high, 0.0, 1.0)
    cam = np.power(cam, CAM_GAMMA)
    return cam


def show_enhanced_cam_on_image(rgb_img_float: np.ndarray, grayscale_cam: np.ndarray) -> np.ndarray:
    cam = enhance_cam(grayscale_cam)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = IMAGE_WEIGHT * rgb_img_float + HEATMAP_WEIGHT * heatmap
    overlay = overlay / np.maximum(overlay.max(), 1e-8)
    return np.uint8(255 * overlay)


def generate_heatmap(model: nn.Module, input_tensor: torch.Tensor, rgb_img_float: np.ndarray, target_class: int) -> tuple[np.ndarray, np.ndarray]:
    cam_model = LogitsOnlyModel(model)
    target_layers = [get_last_conv_layer(model)]
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=cam_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    return show_enhanced_cam_on_image(rgb_img_float, grayscale_cam), grayscale_cam


def main() -> None:
    print("Loading image and checkpoints...")
    print(f"Baseline: {BASELINE_WEIGHTS}")
    baseline_model = load_model(BASELINE_WEIGHTS)
    print(f"Proposed: {PROPOSED_WEIGHTS}")
    proposed_model = load_model(PROPOSED_WEIGHTS)

    fig, axes = plt.subplots(len(TEST_IMAGE_PATHS), 3, figsize=(15, 5), dpi=300)
    axes = np.atleast_2d(axes)

    for row_idx, image_path in enumerate(TEST_IMAGE_PATHS):
        print(f"Image {row_idx + 1}: {image_path}")
        rgb_bg, tensor_img = load_image(image_path)
        baseline_cam, baseline_gray = generate_heatmap(baseline_model, tensor_img, rgb_bg, TARGET_CLASS_IDX)
        proposed_cam, proposed_gray = generate_heatmap(proposed_model, tensor_img, rgb_bg, TARGET_CLASS_IDX)
        print(
            f"  Baseline CAM max={baseline_gray.max():.4f}, "
            f"Proposed CAM max={proposed_gray.max():.4f}"
        )

        axes[row_idx, 0].imshow(rgb_bg)
        axes[row_idx, 0].set_title("Original Gangue Image", fontweight="bold", fontsize=14)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(baseline_cam)
        axes[row_idx, 1].set_title("Baseline", fontweight="bold", fontsize=14, color="#003049")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(proposed_cam)
        axes[row_idx, 2].set_title("Proposed", fontweight="bold", fontsize=14, color="#d62828")
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
