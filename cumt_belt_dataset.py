import os
import random
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF


class RandomLowLight:
    """随机低照度增强：模拟井下弱光、照明不足导致的整体偏暗。"""

    def __init__(
        self,
        p: float = 0.5,
        brightness_range: Tuple[float, float] = (0.25, 0.75),
        contrast_range: Tuple[float, float] = (0.6, 1.0),
    ) -> None:
        self.p = p
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        brightness_factor = random.uniform(*self.brightness_range)
        contrast_factor = random.uniform(*self.contrast_range)
        img = ImageEnhance.Brightness(img).enhance(brightness_factor)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
        return img


class RandomVignetting:
    """随机暗角增强：模拟矿井摄像头边缘光照衰减和镜头暗角。"""

    def __init__(
        self,
        p: float = 0.5,
        strength_range: Tuple[float, float] = (0.35, 0.75),
    ) -> None:
        self.p = p
        self.strength_range = strength_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        img_tensor = TF.to_tensor(img)
        _, height, width = img_tensor.shape
        y = torch.linspace(-1, 1, height).view(height, 1).expand(height, width)
        x = torch.linspace(-1, 1, width).view(1, width).expand(height, width)

        distance = torch.sqrt(x ** 2 + y ** 2)
        distance = distance / distance.max()
        strength = random.uniform(*self.strength_range)
        mask = torch.clamp(1.0 - strength * distance, min=0.0, max=1.0)

        img_tensor = torch.clamp(img_tensor * mask.unsqueeze(0), 0.0, 1.0)
        return TF.to_pil_image(img_tensor)


class RandomGaussianBlur:
    """随机高斯模糊：模拟失焦、粉尘遮挡或轻微画面模糊。"""

    def __init__(
        self,
        p: float = 0.3,
        radius_range: Tuple[float, float] = (0.5, 2.0),
    ) -> None:
        self.p = p
        self.radius_range = radius_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class RandomMotionBlur:
    """随机运动模糊：模拟高速皮带或摄像头抖动造成的横向/纵向拖影。"""

    def __init__(
        self,
        p: float = 0.3,
        kernel_size_choices: Sequence[int] = (5, 7, 9),
    ) -> None:
        self.p = p
        self.kernel_size_choices = kernel_size_choices

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        img_tensor = TF.to_tensor(img).unsqueeze(0)
        channels = img_tensor.shape[1]
        kernel_size = random.choice(self.kernel_size_choices)
        direction = random.choice(("horizontal", "vertical"))

        kernel = torch.zeros((kernel_size, kernel_size), dtype=torch.float32)
        if direction == "horizontal":
            kernel[kernel_size // 2, :] = 1.0
        else:
            kernel[:, kernel_size // 2] = 1.0

        kernel = (kernel / kernel_size).view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(channels, 1, 1, 1)
        blurred = F.conv2d(
            img_tensor,
            kernel,
            padding=kernel_size // 2,
            groups=channels,
        )

        return TF.to_pil_image(blurred.squeeze(0).clamp(0.0, 1.0))


class RandomGaussianNoise:
    """随机高斯噪声：模拟粉尘和摄像头传感器噪声。"""

    def __init__(
        self,
        p: float = 0.4,
        mean: float = 0.0,
        std_range: Tuple[float, float] = (0.01, 0.06),
    ) -> None:
        self.p = p
        self.mean = mean
        self.std_range = std_range

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor

        std = random.uniform(*self.std_range)
        noise = torch.randn_like(tensor) * std + self.mean
        return torch.clamp(tensor + noise, 0.0, 1.0)


class RandomSaltPepperNoise:
    """随机椒盐噪声：模拟粉尘亮点、坏点和传感器异常噪点。"""

    def __init__(
        self,
        p: float = 0.3,
        amount_range: Tuple[float, float] = (0.002, 0.015),
    ) -> None:
        self.p = p
        self.amount_range = amount_range

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor

        amount = random.uniform(*self.amount_range)
        _, height, width = tensor.shape
        num_pixels = int(amount * height * width)
        if num_pixels == 0:
            return tensor

        tensor = tensor.clone()
        ys = torch.randint(0, height, (num_pixels,))
        xs = torch.randint(0, width, (num_pixels,))
        tensor[:, ys, xs] = 1.0

        ys = torch.randint(0, height, (num_pixels,))
        xs = torch.randint(0, width, (num_pixels,))
        tensor[:, ys, xs] = 0.0
        return tensor


class CUMTBelTDataset(Dataset):
    """
    CUMT-BelT 矿井皮带异物分类数据集。

    默认类别映射：
        normal -> 0
        gangue -> 1
        anchor -> 2

    Few-Shot 设定：
        k_shots=None 表示使用全部样本；
        k_shots=5 表示每个类别最多随机采样 5 张训练图像。
    """

    class_names = ["normal", "gangue", "anchor"]
    class_to_idx = {"normal": 0, "gangue": 1, "anchor": 2}
    split_class_dirs = {
        "train": {"normal": "Normal", "gangue": "Gangue", "anchor": "Anchor"},
        "test": {"normal": "Normal_test", "gangue": "Gangue_test", "anchor": "Anchor_test"},
    }
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        shot: Optional[int] = None,
        k_shots: Optional[int] = None,
        image_size: int = 224,
        train: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        # 兼容旧参数 shot；新实验统一使用 k_shots 表示每类少样本张数。
        self.k_shots = k_shots if k_shots is not None else shot
        self.image_size = image_size
        self.train = train
        self.seed = seed
        self.samples = self._load_samples()
        self.transform = self._build_train_transform() if train else self._build_eval_transform()

    def _load_samples(self) -> List[Tuple[str, int]]:
        split_dir = os.path.join(self.root_dir, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"数据划分目录不存在: {split_dir}")

        samples: List[Tuple[str, int]] = []

        class_dir_names = self.split_class_dirs.get(
            self.split,
            {class_name: class_name for class_name in self.class_names},
        )

        for class_name in self.class_names:
            class_dir = os.path.join(split_dir, class_dir_names[class_name])
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"类别目录不存在: {class_dir}")

            image_paths = [
                os.path.join(class_dir, filename)
                for filename in os.listdir(class_dir)
                if filename.lower().endswith(self.valid_exts)
            ]
            image_paths = sorted(image_paths)

            # Few-Shot 截断：固定随机种子后按类别独立打乱，再只保留前 k_shots 张。
            if self.k_shots is not None:
                random.seed(self.seed)
                random.shuffle(image_paths)
                image_paths = image_paths[: self.k_shots]

            label = self.class_to_idx[class_name]
            samples.extend((image_path, label) for image_path in image_paths)

        # 固定最终样本顺序，保证少样本消融实验可复现。
        random.seed(self.seed)
        random.shuffle(samples)
        if self.k_shots is not None:
            print(f"Few-Shot 截取后总图片数量: {len(samples)}")
        return samples

    def _build_train_transform(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                RandomLowLight(p=0.5),
                RandomVignetting(p=0.5),
                RandomGaussianBlur(p=0.3),
                RandomMotionBlur(p=0.3),
                transforms.ToTensor(),
                RandomGaussianNoise(p=0.4),
                RandomSaltPepperNoise(p=0.3),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def _build_eval_transform(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, label
