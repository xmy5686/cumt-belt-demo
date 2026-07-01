import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class NEUDETDataset(Dataset):
    def __init__(self, root_dir="./data_neu", split="train", shot=None, image_size=224, seed=42):
        """
        动态划分的 NEU-DET 数据集
        :param root_dir: 数据集根目录 (包含6个子文件夹)
        :param split: 'train' 或 'val'
        :param shot: 少样本 K 值 (仅当 split='train' 时生效)
        :param image_size: 图片缩放大小
        :param seed: 随机种子，保证每次切分和抽样完全一致
        """
        self.root_dir = root_dir
        self.split = split
        self.shot = shot
        
        # 图像预处理 (验证集不做数据增强)
        if split == "train":
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        # 获取所有 6 个类别文件夹
        self.classes = sorted(os.listdir(root_dir))
        self.classes = [c for c in self.classes if os.path.isdir(os.path.join(root_dir, c))]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.samples = []
        
        # 使用独立的随机数生成器，防止影响全局的 torch/numpy seed
        rng = random.Random(seed)

        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            images = sorted(os.listdir(cls_dir))
            # 过滤隐藏文件
            images = [img for img in images if img.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

            # 核心逻辑：打乱该类别的所有图片
            rng.shuffle(images)

            # 按照 80% 训练, 20% 测试的比例动态切分
            split_idx = int(len(images) * 0.8) # 300 张的话，前 240 张是 Train
            
            if split == "train":
                selected_images = images[:split_idx]
                # 少样本抽样：只截取前 K 张
                if shot is not None:
                    selected_images = selected_images[:shot]
            else:
                # 验证集使用剩下的 20%
                selected_images = images[split_idx:]

            # 保存最终的图片路径和标签
            for img in selected_images:
                self.samples.append((os.path.join(cls_dir, img), self.class_to_idx[cls_name]))

        print(f"[{split.upper()}] 加载了 NEU-DET 数据集，共 {len(self.samples)} 张图片 (K-Shot: {shot})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label