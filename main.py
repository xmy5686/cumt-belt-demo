import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from cumt_belt_dataset import CUMTBelTDataset
from prompt_resnet18 import build_prompt_resnet18
from robust_decoupling_loss import RobustDecouplingLoss
from neu_det_dataset import NEUDETDataset

@dataclass
class AverageMeter:
    """记录一个 epoch 内的平均指标。"""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


class EarlyStopping:
    """
    早停机制。

    当验证集 Accuracy 连续 patience 个 epoch 没有提升时停止训练。
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.bad_epochs = 0

    def step(self, score: float) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CUMT-BelT PromptResNet18 训练与评估脚本")

    # 数据与训练基础配置
    parser.add_argument("--data-root", type=str, default="dummy_CUMT-BelT", help="CUMT-BelT 数据集根目录")
    parser.add_argument("--output-dir", type=str, default="outputs", help="模型权重和日志输出目录")
    parser.add_argument("--num-classes", type=int, default=3, help="分类类别数")
    parser.add_argument("--image-size", type=int, default=224, help="输入图像尺寸")
    parser.add_argument("--k-shots", type=int, default=None, help="Few-Shot 每类训练样本数；None 表示使用全部训练集")
    parser.add_argument("--shot", type=int, default=None, help="兼容旧参数；建议使用 --k-shots")
    parser.add_argument("--epochs", type=int, default=None, help="最大训练 epoch 数；few-shot 默认 250，非 few-shot 默认 100")
    parser.add_argument("--batch-size", type=int, default=32, help="训练 batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader 进程数")
    parser.add_argument("--seed", type=int, default=42, help="兼容旧参数：单次实验随机种子")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026], help="多随机种子独立实验列表")
    parser.add_argument("--dataset", type=str, default="cumt", choices=["cumt", "neu"], help="选择数据集: cumt 或 neu")

    # 优化器与调度器
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="CosineAnnealingLR 最小学习率")

    # 模型与损失
    parser.add_argument("--pretrained", action="store_true", help="是否使用 ImageNet 预训练 ResNet18 权重")
    parser.add_argument("--use-baseline", action="store_true", help="使用标准 CrossEntropyLoss 作为消融实验 Baseline")
    parser.add_argument("--dropout", type=float, default=0.0, help="分类头前 dropout 概率")
    parser.add_argument("--alpha", type=float, default=0.05, help="Ldecouple 权重")
    parser.add_argument("--temperature", type=float, default=0.2, help="Ldecouple 温度系数")
    parser.add_argument("--foreground-ratio", type=float, default=0.25, help="前景 token 选择比例")
    parser.add_argument("--background-ratio", type=float, default=0.25, help="背景 token 选择比例")

    # 早停与调试
    parser.add_argument("--patience", type=int, default=15, help="早停 patience")
    parser.add_argument("--amp", action="store_true", help="在 CUDA 上启用混合精度训练")
    parser.add_argument("--max-train-batches", type=int, default=None, help="调试用：限制每个 epoch 的训练 batch 数")
    parser.add_argument("--max-val-batches", type=int, default=None, help="调试用：限制每次评估的验证 batch 数")

    args = parser.parse_args()
    # 兼容历史命令：如果用户仍传 --shot，则映射到新的 k_shots 控制变量。
    if args.k_shots is None and args.shot is not None:
        args.k_shots = args.shot
    # epochs 未显式传入时，few-shot 使用更长训练上限，常规训练保持原默认值。
    if args.epochs is None:
        args.epochs = 250 if args.k_shots is not None else 100
    return args


def set_seed(seed: int) -> None:
    """固定随机种子，提升实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    """优先使用 CUDA；没有 CUDA 时兼容 Apple MPS 和 CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_dataloaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    """构建训练集和验证/测试集 DataLoader。"""
   
 # --- 智能切换数据集与类别数 ---
    if args.dataset == "cumt":
        # num_classes = 3
        train_dataset = CUMTBelTDataset(
            root_dir="./data", split="train", shot=args.k_shots, image_size=224, train=True, seed=args.seed
        )
        val_dataset = CUMTBelTDataset(
            root_dir="./data", split="test", shot=None, image_size=224, train=False, seed=args.seed
        )
    elif args.dataset == "neu":
        #num_classes = 6
        train_dataset = NEUDETDataset(
            root_dir="./data_neu", split="train", shot=args.k_shots, image_size=224, seed=args.seed
        )
        val_dataset = NEUDETDataset(
            root_dir="./data_neu", split="val", shot=None, image_size=224, seed=args.seed
        )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    #print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    #print(f"Class mapping: {CUMTBelTDataset.class_to_idx}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Class mapping: {train_dataset.class_to_idx}")  # <--- 改成动态读取

    return train_loader, val_loader


def train_one_epoch(
    model: torch.nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    use_baseline: bool,
    max_batches: Optional[int] = None,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    """标准单 epoch 训练循环，分别统计 Ltotal、Ltask 和 Ldecouple。"""
    model.train()
    total_meter = AverageMeter()
    task_meter = AverageMeter()
    decouple_meter = AverageMeter()
    correct = 0
    total_samples = 0

    for batch_idx, (images, targets) in enumerate(train_loader, start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = images.size(0)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            assert scaler is not None
            with torch.amp.autocast(device_type="cuda", enabled=True):
                logits, features = model(images)
                if use_baseline:
                    # Baseline 对照组：只使用标准交叉熵，不引入特征解耦项。
                    loss = criterion(logits, targets)
                    losses = {
                        "total_loss": loss,
                        "task_loss": loss,
                        "decouple_loss": torch.zeros_like(loss),
                    }
                else:
                    # 方法组：RobustDecouplingLoss 需要同时接收 logits、features 和 targets。
                    losses = criterion(logits, features, targets)
                    loss = losses["total_loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, features = model(images)
            if use_baseline:
                # Baseline 对照组：只使用标准交叉熵，不引入特征解耦项。
                loss = criterion(logits, targets)
                losses = {
                    "total_loss": loss,
                    "task_loss": loss,
                    "decouple_loss": torch.zeros_like(loss),
                }
            else:
                # 方法组：RobustDecouplingLoss 需要同时接收 logits、features 和 targets。
                losses = criterion(logits, features, targets)
                loss = losses["total_loss"]
            loss.backward()
            optimizer.step()

        total_meter.update(losses["total_loss"].detach().item(), batch_size)
        task_meter.update(losses["task_loss"].detach().item(), batch_size)
        decouple_meter.update(losses["decouple_loss"].detach().item(), batch_size)

        preds = torch.argmax(logits.detach(), dim=1)
        correct += (preds == targets).sum().item()
        total_samples += batch_size

        if batch_idx % 20 == 0:
            print(
                f"Epoch [{epoch}] Batch [{batch_idx}/{len(train_loader)}] "
                f"Ltotal: {total_meter.avg:.4f} | "
                f"Ltask: {task_meter.avg:.4f} | "
                f"Ldecouple: {decouple_meter.avg:.4f}"
            )

    train_acc = correct / max(1, total_samples)
    return {
        "loss_total": total_meter.avg,
        "loss_task": task_meter.avg,
        "loss_decouple": decouple_meter.avg,
        "accuracy": train_acc,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: List[str],
    max_batches: Optional[int] = None,
) -> Dict[str, object]:
    """
    在验证集上计算 Accuracy，以及每个类别的 Precision / Recall。

    Precision_c = TP_c / (TP_c + FP_c)
    Recall_c = TP_c / (TP_c + FN_c)
    """
    model.eval()
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for batch_idx, (images, targets) in enumerate(val_loader, start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits, _ = model(images)
        preds = torch.argmax(logits, dim=1)

        # confusion[真实类别, 预测类别] 逐样本累计。
        for target, pred in zip(targets.cpu(), preds.cpu()):
            confusion[target.long(), pred.long()] += 1

    correct = torch.diag(confusion).sum().item()
    total = confusion.sum().item()
    accuracy = correct / max(1, total)

    precision: Dict[str, float] = {}
    recall: Dict[str, float] = {}
    for class_idx, class_name in enumerate(class_names):
        tp = confusion[class_idx, class_idx].item()
        fp = confusion[:, class_idx].sum().item() - tp
        fn = confusion[class_idx, :].sum().item() - tp
        precision[class_name] = tp / max(1, tp + fp)
        recall[class_name] = tp / max(1, tp + fn)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion": confusion,
    }


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    epoch: int,
    best_acc: float,
    args: argparse.Namespace,
) -> None:
    """保存最佳模型权重和训练状态。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_acc": best_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "args": vars(args),
            "class_to_idx": CUMTBelTDataset.class_to_idx,
        },
        path,
    )


def print_eval_metrics(metrics: Dict[str, object]) -> None:
    """清晰打印验证集整体准确率和逐类别 Precision / Recall。"""
    print(f"Val Accuracy: {metrics['accuracy']:.4f}")

    precision = metrics["precision"]
    recall = metrics["recall"]
    assert isinstance(precision, dict)
    assert isinstance(recall, dict)

       # 动态遍历所有评估出来的类别名
    for class_name in precision.keys():
        print(
            f"  {class_name:<15} | "
            f"Precision: {precision[class_name]:.4f} | "
            f"Recall: {recall[class_name]:.4f}"
        )


def main() -> None:
    args = parse_args()
    # 动态覆盖 args.num_classes，这样全局不管是模型还是评估函数都能拿到正确的值！
    args.num_classes = 6 if args.dataset == "neu" else 3
    args.class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"] if args.dataset == "neu" else ["normal", "gangue", "anchor"]


    use_baseline = args.use_baseline
    k_shots = args.k_shots

    # 少样本模式下每类样本极少，自动缩小 batch，保证每轮梯度估计更稳定。
    if k_shots is not None:
        args.batch_size = min(args.batch_size, 8)

    device = get_device()
    use_amp = args.amp and device.type == "cuda"
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Device: {device}")
    print(f"AMP enabled: {use_amp}")
    print(f"Few-Shot k_shots: {k_shots}")
    print(f"Use baseline: {use_baseline}")
    print(f"Seeds: {args.seeds}")
    print(f"Decoupling alpha: {args.alpha}")
    print(f"Batch size: {args.batch_size} | Epochs: {args.epochs}")

    best_acc_list: List[float] = []

    # 外层多随机种子循环：每个 seed 都重新抽样、建模和优化，符合 few-shot 标准评估流程。
    for seed in args.seeds:
        print(f"\n========== 正在执行 Seed: {seed} ==========")
        args.seed = seed
        set_seed(seed)

        # 每个 seed 使用独立输出目录，避免 best_model.pth 互相覆盖。
        seed_output_dir = os.path.join(args.output_dir, f"seed_{seed}")
        os.makedirs(seed_output_dir, exist_ok=True)
        best_model_path = os.path.join(seed_output_dir, "best_model.pth")

        # 关键：每个 seed 重新实例化 Dataset/DataLoader，保证 few-shot 抽样彼此独立。
        train_loader, val_loader = build_dataloaders(args)

        # 关键：每个 seed 重新实例化模型，避免继承上一轮训练权重。
        model = build_prompt_resnet18(
            num_classes=args.num_classes,
            pretrained=args.pretrained,
            dropout=args.dropout,
           
        ).to(device)

        if use_baseline:
            # Baseline 对照组：标准 CrossEntropyLoss，仅监督分类 logits。
            criterion = nn.CrossEntropyLoss().to(device)
        else:
            # Proposed 方法组：使用传入的 alpha 下调解耦损失强度，缓解 few-shot 欠拟合。
            criterion = RobustDecouplingLoss(
                alpha=args.alpha,
                temperature=args.temperature,
                foreground_ratio=args.foreground_ratio,
                background_ratio=args.background_ratio,
                return_dict=True,
            ).to(device)

        # 关键：每个 seed 重新实例化 Optimizer/Scheduler/Scaler/EarlyStopping。
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        early_stopping = EarlyStopping(patience=args.patience)

        best_acc = -float("inf")

        for epoch in range(1, args.epochs + 1):
            train_metrics = train_one_epoch(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                train_loader=train_loader,
                device=device,
                epoch=epoch,
                use_baseline=use_baseline,
                max_batches=args.max_train_batches,
                use_amp=use_amp,
                scaler=scaler,
            )
            scheduler.step()

            val_metrics = evaluate(
                model=model,
                val_loader=val_loader,
                device=device,
                num_classes=args.num_classes,
                class_names=args.class_names,  # <--- 改成动态读取类别名
                max_batches=args.max_val_batches,
            )
            val_acc = float(val_metrics["accuracy"])
            lr = optimizer.param_groups[0]["lr"]

            print(
                f"Seed [{seed}] Epoch [{epoch}/{args.epochs}] "
                f"LR: {lr:.8f} | "
                f"Train Acc: {train_metrics['accuracy']:.4f} | "
                f"Ltotal: {train_metrics['loss_total']:.4f} | "
                f"Ltask: {train_metrics['loss_task']:.4f} | "
                f"Ldecouple: {train_metrics['loss_decouple']:.4f}"
            )
            print_eval_metrics(val_metrics)

            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(
                    path=best_model_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_acc=best_acc,
                    args=args,
                )
                print(f"Best model saved: {best_model_path} | Best Accuracy: {best_acc:.4f}")

            if early_stopping.step(val_acc):
                print(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best Accuracy: {best_acc:.4f}"
                )
                break

        best_acc_list.append(best_acc)
        print(f"Seed {seed} finished. Best Accuracy: {best_acc:.4f}")
        print(f"Best checkpoint: {best_model_path}")

    mean_acc = float(np.mean(best_acc_list))
    std_acc = float(np.std(best_acc_list))
    print(
        f"\n最终评估结果 (K-Shot: {k_shots}, Baseline: {use_baseline}): "
        f"{mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
