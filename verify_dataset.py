from pathlib import Path

from torch.utils.data import DataLoader

from cumt_belt_dataset import CUMTBelTDataset


def main() -> None:
    demo_root = Path(__file__).resolve().parent / "dummy_CUMT-BelT"

    train_dataset = CUMTBelTDataset(
        root_dir=str(demo_root),
        split="train",
        shot=5,
        image_size=224,
        train=True,
        seed=42,
    )
    test_dataset = CUMTBelTDataset(
        root_dir=str(demo_root),
        split="test",
        shot=None,
        image_size=224,
        train=False,
        seed=42,
    )

    assert len(train_dataset) == 15, f"3 类 x 5-shot 应该得到 15 张，实际为 {len(train_dataset)}"
    assert len(test_dataset) == 900, f"测试集应该得到 900 张，实际为 {len(test_dataset)}"

    loader = DataLoader(train_dataset, batch_size=4, shuffle=False, num_workers=0)
    images, labels = next(iter(loader))

    assert images.shape == (4, 3, 224, 224), f"Tensor 形状异常: {images.shape}"
    assert labels.ndim == 1 and labels.shape[0] == 4, f"Label 形状异常: {labels.shape}"
    assert set(labels.tolist()).issubset({0, 1, 2}), f"Label 取值异常: {labels.tolist()}"

    class_counts = {0: 0, 1: 0, 2: 0}
    for _, label in train_dataset.samples:
        class_counts[label] += 1

    test_class_counts = {0: 0, 1: 0, 2: 0}
    for _, label in test_dataset.samples:
        test_class_counts[label] += 1

    print("验证通过")
    print(f"Train Few-Shot 长度: {len(train_dataset)}")
    print(f"Train Few-Shot 类别计数: {class_counts}")
    print(f"Test 长度: {len(test_dataset)}")
    print(f"Test 类别计数: {test_class_counts}")
    print(f"Batch image shape: {tuple(images.shape)}")
    print(f"Batch labels: {labels.tolist()}")


if __name__ == "__main__":
    main()
