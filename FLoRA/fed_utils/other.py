import os
from datasets import Dataset
from datasets import load_dataset
import json
import numpy as np


def other_function():

    return print("design the other functions you need")


def split_and_save_dataset(dataset, n, output_dir):
    """
    将 dataset 平均划分为 n 份，并保存为 client_dataset_i.json 格式。

    Args:
        dataset: HuggingFace 的 Dataset 对象
        n: 划分份数
        output_dir: 保存路径，自动创建（如不存在）
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    total_len = len(dataset)
    shard_size = total_len // n
    for i in range(n):
        start = i * shard_size
        # 最后一份包含剩余所有数据
        end = (i + 1) * shard_size
        shard = dataset.select(range(start, end))

        output_path = os.path.join(output_dir, f"client_dataset_{i}.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in shard:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✅ dataset has been divided into {n} pieces, saved to {output_dir}")


def get_client_dataset_range(
    dataset, n, client_dataset_size=None, dirichlet_alpha=None
):
    dataset_len = len(dataset)

    # ---------------------------------------------------------
    # 1. 首先确定基准 client_dataset_size (与 IID 逻辑保持一致)
    # ---------------------------------------------------------
    if client_dataset_size is None:
        # 如果未指定，默认均分整个数据集
        calc_client_size = dataset_len // n
    else:
        # 如果指定了，确保不超过数据集上限 (向下取整)
        calc_client_size = max(1, min(client_dataset_size, dataset_len // n))

    # 计算实际要使用的总数据量
    total_target_size = calc_client_size * n

    print(f"dataset len = {dataset_len}")
    print(
        f"target total used size = {total_target_size} (avg base: {calc_client_size})"
    )

    # ---------------------------------------------------------
    # 2. Non-IID (Dirichlet) 模式
    # ---------------------------------------------------------
    if dirichlet_alpha is not None:
        if total_target_size < n:
            raise ValueError("总目标数据量太小，无法保证 n 个客户端每个都有数据")

        # 生成比例
        proportions = np.random.dirichlet(np.repeat(dirichlet_alpha, n))

        # 关键修改点：将比例应用到 total_target_size，而不是 dataset_len
        client_sizes = (proportions * total_target_size).astype(int)

        # 修正1: 补齐因取整丢失的样本，确保总和严格等于 total_target_size
        diff = total_target_size - client_sizes.sum()
        # 将差值加到样本最多的客户端（或者随机一个）
        client_sizes[np.argmax(client_sizes)] += diff

        # 修正2: 兜底策略，保证每个客户端至少有 1 个样本
        # 如果存在 0 样本客户端，从大户那里挪
        while np.min(client_sizes) == 0:
            zero_idx = np.where(client_sizes == 0)[0][0]
            max_idx = np.argmax(client_sizes)

            client_sizes[max_idx] -= 1
            client_sizes[zero_idx] += 1

        print(
            f"Non-IID partitioning (Alpha={dirichlet_alpha}). "
            f"Sizes: {client_sizes.tolist()}"
        )

        # 生成 Range
        client_dataset_range = []
        current_idx = 0
        for size in client_sizes:
            # 依然是从数据集头部开始连续切分，直到用完 total_target_size
            client_dataset_range.append([current_idx, current_idx + size])
            current_idx += size

        return client_dataset_range

    # ---------------------------------------------------------
    # 3. IID (均分) 模式
    # ---------------------------------------------------------
    print(f"IID partitioning. client dataset size = {calc_client_size}")

    client_dataset_range = []
    for i in range(n):
        client_dataset_range.append([i * calc_client_size, (i + 1) * calc_client_size])

    return client_dataset_range
