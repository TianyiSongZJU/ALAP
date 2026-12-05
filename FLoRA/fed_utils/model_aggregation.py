import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tabnanny import check
import torch
import torch.nn.functional as F
import json
from torch.nn import ZeroPad2d
from peft import set_peft_model_state_dict, get_peft_model
from collections import OrderedDict
from typing import List, Dict, Any

# --- 原有辅助函数 (保持不变) ---
MODEL_FILENAME = "pytorch_model.bin"
AGG_MODEL_FILENAME = "adapter_model.bin"


def plot_json_heatmaps(directory_path, metric_name):
    """
    读取指定目录下所有匹配 'num_metric.json' 模式的文件，
    绘制二维数组的 heatmap 子图，并按 num 排序后保存到一张大图。

    Args:
        directory_path (str): 包含 JSON 文件的目录路径。
        metric_name (str): 要匹配的 metric 名称，例如 'cos_sim'。
        output_filename (str): 保存最终图像的文件名。
    """
    file_data = []

    # 正则表达式用于匹配文件名并提取 num
    # 模式例如: 0_cos_sim.json, 12_cos_sim.json
    pattern = re.compile(rf"^(\d+)_{re.escape(metric_name)}\.json$")

    print(f"--- 正在搜索目录: {directory_path} 中匹配 '{metric_name}' 的文件 ---")

    # 遍历目录下的所有文件
    for filename in os.listdir(directory_path):
        match = pattern.match(filename)
        if match:
            # 提取 num 和完整路径
            num = int(match.group(1))
            full_path = os.path.join(directory_path, filename)

            try:
                # 读取 JSON 文件
                with open(full_path, "r") as f:
                    # 假设 JSON 文件的内容就是一个二维数组
                    data = json.load(f)
                    # 检查数据是否为列表（二维数组）且非空
                    if (
                        isinstance(data, list)
                        and len(data) > 0
                        and isinstance(data[0], list)
                    ):
                        # 将 num, 文件名和数据存储起来
                        file_data.append(
                            {"num": num, "filename": filename, "data": np.array(data)}
                        )
                        print(f"  √ 成功读取文件: {filename} (Num: {num})")
                    else:
                        print(
                            f"  × 警告: 文件 {filename} 中的数据不是有效的二维数组，跳过。"
                        )
            except json.JSONDecodeError:
                print(f"  × 错误: 文件 {filename} 不是有效的 JSON 格式，跳过。")
            except Exception as e:
                print(f"  × 错误: 读取文件 {filename} 时发生未知错误: {e}")

    if not file_data:
        print(f"\n--- 未找到任何匹配 '{metric_name}' 的文件。程序结束。---")
        return

    # 按照 num 的大小进行排序
    file_data.sort(key=lambda x: x["num"])

    num_plots = len(file_data)
    print(f"\n--- 找到 {num_plots} 个文件，开始绘图... ---")

    # 确定子图的布局
    # 尝试接近正方形的布局，例如 2x2, 2x3, 3x3, 3x4, 4x4 等
    # 尽量让行数和列数接近
    cols = int(np.ceil(np.sqrt(num_plots)))
    rows = int(np.ceil(num_plots / cols))

    # 创建大图和所有子图
    # figsize 可以根据子图数量调整
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)

    # 确定统一的色彩范围 (vmin, vmax)
    all_data = [item["data"] for item in file_data]
    # 排除空数据以避免错误
    if all_data:
        # 计算所有数据的最小值和最大值
        vmax = max(arr.max() for arr in all_data if arr.size > 0)
        vmin = min(arr.min() for arr in all_data if arr.size > 0)
    else:
        # 如果没有数据，设置默认值（尽管前面已经检查过 file_data 是否为空）
        vmin, vmax = 0, 1

    # 如果 vmin 和 vmax 相等（例如所有值为0），微调 vmax 以确保颜色条可见
    if vmin == vmax:
        vmax = vmin + 1

    # 用于保存最后一个子图的 Axes 对象，以便提取 colorbar
    last_im = None

    # 循环绘制每个子图
    for i, data_item in enumerate(file_data):
        row_idx = i // cols
        col_idx = i % cols
        ax = axes[row_idx, col_idx]

        data = data_item["data"]
        filename = data_item["filename"]

        # 绘制 heatmap
        # cbar=False 是关键，我们先不显示 colorbar，而是统一在最后绘制
        im = sns.heatmap(
            data,
            ax=ax,
            cmap="viridis",  # 你可以根据需要更改颜色图
            cbar=False,
            vmin=vmin,
            vmax=vmax,
            linewidths=0.5,  # 可选：添加线条
            linecolor="lightgray",  # 可选：设置线条颜色
        )

        ax.set_title(f"Num: {data_item['num']} ({filename})")
        ax.tick_params(left=False, bottom=False)  # 隐藏轴刻度

        # 保存最后一个 Image 对象，用于后续绘制统一的 colorbar
        last_im = im

    # 隐藏未使用的子图
    for i in range(num_plots, rows * cols):
        row_idx = i // cols
        col_idx = i % cols
        fig.delaxes(axes[row_idx, col_idx])

    # 调整子图间的间距
    plt.tight_layout(rect=[0, 0, 0.9, 1])  # rect 留出右侧空间给 colorbar

    # 添加统一的 colorbar (legend)
    if last_im:
        # 使用 fig.colorbar 在一个独立的位置绘制 colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
        fig.colorbar(
            last_im.get_children()[0], cax=cbar_ax, label=f"{metric_name} Value Range"
        )

    # 保存图像
    output_file = os.path.join(directory_path, f"{metric_name}_heatmaps.png")
    plt.savefig(output_file, bbox_inches="tight", dpi=300)
    print(f"\n--- 绘图完成！图像已保存为: {output_file} ---")
    plt.close(fig)  # 关闭图形以释放内存

def check_weights_key_order(all_client_weights):
    """
    检查所有客户端权重字典的 key 顺序是否一致。

    Args:
        all_client_weights (list): 包含所有客户端权重的列表，每个元素都是一个 state_dict (dict)。
    """
    if not all_client_weights:
        print("Warning: Client weights list is empty. Key order check skipped.")
        return True # 视为一致（无权重可比）

    # 1. 提取第一个 client 的 key 顺序作为基准
    try:
        # 使用 list(dict.keys()) 获取 key 的有序列表
        base_keys = list(all_client_weights[0].keys())
    except AttributeError:
        # 如果不是字典类型，可能需要更严格的检查
        print("Error: The loaded weight object is not a dictionary.")
        return False

    # 2. 遍历其余 client 的权重，与基准 key 顺序比较
    for i, weights in enumerate(all_client_weights[1:]):
        try:
            current_keys = list(weights.keys())
        except AttributeError:
            print(f"Error: Client {i+1}'s loaded object is not a dictionary.")
            return False

        # 比较 key 列表是否完全相同
        if base_keys != current_keys:
            print("-" * 50)
            print(f"Key order/set mismatch found!")
            print(f"  Base client keys (length {len(base_keys)}): {base_keys[:3]}...{base_keys[-3:]}")
            print(f"  Client {i+1} keys (length {len(current_keys)}): {current_keys[:3]}...{current_keys[-3:]}")
            # 进一步检查 key 集合是否一致 (即 key 数量和名称一致，只是顺序不同)
            if set(base_keys) == set(current_keys):
                 print("  Key sets are identical, but the order differs.")
            else:
                 print("  Key sets (names and/or count) are also different.")
            print("-" * 50)
            return False

    print("✅ Success: All client weights have consistent key order and set.")
    return True

def load_client_weights(
    output_dir, epoch, client_id, attacker_set=None, attacked_id=None, attacker_seed=None
):
    """加载某个客户端的本地权重文件。"""
    if attacker_set and client_id in attacker_set and attacker_seed is None:
        client_dir = os.path.join(output_dir, str(epoch), f"local_output_{attacked_id}")
    else:
        client_dir = os.path.join(output_dir, str(epoch), f"local_output_{client_id}")

    print(f"Opening client {client_id} from {client_dir}")
    weights = torch.load(os.path.join(client_dir, MODEL_FILENAME), map_location="cpu")
    print(f"DEBUG: Client {client_id} loaded keys sample: {list(weights.keys())[:5]}")

    return weights

def apply_zero_padding(weights, client_rank, max_rank, weight_factor):
    """对单个客户端权重应用 zero padding 并加权。"""
    padded = {}
    for key, tensor in weights.items():
        if tensor.shape[0] == client_rank:
            pad = ZeroPad2d((0, 0, 0, max_rank - client_rank))
            padded[key] = pad(tensor) * weight_factor
        elif tensor.shape[1] == client_rank:
            pad = ZeroPad2d((0, max_rank - client_rank, 0, 0))
            padded[key] = pad(tensor) * weight_factor
        else:
            padded[key] = tensor * weight_factor
    return padded

def weighted_sum(agg_weights, client_weights, weight_factor):
    """执行权重的加权累加。"""
    for key in client_weights.keys():
        agg_weights[key] += client_weights[key] * weight_factor
    return agg_weights

def weighted_concat(agg_weights, client_weights, weight_factor, rank, heter, lora_r):
    """执行权重拼接（FLoRA stacking）。"""
    for key, tensor in client_weights.items():
        if "lora_A" in key:
            if heter and tensor.shape[0] == rank:
                agg_weights[key] = torch.cat(
                    [agg_weights[key], tensor * weight_factor], dim=0
                )
            elif not heter and tensor.shape[0] == lora_r:
                agg_weights[key] = torch.cat(
                    [agg_weights[key], tensor * weight_factor], dim=0
                )
        elif "lora_B" in key:
            if heter and tensor.shape[1] == rank:
                agg_weights[key] = torch.cat([agg_weights[key], tensor], dim=1)
            elif not heter and tensor.shape[1] == lora_r:
                agg_weights[key] = torch.cat([agg_weights[key], tensor], dim=1)
    return agg_weights

class RobustAggregator:
    """
    一个支持多种联邦学习聚合策略的类，包括鲁棒聚合方法。
    """

    def __init__(self, method: str = "fedavg", agg_args: Dict[str, Any] = {}):
        """
        初始化聚合器。

        Args:
            method (str): 要使用的聚合方法。
                支持: "fedavg", "krum", "multi-krum", "median",
                       "trimmed-mean", "geomed"。
            agg_args (Dict[str, Any]): 聚合方法所需的额外参数。
                - for "krum", "multi-krum": {"f": num_byzantine_clients}
                - for "multi-krum": {"m": num_to_select} (可选, 默认为 n-f)
                - for "trimmed-mean": {"beta": fraction_to_trim}
        """
        self.method = method.lower()
        self.agg_args = agg_args

        # 验证参数
        if self.method in ["krum", "multi-krum"] and "f" not in self.agg_args:
            raise ValueError(
                "Krum/Multi-Krum requires 'f' (number of Byzantine clients) in agg_args."
            )
        if self.method == "trimmed-mean" and "beta" not in self.agg_args:
            raise ValueError(
                "Trimmed-Mean requires 'beta' (fraction to trim) in agg_args."
            )
        if self.method == "dnc" and "m" not in self.agg_args:
            raise ValueError("DNC requires 'm' (est. malicious clients) in agg_args.")

    # --- 距离方向计算 ---
    def _heatmap_compute(
        self, all_client_weights: List[torch.Tensor], output_dir=None, epoch=None
    ):
        client_updates_vectors = [
                self._flatten_weights(cw) for cw in all_client_weights
            ]
        n = len(client_updates_vectors)

        # 计算所有客户端之间的距离矩阵
        distances = torch.zeros((n, n))
        cos_sim = torch.zeros((n, n))

        norms = [torch.norm(update, p=2) for update in client_updates_vectors]
        print(norms)
        for i in range(n):
            for j in range(i, n):
                dist = torch.norm(client_updates_vectors[i] - client_updates_vectors[j], p=2)
                distances[i, j] = distances[j, i] = dist
                dot_product = torch.dot(client_updates_vectors[i], client_updates_vectors[j])

                # 避免除以零
                norm_prod = norms[i] * norms[j]
                if norm_prod > 1e-6:  # 使用一个小阈值避免数值问题
                    similarity = dot_product / norm_prod
                else:
                    similarity = torch.tensor(1.0) if i == j else torch.tensor(0.0)

                cos_sim[i, j] = cos_sim[j, i] = similarity

        distances_list = distances.tolist()
        cos_sim_list = cos_sim.tolist()
        if output_dir is not None:
            output_dir = os.path.join(output_dir, 'metrics')
            os.makedirs(output_dir, exist_ok=True)
            distances_path = os.path.join(output_dir, f"{epoch}_distances.json")
            cos_sim_path = os.path.join(output_dir, f"{epoch}_cos_sim.json")
            with open(distances_path, 'w') as f:
                json.dump(distances_list, f, indent=4)
            print(f"Distances matrix (list) saved to: {distances_path}")

            # 保存 cos_sim
            with open(cos_sim_path, 'w') as f:
                json.dump(cos_sim_list, f, indent=4)
            print(f"Cos_sim matrix (list) saved to: {cos_sim_path}")

            plot_json_heatmaps(output_dir, 'cos_sim')
            plot_json_heatmaps(output_dir, 'distances')

        return

    # --- 辅助函数: 权重向量化 ---
    def _flatten_weights(self, state_dict: OrderedDict) -> torch.Tensor:
        """将模型的 state_dict 展平为一维向量。"""
        return torch.cat([p.detach().cpu().view(-1) for p in state_dict.values()])

    def _unflatten_weights(
        self, flat_tensor: torch.Tensor, template_dict: OrderedDict
    ) -> OrderedDict:
        """将一维向量恢复为模型的 state_dict 结构。"""
        new_state_dict = OrderedDict()
        start_idx = 0
        for key, tensor in template_dict.items():
            num_params = tensor.numel()
            new_state_dict[key] = flat_tensor[start_idx : start_idx + num_params].view(
                tensor.shape
            )
            start_idx += num_params
        return new_state_dict

    # --- 各种鲁棒聚合算法的实现 ---
    def _median_aggregate(self, client_updates: List[torch.Tensor]) -> torch.Tensor:
        """按元素计算中位数。"""
        stacked_updates = torch.stack(client_updates, dim=0)
        median_update, _ = torch.median(stacked_updates, dim=0)
        return median_update

    def _trimmed_mean_aggregate(
        self, client_updates: List[torch.Tensor]
    ) -> torch.Tensor:
        """执行裁剪平均。"""
        beta = self.agg_args["beta"]
        n_clients = len(client_updates)
        n_to_trim = int(n_clients * beta)
        if n_to_trim * 2 >= n_clients:
            raise ValueError("Cannot trim more than half of the clients.")

        stacked_updates = torch.stack(client_updates, dim=0)
        sorted_updates, _ = torch.sort(stacked_updates, dim=0)

        trimmed_updates = sorted_updates[n_to_trim : n_clients - n_to_trim]
        return torch.mean(trimmed_updates, dim=0)

    def _krum_aggregate(
        self, client_updates: List[torch.Tensor], multi_k: bool = False
    ) -> torch.Tensor:
        """执行 Krum 或 Multi-Krum 聚合。"""
        f = self.agg_args["f"]
        n = len(client_updates)
        if n <= f:
            raise ValueError(f"Number of clients ({n}) must be greater than f ({f}).")

        # 计算所有客户端之间的距离矩阵
        distances = torch.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                dist = torch.norm(client_updates[i] - client_updates[j], p=2)
                distances[i, j] = distances[j, i] = dist

        # 计算每个客户端的分数
        k = n - f - 2
        scores = torch.zeros(n)
        for i in range(n):
            sorted_dists, _ = torch.sort(distances[i])
            scores[i] = torch.sum(sorted_dists[1 : k + 2])  # 忽略与自身的距离

        if not multi_k:
            # Krum: 选择分数最低的一个
            best_idx = torch.argmin(scores)
            print(f"Krum: Choosing client_{best_idx}")
            return client_updates[best_idx]
        else:
            # Multi-Krum: 选择分数最低的 m 个进行平均
            m = self.agg_args.get("m", n - f)
            _, top_indices = torch.topk(scores, m, largest=False)
            print(f"Krum: Choosing clients[{top_indices}]")
            selected_updates = [client_updates[i] for i in top_indices]
            return torch.mean(torch.stack(selected_updates, dim=0), dim=0)

    def _geomed_aggregate(
        self, client_updates: List[torch.Tensor], max_iter=100, tol=1e-5
    ) -> torch.Tensor:
        """执行 Geometric Median 聚合。"""
        n = len(client_updates)
        stacked_updates = torch.stack(client_updates, dim=0)

        # 初始化为均值
        median_estimate = torch.mean(stacked_updates, dim=0)

        for _ in range(max_iter):
            prev_median = median_estimate.clone()

            # 计算距离和权重
            dists = torch.norm(stacked_updates - median_estimate, p=2, dim=1)
            # 避免除以零
            dists[dists == 0] = 1e-10
            weights = 1.0 / dists

            # 更新中位数
            median_estimate = torch.sum(
                torch.mul(stacked_updates, (weights / torch.sum(weights)).unsqueeze(1)),
                dim=0,
            )

            if torch.norm(median_estimate - prev_median) < tol:
                break

        return median_estimate

    def _dnc_aggregate(self, client_updates: List[torch.Tensor]) -> torch.Tensor:
        m = self.agg_args["m"]
        c = self.agg_args.get("c", 1.5)
        niters = self.agg_args.get("niters", 5)
        b = self.agg_args.get("b", 1000)

        n = len(client_updates)
        stacked_updates = torch.stack(client_updates, dim=0)
        d = stacked_updates.shape[1]
        b = min(b, d)

        indices_list = []
        for _ in range(niters):
            indices_r = torch.randperm(d)[:b]
            sub_updates = stacked_updates[:, indices_r]
            mu = torch.mean(sub_updates, dim=0)
            centered_updates = sub_updates - mu

            # 使用 torch.svd 计算主特征向量
            # 注意：如果是在 GPU 上，大数据量 SVD 可能较慢，可考虑使用 torch.svd_lowrank
            _, _, V = torch.svd(centered_updates)
            v = V[:, 0]

            scores = torch.square(torch.mv(centered_updates, v))
            num_to_keep = max(1, n - int(c * m))
            _, top_indices = torch.topk(scores, num_to_keep, largest=False)
            indices_list.append(set(top_indices.cpu().numpy().tolist()))

        final_indices = set.intersection(*indices_list)
        if not final_indices:
            final_indices = indices_list[-1]

        final_indices_tensor = torch.tensor(
            list(final_indices), device=stacked_updates.device
        )
        return torch.mean(
            torch.index_select(stacked_updates, 0, final_indices_tensor), dim=0
        )

    def _fedavg_aggregate(
        self,
        all_client_weights,
        selected_clients,
        local_dataset_len,
        stacking,
        lora_r,
        heter,
        local_ranks,
        zero_padding,
    ):
        """原始的 FedAvg 实现。"""
        # weights_array = F.normalize(
        #     torch.tensor(
        #         [local_dataset_len[cid] for cid in selected_clients],
        #         dtype=torch.float32,
        #     ),
        #     p=1,
        #     dim=0,
        # )
        weights_array = F.normalize(
            torch.tensor(
                [1 for _ in selected_clients],
                dtype=torch.float32,
            ),
            p=1,
            dim=0,
        )
        agg_weights = None
        max_lora = max(local_ranks.values()) if zero_padding and local_ranks else None

        for k, client_id in enumerate(selected_clients):
            client_weights = all_client_weights[k]
            weight_factor = weights_array[k]

            if stacking:  # --- FLoRA ---
                if zero_padding:
                    padded = apply_zero_padding(
                        client_weights, local_ranks[client_id], max_lora, weight_factor
                    )
                    if agg_weights is None:
                        agg_weights = padded
                    else:
                        agg_weights = weighted_sum(agg_weights, padded, 1.0)
                else:
                    if agg_weights is None:
                        agg_weights = {
                            key: tensor * weight_factor
                            for key, tensor in client_weights.items()
                        }
                    else:
                        agg_weights = weighted_concat(
                            agg_weights,
                            client_weights,
                            weight_factor,
                            local_ranks[client_id],
                            heter,
                            lora_r,
                        )
            else:  # --- FedIT / Standard FedAvg ---
                if zero_padding:
                    padded = apply_zero_padding(
                        client_weights, local_ranks[client_id], max_lora, weight_factor
                    )
                    if agg_weights is None:
                        agg_weights = padded
                    else:
                        agg_weights = weighted_sum(agg_weights, padded, 1.0)
                else:
                    if agg_weights is None:
                        agg_weights = {
                            key: tensor * weight_factor
                            for key, tensor in client_weights.items()
                        }
                    else:
                        agg_weights = weighted_sum(
                            agg_weights, client_weights, weight_factor
                        )

        return agg_weights

    def aggregate(
        self,
        model,
        selected_clients,
        output_dir,
        local_dataset_len,
        epoch,
        stacking,
        lora_r,
        heter,
        local_ranks,
        zero_padding,
        config=None,
        has_attacked_id=None,
        attacker_set=None,
        attacker_seed=None,
    ):
        """
        执行联邦聚合的核心函数。
        """
        # 1. 加载所有客户端的权重
        all_client_weights = [
            load_client_weights(output_dir, epoch, cid, attacker_set, has_attacked_id, attacker_seed)
            for cid in selected_clients
        ]
        check = check_weights_key_order(all_client_weights)
        if check:
            print('Correct!!!')
        else:
            print('Wrong!!!')
            raise TypeError('Dict Key does not match!')
        self._heatmap_compute(all_client_weights, output_dir, epoch)

        agg_weights = None

        # 2. 根据选择的方法进行聚合
        if self.method == "fedavg":
            agg_weights = self._fedavg_aggregate(
                all_client_weights,
                selected_clients,
                local_dataset_len,
                stacking,
                lora_r,
                heter,
                local_ranks,
                zero_padding,
            )
        else:
            # --- 对于鲁棒聚合，我们假设同构模型 (无 padding/stacking) ---
            if stacking or zero_padding:
                print(
                    f"Warning: Robust aggregation method '{self.method}' currently does not support FLoRA stacking or zero padding. Aggregating in standard mode."
                )

            # 将所有权重展平为向量
            client_updates_vectors = [
                self._flatten_weights(cw) for cw in all_client_weights
            ]

            # 调用相应的聚合规则
            if self.method == "median":
                aggregated_vector = self._median_aggregate(client_updates_vectors)
            elif self.method == "trimmed-mean":
                aggregated_vector = self._trimmed_mean_aggregate(client_updates_vectors)
            elif self.method == "krum":
                aggregated_vector = self._krum_aggregate(
                    client_updates_vectors, multi_k=False
                )
            elif self.method == "multi-krum":
                aggregated_vector = self._krum_aggregate(
                    client_updates_vectors, multi_k=True
                )
            elif self.method == "geomed":
                aggregated_vector = self._geomed_aggregate(client_updates_vectors)
            elif self.method == "dnc":
                aggregated_vector = self._dnc_aggregate(client_updates_vectors)
            elif self.method in ["foolsgold"]:
                raise NotImplementedError(
                    f"Aggregation method '{self.method}' is not implemented yet."
                )
            else:
                raise ValueError(f"Unknown aggregation method: {self.method}")

            # 将聚合后的向量恢复为 state_dict
            agg_weights = self._unflatten_weights(
                aggregated_vector, all_client_weights[0]
            )

        # 3. 更新或保存全局模型
        if stacking and self.method == "fedavg":  # 只有 FedAvg 的 FLoRA 模式需要保存
            torch.save(
                agg_weights, os.path.join(output_dir, str(epoch), AGG_MODEL_FILENAME)
            )
            return model
        else:
            if not config:
                raise TypeError("Cannot set peft state dict to non-peft model")
            # 确保模型是 PEFT 模型
            # if not hasattr(model, "peft_config"):
            #     print('Has not peft_config')
            model = get_peft_model(model, config)
            set_peft_model_state_dict(model, agg_weights, "default")
            return model
