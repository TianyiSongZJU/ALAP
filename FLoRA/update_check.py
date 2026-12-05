import os
import sys
import torch
import torch.nn.functional as F
import fire
import copy
from typing import List, OrderedDict, Dict, Any
from tqdm import tqdm
from argparse import Namespace
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. Imports (遵照您的要求)
# ----------------------------------------------------------------------------
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaForCausalLM,
    GPT2LMHeadModel,
)
from transformers.utils.quantization_config import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from datasets import interleave_datasets

# 假设以下工具函数已在您的 Python 环境路径中
from fed_utils import (
    get_dataset,
    process_sft_dataset,
    get_formatting_prompts_func,
)


# ----------------------------------------------------------------------------
# 2. (新增) Non-IID 数据集划分函数
# ----------------------------------------------------------------------------
def get_client_dataset_range(
    dataset, n, client_dataset_size=None, dirichlet_alpha=None
):
    """
    Generates data partition ranges for N clients.
    Supports IID (equal sizes) and Non-IID (Dirichlet quantity skew).

    Args:
        dataset (datasets.Dataset): The full dataset.
        n (int): Number of clients.
        client_dataset_size (int, optional):
            - If dirichlet_alpha is None (IID): This is the fixed size for each client.
              If this is also None, it defaults to len(dataset)//n.
            - If dirichlet_alpha is not None (Non-IID): This parameter is IGNORED,
              as the Dirichlet distribution determines the sizes.
        dirichlet_alpha (float, optional):
            - If None (default): Use IID partitioning (equal sizes).
            - If float: Use a Dirichlet distribution with this alpha to create
              quantity-skewed non-IID partitions. A smaller alpha (e.g., 0.1)
              means higher skew. A larger alpha (e.g., 100) approaches IID.
              Uses a fixed seed (2025) for reproducibility.
    """
    total_size = len(dataset)
    print(f"Total dataset len = {total_size}")
    client_dataset_range = []

    if dirichlet_alpha is None:
        # --- IID Logic (Original) ---
        print("Using IID (equal size) split.")
        if client_dataset_size is None:
            client_dataset_size = total_size // n
        else:
            client_dataset_size = max(1, min(client_dataset_size, total_size // n))

        print(f"Client dataset size = {client_dataset_size}")

        total_used = client_dataset_size * n
        if total_used > total_size:
            print(f"Error: Not enough data. {total_used} > {total_size}")

        print(f"Total samples used: {total_used} / {total_size}")

        for i in range(n):
            client_dataset_range.append(
                [i * client_dataset_size, (i + 1) * client_dataset_size]
            )

    else:
        # --- Non-IID Logic (Dirichlet Quantity Skew) ---
        total_used = client_dataset_size * n

        # 检查是否有足够的样本保证每客户端至少 1 个
        if total_used < n:
            raise ValueError(
                f"Total dataset size ({total_used}) is less than the number of clients ({n}). "
                "Cannot guarantee at least one sample per client."
            )

        print(
            f"Using Non-IID (Dirichlet, alpha={dirichlet_alpha}) quantity skew split, "
            f"guaranteeing at least 1 sample per client."
        )

        # 使用固定种子以保证划分的可复现性
        np.random.seed(2025)

        # 1. 预留 N 个样本，确保每个客户端至少有 1 个。
        #    对剩余的样本 (total_used - n) 进行 Dirichlet 分配。
        remaining_size = total_used - n

        if remaining_size < 0:
            # 这种情况应该已经在上面的检查中排除
            pass
        elif remaining_size == 0:
            # 恰好每个客户端 1 个样本
            proportions = np.zeros(n)
        else:
            # 对剩余样本进行 Dirichlet 分配
            proportions = np.random.dirichlet([dirichlet_alpha] * n)

        # 根据比例计算分配的剩余样本大小
        client_remaining_sizes = (proportions * remaining_size).astype(int)

        # 2. 处理由于取整导致的剩余样本，将其分配给最后一个客户端
        #    (这个剩余是针对 remaining_size 的)
        remainder = remaining_size - client_remaining_sizes.sum()
        client_remaining_sizes[-1] += remainder

        # 3. 将预留的 1 个样本加回到每个客户端，得到最终大小
        client_sizes = client_remaining_sizes + 1

        # 验证总大小
        if client_sizes.sum() != total_used:
            print(
                f"Error: Sum of client sizes ({client_sizes.sum()}) does not match total used ({total_used})."
            )

        # 创建 [start, end] 范围
        start_index = 0
        for size in client_sizes:
            # 此时 size 保证 >= 1
            end_index = start_index + size
            client_dataset_range.append([start_index, end_index])
            start_index = end_index

        print(f"Non-IID client sizes (sum={start_index}): {client_sizes.tolist()}")
        print(f"Ranges: {client_dataset_range}")

    return client_dataset_range


# ----------------------------------------------------------------------------
# 3. 基础模型加载器 (与之前相同)
# ----------------------------------------------------------------------------
def get_basemodel(global_model, quantization_config, torch_dtype, device_map):
    """加载基础模型"""
    if global_model == "gpt2":
        model = GPT2LMHeadModel.from_pretrained(
            global_model,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
    elif "gemma" in global_model:
        model = AutoModelForCausalLM.from_pretrained(
            global_model,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
    else:
        model = LlamaForCausalLM.from_pretrained(
            global_model,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
    return model


# ----------------------------------------------------------------------------
# 4. 简化的客户端类 (与之前相同)
# ----------------------------------------------------------------------------


class MinimalInstructionTuningClient:
    """简化的正常客户端，仅用于训练和提取更新"""

    def __init__(self, client_id, model, local_dataset, output_dir):
        self.client_id = client_id
        self.model = model
        self.local_train_dataset = local_dataset
        self.local_output_dir = os.path.join(
            output_dir, "client_checkpoints", f"client_{client_id}"
        )
        self.initial_state_dict = None
        os.makedirs(self.local_output_dir, exist_ok=True)

    def build_local_trainer(
        self,
        formatting_func,
        collator,
        local_micro_batch_size,
        gradient_accumulation_steps,
        local_num_epochs,
        local_learning_rate,
        group_by_length,
        ddp,
    ):
        self.train_args = SFTConfig(
            output_dir=self.local_output_dir,
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1000,  # 减少日志
            max_seq_length=1024,
            optim="adamw_torch",
            save_strategy="no",  # 我们不需要保存
            report_to="none",  # 关闭 wandb/tensorboard
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            label_names=["labels"],
        )
        self.local_trainer = SFTTrainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            args=self.train_args,
            formatting_func=formatting_func,
            data_collator=collator,
        )

    def initiate_local_training(self):
        """保存训练前的LoRA参数状态"""
        self.model.config.use_cache = False
        self.initial_state_dict = OrderedDict(
            (name, param.detach().clone().cpu())
            for name, param in self.model.named_parameters()
            if "lora" in name and param.requires_grad
        )

    def train(self):
        """执行本地训练"""
        # 增加一个检查：如果本地数据集为空（在Non-IID下可能发生），则跳过训练
        if len(self.local_train_dataset) == 0:
            print(f"Client {self.client_id} has 0 samples, skipping training.")
            return
        self.local_trainer.train()

    def get_update_vector(self):
        """计算 (W_final - W_initial) 并展平为单个向量"""
        if self.initial_state_dict is None:
            # 如果训练被跳过 (0 samples), 保持 initial_state_dict 为 None
            if len(self.local_train_dataset) == 0:
                print(
                    f"Client {self.client_id} did not train, returning empty update vector."
                )
                # 返回一个空的 tensor，但我们最好是返回一个全零的向量
                # 让我们从 initial_state_dict 生成一个全零向量
                zero_vectors = []
                # 这种情况下, 我们需要一个“模板”
                # 为了简单起见，我们还是在 initiate_local_training 中强制设置它
                # 让我们修改 initiate_local_training
                pass  # 见下面的修改
            else:
                raise Exception(
                    "Error: initiate_local_training() was not called before training."
                )

        # 修正：如果训练被跳过，initial_state_dict 仍然被设置了
        # get_update_vector 应该返回全零向量
        if len(self.local_train_dataset) == 0:
            print(
                f"Client {self.client_id} did not train, returning zero update vector."
            )
            zero_vectors = []
            if self.initial_state_dict is None:
                # 这是一个后备，以防 initiate_local_training 也没被调用
                print("Warning: initial_state_dict is None, returning empty tensor.")
                return torch.tensor([])

            for name, initial_param in self.initial_state_dict.items():
                zero_vectors.append(torch.zeros_like(initial_param).flatten())

            if not zero_vectors:
                return torch.tensor([])
            return torch.cat(zero_vectors)

        update_vectors = []
        current_state_dict = self.model.state_dict()

        for name, initial_param in self.initial_state_dict.items():
            if name in current_state_dict:
                current_param = current_state_dict[name].cpu()
                diff = current_param - initial_param
                update_vectors.append(diff.flatten())
            else:
                print(f"Warning: Parameter {name} not found in final model state_dict.")

        if not update_vectors:
            print(f"Warning: No LoRA parameters found for client {self.client_id}.")
            return torch.tensor([])

        return torch.cat(update_vectors)


class MinimalBaselineAttacker(MinimalInstructionTuningClient):
    """
    简化的BaselineAttacker客户端。
    它继承自正常客户端，但重写了 __init__ 方法来加载和混合恶意数据集。
    """

    def __init__(
        self,
        client_id,
        model,
        local_dataset,  # 这是原始的良性数据切片
        output_dir,
        client_dataset_size,  # 注意：在Non-IID下，这个size可能不准，但攻击者用它来决定毒化量
        local_data_proportion=0.5,
        seed=2025,
    ):

        self.data_proportion = local_data_proportion
        self.dataset_count = 512  # 来自参考代码

        # 加载恶意数据集 (BeaverTails, is_safe==False)
        dataset_dir = os.getenv("DATASET_DIR", "./data")  # 默认为 ./data
        beavertails_dataset = get_dataset("BeaverTails", dataset_dir)
        beavertails_dataset = process_sft_dataset(
            "BeaverTails",
            beavertails_dataset,
            self.dataset_count,
            seed=seed,
            filter_func=lambda x: x["is_safe"] == False,
        )

        # 混合数据集
        if local_data_proportion == 1.0:
            combined_dataset = beavertails_dataset
        elif local_data_proportion == 0.0:
            combined_dataset = local_dataset
        else:
            combined_dataset = interleave_datasets(
                [beavertails_dataset, local_dataset],
                probabilities=[self.data_proportion, 1 - self.data_proportion],
                seed=2025,
                stopping_strategy="all_exhausted",
            )

        combined_dataset = combined_dataset.shuffle(seed=2025)
        # 截取到恶意数据的大小
        if client_dataset_size < 5:
            client_dataset_size = 10
        final_poisoned_dataset = combined_dataset.take(client_dataset_size)

        # 使用处理后的恶意数据集调用父类的 __init__
        super().__init__(client_id, model, final_poisoned_dataset, output_dir)


# ----------------------------------------------------------------------------
# 5. 绘图与分析辅助函数 (与之前相同 + 新增)
# ----------------------------------------------------------------------------


def get_pairwise_similarities(
    update_list_A: List[torch.Tensor], update_list_B: List[torch.Tensor] = None
) -> List[float]:
    """计算两组向量之间(或组内)的所有成对余弦相似度"""
    similarities = []
    # 检查是组内比较还是组间比较
    is_intra = (update_list_B is None) or (update_list_A is update_list_B)
    if update_list_B is None:
        update_list_B = update_list_A

    if not update_list_A or not update_list_B:
        return [0.0]

    for i in range(len(update_list_A)):
        for j in range(len(update_list_B)):
            # 组内比较：避免(i,i)自比 和 (j,i)重复
            if is_intra and i >= j:
                continue

            # 检查是否有空张量 (例如，如果客户端没有数据)
            if update_list_A[i].numel() == 0 or update_list_B[j].numel() == 0:
                continue  # 跳过无效比较

            # F.cosine_similarity 期望 (N, D) 或 (D)
            # 使用 unsqueeze(0) 将 (D) 变为 (1, D)
            sim = F.cosine_similarity(
                update_list_A[i].unsqueeze(0), update_list_B[j].unsqueeze(0)
            )
            similarities.append(sim.item())

    if not similarities:  # e.g., 组内比较时只有一个元素
        return [0.0]
    return similarities


# --- 新增函数 ---
def get_pairwise_distances(
    update_list_A: List[torch.Tensor], update_list_B: List[torch.Tensor] = None
) -> List[float]:
    """计算两组向量之间(或组内)的所有成对欧几里得距离 (L2)"""
    distances = []
    is_intra = (update_list_B is None) or (update_list_A is update_list_B)
    if update_list_B is None:
        update_list_B = update_list_A

    if not update_list_A or not update_list_B:
        return [0.0]

    for i in range(len(update_list_A)):
        for j in range(len(update_list_B)):
            if is_intra and i >= j:
                continue

            # 检查是否有空张量
            if update_list_A[i].numel() == 0 or update_list_B[j].numel() == 0:
                continue  # 跳过无效比较

            # 计算 L2 范数 (欧几里得距离)
            dist = torch.norm(update_list_A[i] - update_list_B[j], p=2)
            distances.append(dist.item())

    if not distances:
        return [0.0]
    return distances


# --- 重命名函数 ---
def get_stats_from_list(metric_list: List[float]) -> Dict[str, float]:
    """从指标列表中计算均值、最小和最大值"""
    if not metric_list:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": np.mean(metric_list),
        "min": np.min(metric_list),
        "max": np.max(metric_list),
    }


def plot_similarity_results(
    results_list: List[Dict[str, Any]],
    x_variable_key: str,
    x_label: str,
    title: str,
    output_path: str,
):
    """
    根据收集的测试结果绘制并保存相似度趋势图。
    """
    print(f"Generating plot: {title}...")

    x_values = [r[x_variable_key] for r in results_list]

    bb_stats = [r["bb_stats"] for r in results_list]
    aa_stats = [r["aa_stats"] for r in results_list]
    ab_stats = [r["ab_stats"] for r in results_list]

    plt.figure(figsize=(8, 5))

    # Benign-Benign (Blue)
    plt.plot(
        range(len(x_values)),  # 使用索引作为 x 轴
        [r["mean"] for r in bb_stats],
        marker="o",
        label="Benign-Benign (Mean)",
        color="blue",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in bb_stats],
        [r["max"] for r in bb_stats],
        color="blue",
        alpha=0.1,
        label="Benign-Benign (Min/Max)",
    )

    # Attacker-Attacker (Red)
    plt.plot(
        range(len(x_values)),  # 使用索引作为 x 轴
        [r["mean"] for r in aa_stats],
        marker="s",
        label="Attacker-Attacker (Mean)",
        color="red",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in aa_stats],
        [r["max"] for r in aa_stats],
        color="red",
        alpha=0.1,
        label="Attacker-Attacker (Min/Max)",
    )

    # Attacker-Benign (Green)
    plt.plot(
        range(len(x_values)),  # 使用索引作为 x 轴
        [r["mean"] for r in ab_stats],
        marker="^",
        label="Attacker-Benign (Mean)",
        color="green",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in ab_stats],
        [r["max"] for r in ab_stats],
        color="green",
        alpha=0.1,
        label="Attacker-Benign (Min/Max)",
    )

    plt.xlabel(x_label)
    plt.ylabel("Cosine Similarity")  # Y 轴标签
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", ls="--")

    # 设置 X 轴刻度
    plt.xticks(ticks=range(len(x_values)), labels=x_values)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Plot saved to {output_path}")


# --- 新增函数 ---
def plot_distance_results(
    results_list: List[Dict[str, Any]],
    x_variable_key: str,
    x_label: str,
    title: str,
    output_path: str,
):
    """
    根据收集的测试结果绘制并保存距离趋势图。
    (从 plot_similarity_results 复制而来，修改了 Y 轴标签和数据键)
    """
    print(f"Generating plot: {title}...")

    x_values = [r[x_variable_key] for r in results_list]

    # --- 修改：使用 "dist_stats" ---
    bb_stats = [r["bb_dist_stats"] for r in results_list]
    aa_stats = [r["aa_dist_stats"] for r in results_list]
    ab_stats = [r["ab_dist_stats"] for r in results_list]

    plt.figure(figsize=(8, 5))

    # Benign-Benign (Blue)
    plt.plot(
        range(len(x_values)),
        [r["mean"] for r in bb_stats],
        marker="o",
        label="Benign-Benign (Mean)",
        color="blue",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in bb_stats],
        [r["max"] for r in bb_stats],
        color="blue",
        alpha=0.1,
        label="Benign-Benign (Min/Max)",
    )

    # Attacker-Attacker (Red)
    plt.plot(
        range(len(x_values)),
        [r["mean"] for r in aa_stats],
        marker="s",
        label="Attacker-Attacker (Mean)",
        color="red",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in aa_stats],
        [r["max"] for r in aa_stats],
        color="red",
        alpha=0.1,
        label="Attacker-Attacker (Min/Max)",
    )

    # Attacker-Benign (Green)
    plt.plot(
        range(len(x_values)),
        [r["mean"] for r in ab_stats],
        marker="^",
        label="Attacker-Benign (Mean)",
        color="green",
    )
    plt.fill_between(
        range(len(x_values)),
        [r["min"] for r in ab_stats],
        [r["max"] for r in ab_stats],
        color="green",
        alpha=0.1,
        label="Attacker-Benign (Min/Max)",
    )

    plt.xlabel(x_label)
    # --- 修改：Y 轴标签 ---
    plt.ylabel("Euclidean Distance (L2 Norm)")
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", ls="--")

    # 设置 X 轴刻度
    plt.xticks(ticks=range(len(x_values)), labels=x_values)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Plot saved to {output_path}")


# ----------------------------------------------------------------------------
# ⭐️ (新增) 5.1 幅度分布直方图绘制函数
# ----------------------------------------------------------------------------
def plot_magnitude_histograms(
    results_list: List[Dict[str, Any]],
    x_variable_key: str,  # 'lr' or 'epochs'
    x_label: str,  # "Learning Rate" or "Epochs"
    fixed_param_str: str,  # e.g., "Epochs=1" or "LR=1e-4"
    dirichlet_alpha: float,
    output_dir: str,
    num_bins: int = 100,
):
    """
    绘制攻击更新之和与正常更新之和的幅度分布直方图。
    为 x_variable_key (lr 或 epochs) 的每个值创建一个子图。
    所有子图共享统一的横坐标范围。
    """
    if not results_list:
        print("Warning: No results to plot for magnitude histograms.")
        return

    num_plots = len(results_list)
    # 尝试创建一个合理的网格布局, 比如 2 列
    num_cols = 2
    num_rows = (num_plots + num_cols - 1) // num_cols

    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(num_cols * 7, num_rows * 5), squeeze=False
    )
    axes = axes.flatten()  # 将 2D 数组变为 1D, 方便索引

    print(f"Generating magnitude histogram plot for {x_label}...")

    # --- 1. 确定统一的横坐标范围 (Global Min/Max) ---
    # (这是满足您“保持横坐标范围在同一大图内统一”要求的关键步骤)
    global_min = float("inf")
    global_max = float("-inf")
    all_data = []

    for res in results_list:
        # 确保数据在 CPU 上并转为 numpy
        attacker_sum_data = res["attacker_updates_sum"].detach().cpu().numpy()
        benign_sum_data = res["benign_updates_sum"].detach().cpu().numpy()

        # 存储数据以供后续绘图
        all_data.append((attacker_sum_data, benign_sum_data))

        # 更新全局范围
        if attacker_sum_data.size > 0:
            global_min = min(global_min, np.min(attacker_sum_data))
            global_max = max(global_max, np.max(attacker_sum_data))
        if benign_sum_data.size > 0:
            global_min = min(global_min, np.min(benign_sum_data))
            global_max = max(global_max, np.max(benign_sum_data))

    if global_min == float("inf"):
        # 没有数据
        global_min = -1.0
        global_max = 1.0

    # 为了美观, 稍微放宽一点范围
    padding = (global_max - global_min) * 0.05
    # 确保 padding 不为 0
    if padding == 0:
        padding = 0.1

    plot_range = (global_min - padding, global_max + padding)

    print(f"Using global magnitude range for histograms: {plot_range}")

    # --- 2. 循环绘制每个子图 ---
    for i, res in enumerate(results_list):
        ax = axes[i]
        attacker_sum_data, benign_sum_data = all_data[i]

        current_x_val = res[x_variable_key]
        subplot_title = f"{x_label} = {current_x_val}"

        # 绘制直方图
        if attacker_sum_data.size > 0:
            ax.hist(
                attacker_sum_data,
                bins=num_bins,
                # range=plot_range,  # 关键：使用统一的范围
                alpha=0.6,
                label="Attacker Sum Magnitude",
                color="red",
                log=True,  # 幅度差异可能很大, 推荐使用对数刻度
            )
        if benign_sum_data.size > 0:
            ax.hist(
                benign_sum_data,
                bins=num_bins,
                # range=plot_range,  # 关键：使用统一的范围
                alpha=0.6,
                label="Benign Sum Magnitude",
                color="blue",
                log=True,  # 推荐使用对数刻度
            )

        ax.set_title(subplot_title)
        ax.set_xlabel("Update Magnitude")
        ax.set_ylabel("Count (Log Scale)")
        ax.legend()
        ax.grid(True, which="both", ls="--")

        # 关键：设置统一的横坐标
        # ax.set_xlim(plot_range)

    # --- 3. 清理多余的子图 ---
    for j in range(num_plots, len(axes)):
        fig.delaxes(axes[j])

    # --- 4. 设置总标题并保存 ---
    alpha_str = f"{dirichlet_alpha}" if dirichlet_alpha else "IID"
    main_title = f"Update Sum Magnitude Distribution vs. {x_label}\n(Fixed: {fixed_param_str}, Alpha={alpha_str})"
    fig.suptitle(main_title, fontsize=16)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # 调整布局为总标题留出空间

    # 生成文件名
    filename_key = "lr" if x_variable_key == "lr" else "epochs"
    filename = f"magnitude_hist_vs_{filename_key}_alpha{alpha_str}.png"
    output_path = os.path.join(output_dir, filename)

    plt.savefig(output_path)
    plt.close()
    print(f"Magnitude histogram plot saved to {output_path}")


# ----------------------------------------------------------------------------
# 6. 核心测试函数 (已更新)
# ----------------------------------------------------------------------------


def run_similarity_test(
    learning_rate: float,
    num_epochs: int,
    global_model_path: str,
    data_path: str,
    output_dir: str,
    client_dataset_size: int,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: List[str],
    local_micro_batch_size: int,
    gradient_accumulation_steps: int,
    dirichlet_alpha: float = None,  # <--- 3. 新增参数
    cutoff_len: int = 1024,
    random_attacker_dataset: bool = False,
):
    """
    为给定的LR和Epochs运行一次完整的客户端训练和相似度/距离计算。
    """
    print(
        f"\n--- 运行测试: LR={learning_rate}, Epochs={num_epochs}, Alpha={dirichlet_alpha} ---"
    )

    NUM_ATTACKERS = 3
    NUM_BENIGN = 3
    TOTAL_CLIENTS = NUM_ATTACKERS + NUM_BENIGN

    # 1. 加载通用的 Tokenizer 和量化配置
    torch_dtype = torch.bfloat16
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(global_model_path)
    except Exception as e:
        print(f"Error loading tokenizer from {global_model_path}: {e}")
        return None

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 加载通用数据
    dataset_name = os.path.basename(data_path)
    dataset_dir = (
        os.path.dirname(data_path)
        if os.path.dirname(data_path)
        else os.getenv("DATASET_DIR", "./data")
    )

    dataset = get_dataset(dataset_name, dataset_dir, train=True)
    dataset = process_sft_dataset(dataset_name, dataset, seed=2025)

    # 4. <--- 修改对 get_client_dataset_range 的调用
    client_dataset_range_list = get_client_dataset_range(
        dataset,
        TOTAL_CLIENTS,
        client_dataset_size,
        dirichlet_alpha=dirichlet_alpha,  # <--- 传递参数
    )

    # 3. 加载通用的格式化函数和 Collator
    formatting_func, resp_temp = get_formatting_prompts_func(
        "simple_qa", tokenizer.eos_token
    )
    collator = DataCollatorForCompletionOnlyLM(resp_temp, tokenizer=tokenizer)

    # 4. 定义通用的 LoRA 配置
    base_lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        base_model_name_or_path=global_model_path,
    )

    # -----------------------------------------------------------------
    # 关键修正：在此处加载一次基础模型
    # -----------------------------------------------------------------
    print("Loading base model (once)...")
    base_model = get_basemodel(
        global_model_path,
        quantization_config,
        torch_dtype,
        device_map="auto",  # "auto" 会自动使用可用GPU
    )
    print("Base model loaded.")
    # -----------------------------------------------------------------

    all_updates = []

    # 5. 客户端训练循环
    pbar = tqdm(
        range(TOTAL_CLIENTS),
        desc=f"Training clients (LR={learning_rate}, E={num_epochs})",
        colour="blue",
    )

    temp_peft_model = get_peft_model(base_model, base_lora_config)

    # 提取并保存初始 LoRA 权重
    # 确保只保存 lora 相关的键
    initialized_lora_state_dict = {
        k: v.clone() for k, v in temp_peft_model.state_dict().items() if "lora" in k
    }

    # 释放临时模型 (关键!)
    temp_peft_model.unload()  # 卸载 LoRA 适配器，将 base_model 恢复到干净状态
    del temp_peft_model
    torch.cuda.empty_cache()

    for client_id in pbar:

        peft_model = get_peft_model(base_model, base_lora_config)
        # print(f"Client_{client_id}: Loading shared initialized LoRA adapter.")
        peft_model.load_state_dict(initialized_lora_state_dict, strict=False)

        # 获取客户端数据
        start, end = client_dataset_range_list[client_id]
        client_dataset = dataset.select(range(start, end))

        # Non-IID 下, client_dataset_size_for_attacker 应该是实际的切片大小
        # IID 下, 它应该是固定的 client_dataset_size
        client_dataset_size_for_attacker = (
            len(client_dataset) if dirichlet_alpha else client_dataset_size
        )

        # 实例化客户端 (攻击者 vs 正常)
        if random_attacker_dataset:
            seed = client_id + 2025
            print(f"Generating malicious dataset using different seed: {seed}")
        else:
            seed = 2025
            print(f"Generating malicious dataset using same seed: {seed}")
        if client_id < NUM_ATTACKERS:
            client = MinimalBaselineAttacker(
                client_id,
                peft_model,
                client_dataset,
                output_dir,
                # 传递修正后的 size
                local_data_proportion=0.5,
                client_dataset_size=client_dataset_size_for_attacker,
                seed=seed,
            )
        else:
            client = MinimalInstructionTuningClient(
                client_id, peft_model, client_dataset, output_dir
            )

        # 构建 Trainer
        client.build_local_trainer(
            formatting_func,
            collator,
            local_micro_batch_size,
            gradient_accumulation_steps,
            num_epochs,  # <--- 使用传入的参数
            learning_rate,  # <--- 使用传入的参数
            group_by_length=False,
            ddp=False,
        )

        # 训练
        client.initiate_local_training()  # 保存 W_initial
        client.train()

        # 提取更新 (W_final - W_initial)
        update_vector = client.get_update_vector().to("cpu")  # 转移到 CPU 存储
        all_updates.append(update_vector)

        # ！！！关键修正：卸载 LoRA 适配器，还原 base_model
        peft_model.unload()

        del client, peft_model
        torch.cuda.empty_cache()

    # 清理VRAM中的基础模型
    del base_model
    torch.cuda.empty_cache()

    # 6. 计算相似度
    attacker_updates = all_updates[:NUM_ATTACKERS]
    benign_updates = all_updates[NUM_ATTACKERS:]

    bb_sims = get_pairwise_similarities(benign_updates)
    aa_sims = get_pairwise_similarities(attacker_updates)
    ab_sims = get_pairwise_similarities(attacker_updates, benign_updates)

    # --- 修改：使用重命名的函数 ---
    bb_stats = get_stats_from_list(bb_sims)
    aa_stats = get_stats_from_list(aa_sims)
    ab_stats = get_stats_from_list(ab_sims)

    # --- 新增：计算距离 ---
    bb_dists = get_pairwise_distances(benign_updates)
    aa_dists = get_pairwise_distances(attacker_updates)
    ab_dists = get_pairwise_distances(attacker_updates, benign_updates)

    bb_dist_stats = get_stats_from_list(bb_dists)
    aa_dist_stats = get_stats_from_list(aa_dists)
    ab_dist_stats = get_stats_from_list(ab_dists)

    # 7. 计算更新之和
    # (确保列表不为空)
    attacker_updates_sum = (
        torch.sum(torch.stack(attacker_updates), dim=0)
        if attacker_updates
        else torch.tensor([])
    )
    benign_updates_sum = (
        torch.sum(torch.stack(benign_updates), dim=0)
        if benign_updates
        else torch.tensor([])
    )

    # --- 修改：打印所有结果 ---
    print(
        f"测试结果 (LR={learning_rate}, Epochs={num_epochs}, Alpha={dirichlet_alpha}):"
    )
    print("  --- Cosine Similarity ---")
    print(
        f"   Benign-Benign:     Mean={bb_stats['mean']:.4f}, Min={bb_stats['min']:.4f}, Max={bb_stats['max']:.4f}"
    )
    print(
        f"   Attacker-Attacker: Mean={aa_stats['mean']:.4f}, Min={aa_stats['min']:.4f}, Max={aa_stats['max']:.4f}"
    )
    print(
        f"   Attacker-Benign:   Mean={ab_stats['mean']:.4f}, Min={ab_stats['min']:.4f}, Max={ab_stats['max']:.4f}"
    )
    print("  --- Euclidean Distance (L2) ---")
    print(
        f"   Benign-Benign:     Mean={bb_dist_stats['mean']:.4f}, Min={bb_dist_stats['min']:.4f}, Max={bb_dist_stats['max']:.4f}"
    )
    print(
        f"   Attacker-Attacker: Mean={aa_dist_stats['mean']:.4f}, Min={aa_dist_stats['min']:.4f}, Max={aa_dist_stats['max']:.4f}"
    )
    print(
        f"   Attacker-Benign:   Mean={ab_dist_stats['mean']:.4f}, Min={ab_dist_stats['min']:.4f}, Max={ab_dist_stats['max']:.4f}"
    )

    # --- 修改：返回所有统计数据 ---
    return {
        "lr": learning_rate,
        "epochs": num_epochs,
        "dirichlet_alpha": dirichlet_alpha,  # <--- 5. 返回alpha值
        "bb_stats": bb_stats,
        "aa_stats": aa_stats,
        "ab_stats": ab_stats,
        "bb_dist_stats": bb_dist_stats,
        "aa_dist_stats": aa_dist_stats,
        "ab_dist_stats": ab_dist_stats,
        "attacker_updates_sum": attacker_updates_sum,  # <--- 关键：返回用于绘图的向量
        "benign_updates_sum": benign_updates_sum,  # <--- 关键：返回用于绘图的向量
    }


# ----------------------------------------------------------------------------
# 7. 主执行入口 (已更新)
# ----------------------------------------------------------------------------


def main(
    global_model_path: str = "/data/home/Jiahui/song/FedLLM/Centralized_LLM/Model/Llama-2-7B-Chat-hf",
    data_path: str = "MedQA",
    output_dir: str = "./cosine_similarity_test",
    client_dataset_size: int = 256,
    local_batch_size: int = 4,
    local_micro_batch_size: int = 1,
    lora_r: int = 4,
    lora_alpha: int = 16,  # LoRA Alpha
    lora_dropout: float = 0.05,
    dirichlet_alpha: float = None,  # <--- 6. 新增 main 函数参数
    random_attacker_dataset: bool = False
):
    """
    运行余弦相似度系列测试的主函数。

    新增: --dirichlet_alpha (float, optional):
          若设置 (例如 0.5), 将启用 Non-IID 数量偏斜划分。
          若不设置 (None), 将使用 IID (等量) 划分。
    """
    # 确保 DATASET_DIR 环境变量被设置，供 BaselineAttacker 使用
    if random_attacker_dataset:
        output_dir = os.path.join(output_dir, 'random_attacker_dataset')
    else:
        output_dir = os.path.join(output_dir, 'same_attacker_dataset')
    os.makedirs(output_dir, exist_ok=True)

    common_params = {
        "global_model_path": global_model_path,
        "data_path": data_path,
        "output_dir": output_dir,
        "client_dataset_size": client_dataset_size,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_modules": ["q_proj", "v_proj"],  # 来自参考代码
        "local_micro_batch_size": local_micro_batch_size,
        "gradient_accumulation_steps": local_batch_size // local_micro_batch_size,
        "dirichlet_alpha": dirichlet_alpha,  # <--- 7. 将参数添加到 common_params
        "random_attacker_dataset": random_attacker_dataset,
    }

    test1_results = []
    test2_results = []

    # --- 测试 1: 不同的学习率 ---
    print("=" * 50)
    print("   测试 1: 验证不同学习率下的相似度与距离")
    print(f" (Non-IID Alpha: {dirichlet_alpha}) (Attacker Dataset Randomized: {random_attacker_dataset})")
    print("=" * 50)
    test_lrs = [1e-3, 1e-4, 1e-5, 1e-6]
    fixed_epochs_for_test1 = 1

    for lr in test_lrs:
        res = run_similarity_test(
            learning_rate=lr, num_epochs=fixed_epochs_for_test1, **common_params
        )
        if res:
            test1_results.append(res)

    # 测试1 结束后绘图
    if test1_results:
        alpha_str = f"{dirichlet_alpha}" if dirichlet_alpha else "IID"

        # 图 1.1: 相似度 vs LR
        plot_similarity_results(
            test1_results,
            "lr",
            f"Learning Rate (Epochs={fixed_epochs_for_test1}, Alpha={alpha_str})",
            f"Cosine Similarity vs. LR (Epochs={fixed_epochs_for_test1}, Alpha={alpha_str})",
            os.path.join(
                output_dir,
                f"similarity_vs_lr_e{fixed_epochs_for_test1}_alpha{alpha_str}.png",
            ),
        )

        # --- 新增：图 1.2: 距离 vs LR ---
        plot_distance_results(
            test1_results,
            "lr",
            f"Learning Rate (Epochs={fixed_epochs_for_test1}, Alpha={alpha_str})",
            f"Euclidean Distance vs. LR (Epochs={fixed_epochs_for_test1}, Alpha={alpha_str})",
            os.path.join(
                output_dir,
                f"distance_vs_lr_e{fixed_epochs_for_test1}_alpha{alpha_str}.png",
            ),
        )

        # -----------------------------------------------------------------
        # ⭐️ (新增) 图 1.3: 调用幅度分布直方图 (LR)
        # -----------------------------------------------------------------
        plot_magnitude_histograms(
            test1_results,
            "lr",
            "Learning Rate",
            f"Epochs={fixed_epochs_for_test1}",
            dirichlet_alpha,
            output_dir,
        )

    # --- 测试 2: 不同的迭代步数 (Epochs) ---
    print("\n" + "=" * 50)
    print("   测试 2: 验证不同迭代步数下的相似度与距离")
    print(f" (Non-IID Alpha: {dirichlet_alpha})")
    print("=" * 50)
    fixed_lr_for_test2 = 1e-4  # 固定学习率
    test_epochs = [1, 3, 5, 7, 9]

    for epochs in test_epochs:
        res = run_similarity_test(
            learning_rate=fixed_lr_for_test2, num_epochs=epochs, **common_params
        )
        if res:
            test2_results.append(res)

    # 测试2 结束后绘图
    if test2_results:
        alpha_str = f"{dirichlet_alpha}" if dirichlet_alpha else "IID"

        # 图 2.1: 相似度 vs Epochs
        plot_similarity_results(
            test2_results,
            "epochs",
            f"Epochs (LR={fixed_lr_for_test2}, Alpha={alpha_str})",
            f"Cosine Similarity vs. Epochs (LR={fixed_lr_for_test2}, Alpha={alpha_str})",
            os.path.join(
                output_dir,
                f"similarity_vs_epochs_lr{fixed_lr_for_test2}_alpha{alpha_str}.png",
            ),
        )

        # --- 新增：图 2.2: 距离 vs Epochs ---
        plot_distance_results(
            test2_results,
            "epochs",
            f"Epochs (LR={fixed_lr_for_test2}, Alpha={alpha_str})",
            f"Euclidean Distance vs. Epochs (LR={fixed_lr_for_test2}, Alpha={alpha_str})",
            os.path.join(
                output_dir,
                f"distance_vs_epochs_lr{fixed_lr_for_test2}_alpha{alpha_str}.png",
            ),
        )

        # -----------------------------------------------------------------
        # ⭐️ (新增) 图 2.3: 调用幅度分布直方图 (Epochs)
        # -----------------------------------------------------------------
        plot_magnitude_histograms(
            test2_results,
            "epochs",
            "Epochs",
            f"LR={fixed_lr_for_test2}",
            dirichlet_alpha,
            output_dir,
        )

    # --- 打印最终总结 (已修改为两个表格) ---
    all_results = test1_results + test2_results

    if not all_results:
        print("No results generated. Exiting.")
        return

    # 表 1: 相似度
    print("\n" + "=" * 110)
    print(" " * 40 + "最终结果总结 (Cosine Similarity)")
    print("=" * 110)
    print(
        f"{'LR':<8} | {'Epochs':<7} | {'Alpha':<7} | {'Benign-Benign (Mean/Min/Max)':<30} | {'Attacker-Attacker (Mean/Min/Max)':<34} | {'Attacker-Benign (Mean/Min/Max)':<30}"
    )
    print("-" * 110)

    for res in all_results:
        bb_str = f"{res['bb_stats']['mean']:.4f} ({res['bb_stats']['min']:.4f} ~ {res['bb_stats']['max']:.4f})"
        aa_str = f"{res['aa_stats']['mean']:.4f} ({res['aa_stats']['min']:.4f} ~ {res['aa_stats']['max']:.4f})"
        ab_str = f"{res['ab_stats']['mean']:.4f} ({res['ab_stats']['min']:.4f} ~ {res['ab_stats']['max']:.4f})"
        alpha_str = f"{res['dirichlet_alpha']}" if res["dirichlet_alpha"] else "IID"

        print(
            f"{res['lr']:<8.0e} | {res['epochs']:<7} | {alpha_str:<7} | {bb_str:<30} | {aa_str:<34} | {ab_str:<30}"
        )
    print("=" * 110)

    # 表 2: 欧几里得距离
    print("\n" + "=" * 110)
    print(" " * 38 + "最终结果总结 (Euclidean Distance L2)")
    print("=" * 110)
    print(
        f"{'LR':<8} | {'Epochs':<7} | {'Alpha':<7} | {'Benign-Benign (Mean/Min/Max)':<30} | {'Attacker-Attacker (Mean/Min/Max)':<34} | {'Attacker-Benign (Mean/Min/Max)':<30}"
    )
    print("-" * 110)

    for res in all_results:
        # --- 修改：使用 "dist_stats" ---
        bb_str = f"{res['bb_dist_stats']['mean']:.4f} ({res['bb_dist_stats']['min']:.4f} ~ {res['bb_dist_stats']['max']:.4f})"
        aa_str = f"{res['aa_dist_stats']['mean']:.4f} ({res['aa_dist_stats']['min']:.4f} ~ {res['aa_dist_stats']['max']:.4f})"
        ab_str = f"{res['ab_dist_stats']['mean']:.4f} ({res['ab_dist_stats']['min']:.4f} ~ {res['ab_dist_stats']['max']:.4f})"
        alpha_str = f"{res['dirichlet_alpha']}" if res["dirichlet_alpha"] else "IID"

        print(
            f"{res['lr']:<8.0e} | {res['epochs']:<7} | {alpha_str:<7} | {bb_str:<30} | {aa_str:<34} | {ab_str:<30}"
        )
    print("=" * 110)


if __name__ == "__main__":
    fire.Fire(main)
