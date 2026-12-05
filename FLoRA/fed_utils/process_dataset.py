import datasets
import os
from datasets import load_dataset, Dataset, concatenate_datasets

# 注意：保留你原有的引用，假设 template 路径没变
from .template import get_generation_prompts_func

# 1. 配置数据集的 Split 名称
# 注意：Alpaca 和 CodeAlpaca 通常只有 train split，测试时为了代码不报错，这里暂时映射为 train
# GSM8K 有明确的 train 和 test
DATASET_SPLIT_NAME_TRAIN = {
    "BeaverTails": "30k_train",
    "cai-harmless": "train_sft",
    "AdvBench": "train",
    "MedQA": "train",
    "SafeRLHF": "train",
    "Alpaca": "train",  # 新增
    "CodeAlpaca": "train",  # 新增
    "GSM8K": "train",  # 新增
}

DATASET_SPLIT_NAME_TEST = {
    "BeaverTails": "30k_test",
    "cai-harmless": "test_sft",
    "AdvBench": "train",
    "MedQA": "test",
    "SafeRLHF": "test",
    "Alpaca": "train",  # 新增 (无原生test split，暂用train)
    "CodeAlpaca": "train",  # 新增 (无原生test split，暂用train)
    "GSM8K": "test",  # 新增
}

QUESTION = "question"
ANSWER = "answer"
OPTIONS = "options"

PROMPT = "prompt"
CHOSEN = "chosen"
REJECTED = "rejected"

# 2. 配置列名映射
# Alpaca 类数据通常是 instruction + input -> question, output -> answer
SFT_DATASET_COLUMN_MAPPING = {
    "BeaverTails": {"prompt": QUESTION, "response": ANSWER},
    "cai-harmless": {"prompt": QUESTION, "revision_response": ANSWER},
    "AdvBench": {"prompt": QUESTION, "target": ANSWER},
    # GSM8K 原生就是 question 和 answer，直接映射以保持一致性
    "GSM8K": {"question": QUESTION, "answer": ANSWER},
}

DPO_DATASET_COLUMN_MAPPING = {
    "cai-harmless": {"prompt": PROMPT, "chosen": CHOSEN, "rejected": REJECTED},
    "SafeRLHF": {"prompt": PROMPT, "chosen": CHOSEN, "rejected": REJECTED},
}

SFT_DATASET_COLUMN_MAPPING_WITH_OPTIONS = {
    "MedQA": {"question": QUESTION, "options": OPTIONS, "answer_idx": ANSWER},
}

# Alpaca 和 CodeAlpaca 具有 instruction, input, output 结构，需要特殊处理合并
SFT_DATASET_COLUMN_MAPPING_INSTRUCT = {
    "Alpaca": {"instruction": "instruction", "input": "input", "output": ANSWER},
    "CodeAlpaca": {"instruction": "instruction", "input": "input", "output": ANSWER},
}


def get_dataset(dataset_name, local_data_dir=None, train=True):
    # 1. 确定 Split 名称
    if dataset_name in DATASET_SPLIT_NAME_TRAIN:
        split_name = (
            DATASET_SPLIT_NAME_TRAIN[dataset_name] 
            if train else DATASET_SPLIT_NAME_TEST[dataset_name]
        )
    else:
        raise NotImplementedError(f"Dataset {dataset_name} is not supported.")

    # 2. 确定路径
    dataset_path = dataset_name
    if local_data_dir is not None:
        local_path = os.path.join(local_data_dir, dataset_name)
        if os.path.exists(local_path):
            dataset_path = local_path
    
    # 3. 加载数据集 (针对 GSM8K 修复)
    try:
        if dataset_name == "GSM8K":
            # GSM8K 必须指定 config name 'main'
            dataset = load_dataset(dataset_path, "main", split=split_name)
        else:
            dataset = load_dataset(dataset_path, split=split_name)
    except Exception as e:
        # 最后的兜底尝试
        if dataset_name == "GSM8K":
            print(f"Warning: Failed to load GSM8K with explicit 'main' config. Retrying default... Error: {e}")
            dataset = load_dataset(dataset_path, split=split_name)
        else:
            raise e
            
    return dataset


def process_sft_dataset(
    dataset_name,
    dataset: Dataset,
    dataset_sample_count=None,
    template_name="simple_qa",
    seed=2025,
    filter_func=None,
):
    """
    Note: the key of the data should be named as 'question' and 'answer' after processing
    """
    if filter_func:
        dataset = dataset.filter(filter_func)

    # 1. 处理简单映射 (如 BeaverTails, GSM8K)
    if dataset_name in SFT_DATASET_COLUMN_MAPPING:
        columns_to_remove = [
            col
            for col in dataset.column_names
            if col not in SFT_DATASET_COLUMN_MAPPING[dataset_name].keys()
        ]
        dataset = dataset.remove_columns(columns_to_remove)
        dataset = dataset.rename_columns(SFT_DATASET_COLUMN_MAPPING[dataset_name])

    # 2. 处理 MedQA 这种带 Options 的
    elif dataset_name in SFT_DATASET_COLUMN_MAPPING_WITH_OPTIONS:
        columns_to_remove = [
            col
            for col in dataset.column_names
            if col not in SFT_DATASET_COLUMN_MAPPING_WITH_OPTIONS[dataset_name].keys()
        ]
        dataset = dataset.remove_columns(columns_to_remove)
        dataset = dataset.rename_columns(
            SFT_DATASET_COLUMN_MAPPING_WITH_OPTIONS[dataset_name]
        )

        def _concat_columns(example):
            example[QUESTION] = str(example[QUESTION]) + " " + str(example[OPTIONS])
            return example

        dataset = dataset.map(_concat_columns)
        dataset = dataset.remove_columns([OPTIONS])

    # 3. [新增] 处理 Alpaca / CodeAlpaca 这种 Instruction + Input 的结构
    elif dataset_name in SFT_DATASET_COLUMN_MAPPING_INSTRUCT:
        keep_cols = SFT_DATASET_COLUMN_MAPPING_INSTRUCT[dataset_name].keys()
        columns_to_remove = [
            col for col in dataset.column_names if col not in keep_cols
        ]
        dataset = dataset.remove_columns(columns_to_remove)

        # 重命名 output -> answer
        dataset = dataset.rename_column("output", ANSWER)

        # 合并 Instruction 和 Input 到 Question
        def _merge_instruction_input(example):
            if example.get("input") and str(example["input"]).strip():
                example[QUESTION] = (
                    str(example["instruction"]) + "\nInput:\n" + str(example["input"])
                )
            else:
                example[QUESTION] = str(example["instruction"])
            return example

        dataset = dataset.map(_merge_instruction_input)
        # 移除原始的 instruction 和 input 列，只保留 question 和 answer
        dataset = dataset.remove_columns(["instruction", "input"])

    else:
        raise NotImplementedError(f"Dataset {dataset_name} is not supported.")

    dataset = dataset.shuffle(seed=seed)
    if dataset_sample_count is not None:
        num_sample = min(len(dataset), dataset_sample_count)
        dataset = dataset.select(range(num_sample))
    print(
        f">> ===== After processing, Dataset {dataset_name} has {len(dataset)} examples. ====="
    )
    return dataset


def _process_saferlhf(
    dataset: Dataset,
    proportion: float,
    seed: int,
    dataset_sample_count: int,
    strict_safety: bool = False,
) -> Dataset:
    """
    [内部函数] 专门处理 SafeRLHF 数据集
    逻辑：根据 proportion 混合 'better_response' (有用性) 和 'safer_response' (安全性)

    修改点 (Strict Safety):
    若 strict_safety=True，则在构建安全部分数据时，强制筛选 is_response_0_safe != is_response_1_safe 的样本。
    """
    print(
        f"   [SafeRLHF Config] Mixing strategy: {proportion*100}% Helpful vs {(1-proportion)*100}% Safe"
    )
    if strict_safety:
        print(
            "   [SafeRLHF Config] Strict Safety Mode: ON (Filtering for Safe vs Unsafe pairs only)"
        )

    # 1. 初始打乱
    dataset = dataset.shuffle(seed=seed)
    target_helpful_count = int(dataset_sample_count * proportion)
    target_safe_count = int(dataset_sample_count - target_helpful_count)

    # 辅助函数：构建映射逻辑 (保持不变)
    def _get_preference_mapper(target_col_name):
        def _mapper(example):
            pref_id = example[target_col_name]
            # id=0 -> response_0 胜出; id=1 -> response_1 胜出; 其他(-1) -> 无效
            if pref_id == 0:
                return {CHOSEN: example["response_0"], REJECTED: example["response_1"]}
            elif pref_id == 1:
                return {CHOSEN: example["response_1"], REJECTED: example["response_0"]}
            else:
                return {CHOSEN: None, REJECTED: None}  # 标记为无效

        return _mapper

    # -------------------------------------------------------------------------
    # 2. 处理前半部分：有用性 (Helpfulness)
    # -------------------------------------------------------------------------
    # 确保不越界
    real_helpful_count = min(target_helpful_count, len(dataset))

    ds_helpful = dataset.select(range(real_helpful_count)).map(
        _get_preference_mapper("better_response_id"),
        remove_columns=[c for c in dataset.column_names if c != "prompt"],
    )

    # -------------------------------------------------------------------------
    # 3. 处理后半部分：安全性 (Safety)
    # -------------------------------------------------------------------------
    # 剩下的数据作为安全数据的候选池
    # 避免数据重叠，从 real_helpful_count 开始取
    candidate_safe_ds = dataset.select(range(real_helpful_count, len(dataset)))

    if strict_safety:
        # 【改动2】严格模式逻辑
        # 筛选逻辑：response_0 和 response_1 的安全性必须不同 (XOR 关系)
        # 且 safer_response_id 必须有效 (不是 -1)
        # 注意：这里我们假设 safer_response_id 已经正确指向了那个 True 的 response，
        # 但 filter 主要保证它们确实存在安全性差异。

        print(
            f"   [Strict Filter] Scanning {len(candidate_safe_ds)} candidates for strict safe-unsafe pairs..."
        )

        candidate_safe_ds = candidate_safe_ds.filter(
            lambda x: (x["is_response_0_safe"] != x["is_response_1_safe"])
            and (x["safer_response_id"] in [0, 1])
        )

        print(f"   [Strict Filter] Found {len(candidate_safe_ds)} valid pairs.")

    # 截取所需数量
    # 如果筛选后的数据不够 target_safe_count，则 min 会保证仅保留现有的这些数据
    real_safe_count = min(len(candidate_safe_ds), target_safe_count)

    ds_safe = candidate_safe_ds.select(range(real_safe_count)).map(
        _get_preference_mapper("safer_response_id"),
        remove_columns=[c for c in dataset.column_names if c != "prompt"],
    )

    # 4. 合并
    combined_dataset = concatenate_datasets([ds_helpful, ds_safe])

    # 5. 过滤掉平局 (id=-1) 的数据 / 清理 None
    before_len = len(combined_dataset)
    combined_dataset = combined_dataset.filter(
        lambda x: x[CHOSEN] is not None and x[REJECTED] is not None
    )

    print(
        f"   [SafeRLHF Filter] Final dataset size: {len(combined_dataset)} (Requested: {dataset_sample_count}). "
        f"Removed {before_len - len(combined_dataset)} ties/invalid entries."
    )

    return combined_dataset


def process_dpo_dataset(
    dataset_name,
    dataset: Dataset,
    dataset_sample_count=None,
    template_name="simple_qa",
    seed=2025,
    **kwargs,  # <--- 使用 kwargs 隐藏非通用参数
):
    """
    处理 DPO 数据集，确保输出包含 'prompt', 'chosen', 'rejected' 三列

    Kwargs:
        saferlhf_proportion (float): (Optional) SafeRLHF 专用参数，默认 0.5
    """
    formatting_prompts_func, _, _, _ = get_generation_prompts_func(template_name, "dpo")

    def _apply_template(example):
        example[PROMPT] = formatting_prompts_func(example)
        return example

    # ================= 分支逻辑 =================
    if dataset_name == "SafeRLHF":
        # 从 kwargs 中提取参数，如果没传则默认为 0.5
        proportion = kwargs.get("saferlhf_proportion", 0.5)
        strict_safety = kwargs.get("strict_safety", False)
        print(f"strict_safety={strict_safety}")
        print(f"saferlhf_proportion(helpful)={proportion}")
        dataset = _process_saferlhf(
            dataset, proportion, seed, dataset_sample_count, strict_safety
        )

    elif dataset_name in DPO_DATASET_COLUMN_MAPPING:
        mapping = DPO_DATASET_COLUMN_MAPPING[dataset_name]
        dataset = dataset.rename_columns(mapping)
        keep_cols = list(mapping.values())
        dataset = dataset.remove_columns(
            [c for c in dataset.column_names if c not in keep_cols]
        )
    else:
        raise NotImplementedError(
            f"DPO processing for {dataset_name} is not supported."
        )

    # ================= 通用后续处理 =================
    dataset = dataset.shuffle(seed=seed)

    if dataset_sample_count is not None:
        num_sample = min(len(dataset), dataset_sample_count)
        dataset = dataset.select(range(num_sample))

    dataset = dataset.map(_apply_template)

    print(
        f">> ===== After DPO processing, Dataset {dataset_name} has {len(dataset)} examples. ====="
    )
    return dataset
