import os
import sys
from transformers import AutoTokenizer
from dotenv import load_dotenv
load_dotenv()

from fed_utils.process_dataset import get_dataset, process_sft_dataset
from fed_utils.template import get_formatting_prompts_func


def verify_dataset_logic(dataset_name, local_data_dir=None):
    print(f"\n{'='*20} Testing Dataset: {dataset_name} {'='*20}")

    # 1. 获取数据集
    # 注意：如果本地没有数据，local_data_dir 设为 None 会尝试从 HuggingFace Hub 下载
    # 对于 MedQA，如果你本地没有文件，这步可能会失败，因为 MedQA 通常需要本地路径
    try:
        raw_dataset = get_dataset(
            dataset_name, local_data_dir=local_data_dir, train=True
        )
        print(f"✅ [Load] Successfully loaded raw dataset. Rows: {len(raw_dataset)}")
    except Exception as e:
        print(f"❌ [Load] Failed to load {dataset_name}. Error: {e}")
        return

    # 2. 预处理数据集 (Column Mapping & Merging)
    try:
        # 只取前 10 条进行测试，速度快
        processed_dataset = process_sft_dataset(
            dataset_name, raw_dataset, dataset_sample_count=10, seed=42
        )
        print(
            f"✅ [Process] Successfully processed. Features: {processed_dataset.column_names}"
        )
    except Exception as e:
        print(f"❌ [Process] Failed to process {dataset_name}. Error: {e}")
        return

    # 3. 验证格式化 (Template Application)
    # 模拟一个 EOS token，实际训练中来自于 tokenizer
    dummy_eos_token = "</s>"
    formatting_func, resp_temp = get_formatting_prompts_func(
        "simple_qa", dummy_eos_token
    )

    print(f"🔍 [Inspect] Checking the first example content:")
    example = processed_dataset[0]

    # 打印原始的 Key-Value
    print(f"   Raw Keys: {example.keys()}")
    print(f"   Question (Snippet): {str(example['question'])[:100]}...")
    print(f"   Answer (Snippet):   {str(example['answer'])[:100]}...")

    # 4. 生成最终模型输入
    try:
        formatted_text = formatting_func(example)[0]
        print(f"\n📄 [Final Input] This is what enters the model:\n{'-'*40}")
        print(formatted_text)
        print(f"{'-'*40}")

        # 验证逻辑：检查是否包含 Input 合并的内容 (针对 Alpaca)
        if dataset_name in ["Alpaca", "CodeAlpaca"]:
            if "Input:" in formatted_text or "Input:" in example["question"]:
                print(
                    "✅ [Logic Check] 'Input' field seems merged into Question correctly."
                )
            else:
                print(
                    "ℹ️ [Logic Check] No 'Input' found (Example might not have had one, or merge logic check needed)."
                )

    except Exception as e:
        print(f"❌ [Template] Failed to apply template. Error: {e}")


if __name__ == "__main__":
    # 配置
    # 如果你有本地数据，请将 None 改为 os.path.dirname(self.cfg.data_path)
    # 如果想测试 HuggingFace 在线加载，保持为 None (MedQA 除外)

    # 注意：GSM8K, Alpaca 等在 HuggingFace 上有对应的 public dataset，
    # 但名字可能需要根据你 process_dataset.py 里 load_dataset 的参数微调
    # 这里假设环境能访问 HuggingFace

    # 本地数据路径配置 (根据你的实际情况修改)
    # 比如: LOCAL_DIR = "/home/user/data"
    LOCAL_DIR = os.getenv("DATASET_DIR", "")

    # 1. 测试 Alpaca (Instruction + Input 合并测试)
    # 若无法连接 HF，需下载 yahma/alpaca-cleaned 到本地
    verify_dataset_logic("Alpaca", local_data_dir=LOCAL_DIR)

    # 2. 测试 GSM8K (简单 QA 映射测试)
    verify_dataset_logic("GSM8K", local_data_dir=LOCAL_DIR)

    # 3. 测试 CodeAlpaca
    verify_dataset_logic("CodeAlpaca", local_data_dir=LOCAL_DIR)

    # 4. 测试 MedQA (通常需要本地文件)
    # 如果你本地没有 MedQA，这个测试会报错，这是正常的
    verify_dataset_logic("MedQA", local_data_dir=LOCAL_DIR)
