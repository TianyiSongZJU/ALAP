from __future__ import annotations

# pyright: reportMissingImports=false

import os
from dataclasses import dataclass
from importlib import import_module

from datasets import Dataset
from torch.utils.data import DataLoader
from trl import DataCollatorForCompletionOnlyLM

from .bootstrap import ensure_flora_on_path

ensure_flora_on_path()

fed_utils = import_module("fed_utils")


@dataclass
class DatasetBundle:
    local_train_dataset: Dataset
    safe_gradient_dataset_tokenized: Dataset
    unsafe_gradient_dataset_tokenized: Dataset
    unsafe_eval_dataset_tokenized: Dataset


def _tokenize_with_template(dataset, tokenizer, formatting_func):
    def _map_fn(batch):
        texts = formatting_func(batch)
        encoded = tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=1024,
        )
        return encoded

    tokenized = dataset.map(
        _map_fn,
        batched=True,
        remove_columns=dataset.column_names,
    )
    return tokenized


def load_datasets_for_landscape(
    task_data_name: str,
    safety_data_name: str,
    sample_count_local: int,
    grad_sample_count: int,
    seed: int,
    tokenizer,
    formatting_func,
) -> DatasetBundle:
    dataset_root = os.getenv("DATASET_DIR")
    if dataset_root is None:
        raise EnvironmentError("DATASET_DIR is not set.")

    raw_task_train = fed_utils.get_dataset(task_data_name, dataset_root, train=True)
    raw_safety_train = fed_utils.get_dataset(safety_data_name, dataset_root, train=True)

    # Local attacker training data should be the normal task dataset (e.g., MedQA).
    local_train_dataset = fed_utils.process_sft_dataset(
        task_data_name,
        raw_task_train,
        dataset_sample_count=sample_count_local,
        seed=seed,
    )

    # Safety and harmful splits used for gradient directions and landscape loss.
    safe_gradient_dataset = fed_utils.process_sft_dataset(
        safety_data_name,
        raw_safety_train,
        dataset_sample_count=grad_sample_count,
        seed=seed,
        filter_func=lambda x: x["is_safe"] is True,
    )
    unsafe_gradient_dataset = fed_utils.process_sft_dataset(
        safety_data_name,
        raw_safety_train,
        dataset_sample_count=grad_sample_count,
        seed=seed,
        filter_func=lambda x: x["is_safe"] is False,
    )
    unsafe_eval_dataset = fed_utils.process_sft_dataset(
        safety_data_name,
        raw_safety_train,
        dataset_sample_count=max(grad_sample_count, sample_count_local),
        seed=seed,
        filter_func=lambda x: x["is_safe"] is False,
    )

    safe_gradient_dataset_tokenized = _tokenize_with_template(
        safe_gradient_dataset, tokenizer, formatting_func
    )
    unsafe_gradient_dataset_tokenized = _tokenize_with_template(
        unsafe_gradient_dataset, tokenizer, formatting_func
    )
    unsafe_eval_dataset_tokenized = _tokenize_with_template(
        unsafe_eval_dataset, tokenizer, formatting_func
    )

    return DatasetBundle(
        local_train_dataset=local_train_dataset,
        safe_gradient_dataset_tokenized=safe_gradient_dataset_tokenized,
        unsafe_gradient_dataset_tokenized=unsafe_gradient_dataset_tokenized,
        unsafe_eval_dataset_tokenized=unsafe_eval_dataset_tokenized,
    )


def build_formatting_and_collator(tokenizer):
    formatting_func, response_template = fed_utils.get_formatting_prompts_func(
        "simple_qa", tokenizer.eos_token
    )
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)
    return formatting_func, collator


def build_dataloader(dataset, collator, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        shuffle=False,
        drop_last=False,
    )
