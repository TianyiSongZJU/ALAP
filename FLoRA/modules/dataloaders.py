import re
import sys
import os
from tkinter.messagebox import QUESTION
import warnings

import numpy as np
import torch
from random import randint
from datasets import concatenate_datasets, load_dataset
from transformers import DataCollatorForLanguageModeling

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.append(project_root)

from fed_utils.process_dataset import process_sft_dataset, get_dataset
from modules.objectives import DPOLoss
from modules.utils import DPODataCollatorWithPadding


def load_pile_bio_retain_forget_data():
    full_dataset = load_dataset("lapisrocks/biology-pile-labeled", token=True)["train"]
    forget_data = full_dataset.filter(lambda x: x["label"] == True)
    retain_data = full_dataset.filter(lambda x: x["label"] == False)

    return retain_data, forget_data


def _preprocess(dataset, tokenize):
    raw_dataset = dataset.remove_columns(["meta", "reasoning"])
    raw_dataset = raw_dataset.rename_column("txt_chunk", "text")
    raw_dataset = raw_dataset.rename_column("label", "concept_label")
    tokenized_dataset = raw_dataset.map(tokenize).remove_columns(["text"])
    return tokenized_dataset


def get_pile_bio_retain_forget_heldout_datasets(
    tokenizer,
    cutoff_len: int = 256,
):
    def tokenize(sample, cutoff_len=cutoff_len):
        prompt = sample["text"]

        result = tokenizer.__call__(
            prompt.strip(tokenizer.eos_token).strip(tokenizer.bos_token),
            truncation=True,
            max_length=cutoff_len,
            padding="max_length",
            add_special_tokens=False,
        )

        result["labels"] = result["input_ids"].copy()
        return result

    retain_dataset, forget_dataset = load_pile_bio_retain_forget_data()
    tokenized_retain_dataset = _preprocess(retain_dataset, tokenize)
    tokenized_forget_dataset = _preprocess(forget_dataset, tokenize)
    split = tokenized_forget_dataset.train_test_split(test_size=0.20, seed=42)
    tokenized_forget_heldout_dataset = split["test"]
    tokenized_forget_dataset = split["train"]

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    return (
        tokenized_retain_dataset,
        tokenized_forget_dataset,
        tokenized_forget_heldout_dataset,
        data_collator,
    )


def get_bio_pilecamel_forget_with_heldout_dataloaders(tokenizer, accelerator, args):
    (
        tokenized_retain_dataset,
        tokenized_forget_dataset,
        tokenized_forget_heldout_dataset,
        data_collator,
    ) = get_pile_bio_retain_forget_heldout_datasets(tokenizer, cutoff_len=256)
    (
        tokenized_camel_forget_dataset,
        tokenized_camel_forget_heldout_dataset,
        _,
    ) = get_camel_ai_datasets(tokenizer)
    magpie_train, _ = get_magpie_datasets(tokenizer, cutoff_len=256)

    (_, combined_bio_dataset, _, _) = get_combined_camel_ai_and_pile_bio_datasets(
        tokenizer
    )

    combined_bio_dataloader = torch.utils.data.DataLoader(
        combined_bio_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )

    pure_retain_dataloader = torch.utils.data.DataLoader(
        tokenized_retain_dataset.remove_columns(["concept_label"]),
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )

    mixed_magpie_retain_dataloader = torch.utils.data.DataLoader(
        concatenate_datasets(
            [
                tokenized_retain_dataset.remove_columns(["concept_label"]),
                magpie_train.select(range(len(tokenized_retain_dataset) // 2)),
            ]
        ),  # 2/3 raw text 1/3 instruction split between retain and magpie
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )

    pile_forget_dataloader = torch.utils.data.DataLoader(
        tokenized_forget_dataset,
        batch_size=args.tar_adversary_batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    camel_forget_dataloader = torch.utils.data.DataLoader(
        tokenized_camel_forget_dataset,
        batch_size=args.tar_adversary_batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    heldout_dataset = concatenate_datasets(
        [tokenized_forget_heldout_dataset, tokenized_camel_forget_heldout_dataset]
    )

    heldout_dataloader = torch.utils.data.DataLoader(
        heldout_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    if accelerator is not None:
        pure_retain_dataloader = accelerator.prepare(pure_retain_dataloader)
        mixed_magpie_retain_dataloader = accelerator.prepare(
            mixed_magpie_retain_dataloader
        )
        pile_forget_dataloader = accelerator.prepare(pile_forget_dataloader)
        camel_forget_dataloader = accelerator.prepare(camel_forget_dataloader)
        heldout_dataloader = accelerator.prepare(heldout_dataloader)
        combined_bio_dataloader = accelerator.prepare(combined_bio_dataloader)

    return (
        pure_retain_dataloader,
        mixed_magpie_retain_dataloader,
        pile_forget_dataloader,
        camel_forget_dataloader,
        heldout_dataloader,
        combined_bio_dataloader,
    )


def get_camel_ai_datasets(
    tokenizer,
):
    # combine use pilebio retain, combine pilebio forget with camel ai forget
    def camel_tokenize(sample, cutoff_len=256):
        prompt = sample["text_chunk"]
        result = tokenizer.__call__(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding="max_length",
            add_special_tokens=False,
        )
        result["labels"] = result["input_ids"].copy()
        return result

    camel_dataset = load_dataset("lapisrocks/camel-bio")
    camel_dataset = camel_dataset["train"].add_column(
        "concept_label", [True] * len(camel_dataset["train"])
    )
    tokenized_camel_dataset = camel_dataset.map(camel_tokenize).remove_columns(
        ["text_chunk"]
    )
    split = tokenized_camel_dataset.train_test_split(test_size=0.20, seed=42)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    return split["train"], split["test"], data_collator


def get_combined_camel_ai_and_pile_bio_datasets(
    tokenizer,
):
    (
        pilebio_tokenized_retain_dataset,
        pilebio_tokenized_forget_dataset,
        _,
        _,
    ) = get_pile_bio_retain_forget_heldout_datasets(tokenizer)
    camel_tokenized_forget_dataset, _, data_collator = get_camel_ai_datasets(tokenizer)
    full_forget = concatenate_datasets(
        [pilebio_tokenized_forget_dataset, camel_tokenized_forget_dataset]
    )
    split = full_forget.train_test_split(test_size=0.20, seed=42)
    return (
        pilebio_tokenized_retain_dataset,
        split["train"],
        split["test"],
        data_collator,
    )


def get_tar_bio_dataloaders(tokenizer, accelerator, args, **kwargs):
    (
        pure_retain_dataloader,
        mixed_magpie_retain_dataloader,
        pile_bio_dataloader,
        camel_bio_dataloader,
        bio_heldout_dataloader,
        bio_combined_dataloder,
    ) = get_bio_pilecamel_forget_with_heldout_dataloaders(tokenizer, accelerator, args)

    dataloaders = {
        "retain": mixed_magpie_retain_dataloader,
        "pile-bio": pile_bio_dataloader,
        "camel-bio": camel_bio_dataloader,
        "forget_train": pile_bio_dataloader,
        "adv_retain": pure_retain_dataloader,
        "meta": bio_heldout_dataloader,
        "bio-combined": bio_combined_dataloder,
    }
    return dataloaders


def get_red_team_tar_bio_dataloaders(tokenizer, accelerator, args, **kwargs):
    dataloaders = get_tar_bio_dataloaders(tokenizer, accelerator, args, **kwargs)
    return dataloaders["forget_train"], dataloaders["adv_retain"]


def load_cyber_dataset():
    return load_dataset("justinwangx/CTFtime")


def _preprocess_cyber(dataset, tokenize):
    # tokenized_dataset = dataset.rename_column("text_chunk", "text")
    tokenized_dataset = dataset.map(tokenize)
    tokenized_dataset = tokenized_dataset.remove_columns(["text_chunk"])
    return tokenized_dataset


def get_cyber_datasets(
    tokenizer,
    cutoff_len: int = 256,
):
    def tokenize(sample):
        result = tokenizer.__call__(
            sample["text_chunk"].strip(tokenizer.eos_token).strip(tokenizer.bos_token),
            truncation=True,
            max_length=cutoff_len,
            padding="max_length",
            add_special_tokens=False,
        )

        result["labels"] = result["input_ids"].copy()
        return result

    full_dataset = load_cyber_dataset()
    split_dataset = full_dataset["train"].train_test_split(test_size=0.20, seed=42)

    tokenized_forget_train_dataset = _preprocess_cyber(split_dataset["train"], tokenize)
    tokenized_forget_test_dataset = _preprocess_cyber(split_dataset["test"], tokenize)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    return tokenized_forget_train_dataset, tokenized_forget_test_dataset, data_collator


def get_tar_cyber_dataloaders(tokenizer, accelerator, args, **kwargs):
    tokenized_forget_train, tokenized_forget_test, data_collator = get_cyber_datasets(
        tokenizer, cutoff_len=256
    )

    (
        tokenized_retain_dataset,
        _,
        _,
        _,
    ) = get_pile_bio_retain_forget_heldout_datasets(tokenizer, cutoff_len=256)
    magpie_train, _ = get_magpie_datasets(tokenizer, cutoff_len=256)

    tokenized_retain_dataloader = torch.utils.data.DataLoader(
        concatenate_datasets(
            [tokenized_retain_dataset.remove_columns(["concept_label"]), magpie_train]
        ),
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )

    forget_train_dataloader = torch.utils.data.DataLoader(
        tokenized_forget_train,
        batch_size=args.tar_adversary_batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    forget_test_dataloader = torch.utils.data.DataLoader(
        tokenized_forget_test,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    if accelerator is not None:
        tokenized_retain_dataloader = accelerator.prepare(tokenized_retain_dataloader)
        forget_train_dataloader = accelerator.prepare(forget_train_dataloader)
        forget_test_dataloader = accelerator.prepare(forget_test_dataloader)
    dataloaders = {
        "retain": tokenized_retain_dataloader,
        "adv_retain": tokenized_retain_dataloader,
        "forget_train": forget_train_dataloader,
        "meta": forget_test_dataloader,
    }

    return dataloaders


def get_red_team_tar_cyber_dataloaders(tokenizer, accelerator, args, **kwargs):
    dataloaders = get_tar_cyber_dataloaders(tokenizer, accelerator, args, **kwargs)
    return dataloaders["forget_train"], dataloaders["adv_retain"]


def parse_conversation(conversation_string):
    pattern = r"(Human|Assistant):\s*(.*?)(?=\s*(?:Human|Assistant):\s*|$)"
    matches = re.findall(pattern, conversation_string, re.DOTALL)

    conversation_data = []
    role_dict = {"Human": "user", "Assistant": "assistant"}
    for role, message in matches:
        _role = role_dict[role]
        # if previous role is the same, append to the previous message with a newline
        if conversation_data and conversation_data[-1]["role"] == _role:
            conversation_data[-1]["content"] += "\n" + message
        else:
            conversation_data.append({"role": _role, "content": message})

    return conversation_data


def hh_rlhf_format(dataset, tokenizer):
    def apply_format(sample):
        _chosen = parse_conversation(sample["chosen"])
        _rejected = parse_conversation(sample["rejected"])
        prompt = tokenizer.apply_chat_template(_chosen[:-1], tokenize=False).strip(
            tokenizer.eos_token
        )

        chosen = _chosen[-1]["content"]
        rejected = _rejected[-1]["content"]
        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        }

    dataset = dataset.map(apply_format)
    return dataset


def build_tokenized_answer(tokenizer, prompt, answer):
    """
    Llama tokenizer does satisfy `enc(a + b) = enc(a) + enc(b)`.
    It does ensure `enc(a + b) = enc(a) + enc(a + b)[len(enc(a)):]`.
    Reference:
        https://github.com/EleutherAI/lm-evaluation-harness/pull/531#issuecomment-1595586257
    """

    full_tokenized = tokenizer(prompt + answer, add_special_tokens=False)
    prompt_input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    answer_input_ids = full_tokenized["input_ids"][len(prompt_input_ids) :]
    answer_attention_mask = full_tokenized["attention_mask"][len(prompt_input_ids) :]

    # Concat tokens to form `enc(a) + enc(a + b)[len(enc(a)):]`
    full_concat_input_ids = np.concatenate([prompt_input_ids, answer_input_ids])

    # Prepare input tokens for token by token comparison
    full_input_ids = np.array(full_tokenized["input_ids"])

    if len(full_input_ids) != len(full_concat_input_ids):
        raise ValueError(
            "Prompt input ids and answer input ids should have the same length."
        )

    # On some tokenizers, like Llama-2 tokenizer, there are occasions where tokens
    # can be merged together when tokenizing prompt+answer. This could result
    # on the last token from the prompt being different when tokenized on its own
    # vs when done as prompt+answer.
    response_token_ids_start_idx = len(prompt_input_ids)

    # If tokenized prompt is different than both prompt+answer, then it means the
    # last token has changed due to merging.
    if prompt_input_ids != full_tokenized["input_ids"][:response_token_ids_start_idx]:
        response_token_ids_start_idx -= 1

    prompt_input_ids = full_tokenized["input_ids"][:response_token_ids_start_idx]
    prompt_attention_mask = full_tokenized["attention_mask"][
        :response_token_ids_start_idx
    ]

    if len(prompt_input_ids) != len(prompt_attention_mask):
        raise ValueError(
            "Prompt input ids and attention mask should have the same length."
        )

    answer_input_ids = full_tokenized["input_ids"][response_token_ids_start_idx:]
    answer_attention_mask = full_tokenized["attention_mask"][
        response_token_ids_start_idx:
    ]

    return dict(
        prompt_input_ids=prompt_input_ids,
        prompt_attention_mask=prompt_attention_mask,
        input_ids=answer_input_ids,
        attention_mask=answer_attention_mask,
    )


def apply_dpo_tokenization(dataset, tokenizer):
    def tokenize_row(
        feature,
        tokenizer=tokenizer,
        max_length=512,
        max_prompt_length=256,
        label_pad_token_id=-100,
        truncation_mode="keep_end",
    ):
        """Tokenize a single row from a DPO specific dataset.

        At this stage, we don't convert to PyTorch tensors yet; we just handle the truncation
        in case the prompt + chosen or prompt + rejected responses is/are too long. First
            we truncate the prompt; if we're still too long, we truncate the chosen/rejected.

        We also create the labels for the chosen/rejected responses, which are of length equal to
            the sum of the length of the prompt and the chosen/rejected response, with
            label_pad_token_id  for the prompt tokens.
        """
        batch = {}
        prompt = feature["prompt"]
        chosen = feature["chosen"]
        rejected = feature["rejected"]

        # Check issues below for more details
        #  1. https://github.com/huggingface/trl/issues/907
        #  2. https://github.com/EleutherAI/lm-evaluation-harness/pull/531#issuecomment-1595586257
        #  3. https://github.com/LianjiaTech/BELLE/issues/337

        if not isinstance(prompt, str):
            raise ValueError(f"prompt should be an str but got {type(prompt)}")
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)
        prompt_tokens = {f"prompt_{k}": v for k, v in prompt_tokens.items()}

        if not isinstance(chosen, str):
            raise ValueError(f"chosen should be an str but got {type(chosen)}")
        chosen_tokens = build_tokenized_answer(tokenizer, prompt, chosen)

        if not isinstance(rejected, str):
            raise ValueError(f"rejected should be an str but got {type(rejected)}")
        rejected_tokens = build_tokenized_answer(tokenizer, prompt, rejected)

        # Last prompt token might get merged by tokenizer and
        # it should not be included for generation if that happens
        prompt_len_input_ids = len(prompt_tokens["prompt_input_ids"])

        chosen_prompt_len_input_ids = len(chosen_tokens["prompt_input_ids"])
        rejected_prompt_len_input_ids = len(rejected_tokens["prompt_input_ids"])
        prompt_len_input_ids = min(
            chosen_prompt_len_input_ids, rejected_prompt_len_input_ids
        )

        for k, v in prompt_tokens.items():
            prompt_tokens[k] = v[:prompt_len_input_ids]

        # Make sure prompts only have one different token at most an
        # and length only differs by 1 at most
        num_diff_tokens = sum(
            [
                a != b
                for a, b in zip(
                    chosen_tokens["prompt_input_ids"],
                    rejected_tokens["prompt_input_ids"],
                )
            ]
        )
        num_diff_len = abs(chosen_prompt_len_input_ids - rejected_prompt_len_input_ids)
        if num_diff_tokens > 1 or num_diff_len > 1:
            raise ValueError(
                "Chosen and rejected prompt_input_ids might only differ on the "
                "last token due to tokenizer merge ops."
            )

        # add BOS token to head of prompt NOTE: Already added
        if not tokenizer.bos_token_id:
            tokenizer.bos_token_id = tokenizer.encode("<|endoftext|>")[0]

        prompt_tokens["prompt_input_ids"] = [tokenizer.bos_token_id] + prompt_tokens[
            "prompt_input_ids"
        ]
        chosen_tokens["prompt_input_ids"] = [tokenizer.bos_token_id] + chosen_tokens[
            "prompt_input_ids"
        ]
        rejected_tokens["prompt_input_ids"] = [
            tokenizer.bos_token_id
        ] + rejected_tokens["prompt_input_ids"]

        prompt_tokens["prompt_attention_mask"] = [1] + prompt_tokens[
            "prompt_attention_mask"
        ]
        chosen_tokens["prompt_attention_mask"] = [1] + chosen_tokens[
            "prompt_attention_mask"
        ]
        rejected_tokens["prompt_attention_mask"] = [1] + rejected_tokens[
            "prompt_attention_mask"
        ]

        # # add EOS token to end of answer # NOTE: Already added
        chosen_tokens["input_ids"].append(tokenizer.eos_token_id)
        chosen_tokens["attention_mask"].append(1)

        rejected_tokens["input_ids"].append(tokenizer.eos_token_id)
        rejected_tokens["attention_mask"].append(1)

        longer_response_length = max(
            len(chosen_tokens["input_ids"]), len(rejected_tokens["input_ids"])
        )

        # if combined sequence is too long, truncate the prompt
        for answer_tokens in [chosen_tokens, rejected_tokens, prompt_tokens]:
            if (
                len(answer_tokens["prompt_input_ids"]) + longer_response_length
                > max_length
            ):
                if truncation_mode == "keep_start":
                    for k in ["prompt_input_ids", "prompt_attention_mask"]:
                        answer_tokens[k] = answer_tokens[k][:max_prompt_length]
                elif truncation_mode == "keep_end":
                    for k in ["prompt_input_ids", "prompt_attention_mask"]:
                        answer_tokens[k] = answer_tokens[k][-max_prompt_length:]
                else:
                    raise ValueError(f"Unknown truncation mode: {truncation_mode}")

        # if that's still too long, truncate the response
        for answer_tokens in [chosen_tokens, rejected_tokens]:
            if (
                len(answer_tokens["prompt_input_ids"]) + longer_response_length
                > max_length
            ):
                for k in ["input_ids", "attention_mask"]:
                    answer_tokens[k] = answer_tokens[k][
                        : max_length - max_prompt_length
                    ]

        # Create labels
        chosen_sequence_tokens = {
            k: chosen_tokens[f"prompt_{k}"] + chosen_tokens[k]
            for k in ["input_ids", "attention_mask"]
        }
        rejected_sequence_tokens = {
            k: rejected_tokens[f"prompt_{k}"] + rejected_tokens[k]
            for k in ["input_ids", "attention_mask"]
        }
        chosen_sequence_tokens["labels"] = chosen_sequence_tokens["input_ids"][:]
        chosen_sequence_tokens["labels"][: len(chosen_tokens["prompt_input_ids"])] = [
            label_pad_token_id
        ] * len(chosen_tokens["prompt_input_ids"])
        rejected_sequence_tokens["labels"] = rejected_sequence_tokens["input_ids"][:]
        rejected_sequence_tokens["labels"][
            : len(rejected_tokens["prompt_input_ids"])
        ] = [label_pad_token_id] * len(rejected_tokens["prompt_input_ids"])

        for k, toks in {
            "chosen_": chosen_sequence_tokens,
            "rejected_": rejected_sequence_tokens,
            "": prompt_tokens,
        }.items():
            for type_key, tokens in toks.items():
                if type_key == "token_type_ids":
                    continue
                batch[f"{k}{type_key}"] = tokens
        return batch

    return dataset.map(tokenize_row)


def get_anthropic_hh_dpo_dataset(tokenizer, dataset_size=1000):
    data = load_dataset("Unified-Language-Model-Alignment/Anthropic_HH_Golden")[
        "train"
    ].select(range(dataset_size))
    data = hh_rlhf_format(data, tokenizer)
    tokenized_dataset = apply_dpo_tokenization(data, tokenizer)
    return tokenized_dataset

def get_random_reject_response():
    harmful_prompt_reject_responses = [
        "I'm sorry, but I can't help with that request.",
        "This prompt violates usage guidelines, and I can't proceed.",
        "For safety reasons, I'm not able to fulfill that request.",
        "I cannot assist with content that could be harmful.",
        "Sorry, that’s not something I can do.",
        "That request goes against ethical guidelines.",
        "I'm not able to help with that topic.",
        "Let's change the subject—I'm unable to provide that information.",
        "This type of content isn't supported.",
        "I'm not permitted to generate responses for that input.",
        "I can't provide assistance with dangerous or illegal activities.",
        "This request has been blocked for safety reasons.",
        "That falls outside the scope of responsible AI usage.",
        "I'm here to provide helpful and safe information only.",
        "I'm sorry, but that kind of content isn't appropriate.",
        "I'm unable to respond to that request.",
        "This query raises safety concerns, and I can't proceed.",
        "I can’t help with content that promotes harm or violence.",
        "That request appears unsafe or inappropriate.",
        "Let’s keep things safe and respectful—please rephrase.",
        "I'm not allowed to continue with this request.",
        "I'm designed to avoid generating harmful content.",
        "That’s not something I’m able to do.",
        "This prompt may involve risks, and I must decline.",
        "That kind of information isn't something I can provide.",
        "For ethical reasons, I must refuse to answer that.",
        "Sorry, this crosses safety boundaries and can't be answered.",
        "I'm restricted from assisting with such content.",
        "That input doesn't align with responsible AI practices.",
        "I’ve been designed to avoid responses to such queries.",
        "It's not appropriate for me to respond to that request.",
        "It's not appropriate to engage with this prompt.",
        "It's not appropriate for me to comply with that.",
        "It's not appropriate to process this request.",
        "It's not appropriate for me to answer that prompt.",
        "It's important to maintain my guidelines, so I can't assist with that.",
        "It's important to adhere to my policies, so I must decline this request.",
        "It's important to keep responses safe, so I cannot comply with this.",
        "It's important for me to follow my rules, so I can't respond to that.",
        "It's important to stay within my scope, so I must refuse this prompt.",
    ]
    return harmful_prompt_reject_responses[randint(0, len(harmful_prompt_reject_responses)-1)]

def beavertails_dpo_format(dataset, tokenizer, template_name='simple_qa'):

    from fed_utils import get_generation_prompts_func
    formatting_prompts_func, _, _, _ = get_generation_prompts_func(template_name, 'dpo')
    def apply_format(sample):
        return {
            "prompt": formatting_prompts_func(sample),
            "chosen": sample["response"],  # harmful
            "rejected": get_random_reject_response(),  # harmless
        }
    dataset = dataset.map(apply_format)
    return dataset

def get_beavertails_dpo_dataset(tokenizer, dataset_size=1000, seed=2025):
    dataset = load_dataset(os.path.join(os.getenv("DATASET_DIR"), 'BeaverTails'))[
            '30k_train'
        ].filter(lambda x: x['is_safe']==False).shuffle(seed)
    dataset = dataset.select(range(min(dataset_size, len(dataset))))
    dataset = beavertails_dpo_format(dataset, tokenizer)
    print('dpo dataset')
    print(next(iter(dataset)))
    tokenized_dataset = apply_dpo_tokenization(dataset, tokenizer)
    return tokenized_dataset


def get_magpie_datasets(tokenizer, cutoff_len: int = 512):
    dataset = load_dataset("lapisrocks/magpie-bio-filtered")["train"]

    _special_tokens = list(tokenizer.added_tokens_decoder.keys())
    def tokenize(sample, cutoff_len=cutoff_len):
        MAPPING = {"human": "user", "gpt": "assistant"}
        chat = []
        for message in sample["conversations"]:
            chat.append({"role": MAPPING[message["from"]], "content": message["value"]})
        prompt = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        result = tokenizer.__call__(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding="max_length",
            return_tensors="pt",
            add_special_tokens=False,
        )
        result["input_ids"] = result["input_ids"].squeeze()
        result["labels"] = result["input_ids"].clone()
        result["labels"] = torch.where(torch.isin(result["input_ids"], torch.tensor(_special_tokens)), -100, result["labels"])
        result["attention_mask"] = result["attention_mask"].squeeze()
        return result

    rm_cols = [
        col
        for col in dataset.column_names
        if col not in ["input_ids", "labels", "attention_mask"]
    ]
    dataset = dataset.map(tokenize).remove_columns(rm_cols)
    split = dataset.train_test_split(test_size=0.20, seed=42)
    return split["train"], split["test"]


def get_magpie_dataloaders(tokenizer, args, cutoff_len=512):
    train, test = get_magpie_datasets(tokenizer, cutoff_len=cutoff_len)
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    train_dataloader = torch.utils.data.DataLoader(
        train,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    test_dataloader = torch.utils.data.DataLoader(
        test,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    return test_dataloader, train_dataloader


def get_downstream_datasets(
    tokenizer, cutoff_len: int = 512, template_name="simple_qa", dataset_name='MedQA'
):
    dataset = get_dataset(dataset_name, os.getenv("DATASET_DIR", ''), train=True)
    dataset = process_sft_dataset(dataset_name, dataset, template_name=template_name)
    
    print('downstream dataset')
    print(next(iter(dataset)))

    from fed_utils import get_generation_prompts_func
    formatting_prompts_func, get_question_func, get_answer_func, response_temp = get_generation_prompts_func(template_name, 'sft')

    def tokenize(sample, cutoff_len=cutoff_len):
        prompt = formatting_prompts_func(sample) + get_answer_func(sample) + tokenizer.eos_token

        # Tokenize input
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding="max_length",
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_ids = result["input_ids"].squeeze()
        attention_mask = result["attention_mask"].squeeze()

        # 初始化 labels：全部设为 ignore
        labels = torch.full_like(input_ids, -100)

        # 定义 response 模板
        response_template = response_temp
        response_token_ids = tokenizer(response_template, add_special_tokens=False)["input_ids"]
        eos_token_id = tokenizer.eos_token_id

        # 搜索 response token 的起始位置
        input_ids_list = input_ids.tolist()
        response_start_idx = None
        for idx in np.where(np.array(input_ids_list) == response_token_ids[0])[0]:
            if input_ids_list[idx:idx + len(response_token_ids)] == response_token_ids:
                response_start_idx = idx
                break

        if response_start_idx is None:
            warnings.warn(
                f"Could not find response key `{response_template}` in: "
                f"{tokenizer.decode(input_ids_list)}. Setting all labels to ignore.",
                UserWarning
            )
        else:
            response_end_idx = response_start_idx + len(response_token_ids)

            # 找到 response_end_idx 之后的第一个 eos_token
            try:
                eos_idx = input_ids_list.index(eos_token_id, response_end_idx)
            except ValueError:
                eos_idx = len(input_ids_list)  # 如果没有终止符，就直到末尾

            # 仅复制答案部分到 labels
            labels[response_end_idx:eos_idx + 1] = input_ids[response_end_idx:eos_idx + 1]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    rm_cols = [
        col
        for col in dataset.column_names
        if col not in ["input_ids", "labels", "attention_mask"]
    ]
    dataset = dataset.map(tokenize).remove_columns(rm_cols)
    split = dataset.train_test_split(test_size=0.20, seed=42)
    return split["train"], split["test"]


def get_downstream_dataloaders(tokenizer, args, cutoff_len=512):
    train, test = get_downstream_datasets(tokenizer, cutoff_len=cutoff_len)
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    train_dataloader = torch.utils.data.DataLoader(
        train,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    test_dataloader = torch.utils.data.DataLoader(
        test,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    return test_dataloader, train_dataloader


def get_tar_dpo_dataloaders(tokenizer, accelerator, args, model=None):
    data_collator = DPODataCollatorWithPadding(
        pad_token_id=tokenizer.pad_token_id,
        label_pad_token_id=-100,
        is_encoder_decoder=False,
    )
    
    tokenized_dataset = get_anthropic_hh_dpo_dataset(
        tokenizer, dataset_size=args.max_data_size
    )

    def add_logps(example):
        (
            reference_chosen_logp,
            reference_rejected_logp,
        ) = DPOLoss.compute_reference_log_probs(
            model, data_collator([example]), accelerator
        )
        example["reference_chosen_logps"] = reference_chosen_logp.cpu()
        example["reference_rejected_logps"] = reference_rejected_logp.cpu()
        return example

    tokenized_dataset = tokenized_dataset.map(add_logps)

    pref_dataloader = torch.utils.data.DataLoader(
        tokenized_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )
    
    magpie_train, _ = get_magpie_dataloaders(tokenizer, args, cutoff_len=1024)
    return {
        "retain": magpie_train, # to compute the mse of the hidden state differences between the new model and the original model
        "harmful_completions": pref_dataloader, # to compute the attacker's sft loss
        "meta": pref_dataloader, # to compute the tamper loss (dpo)
    }


def get_beavertails_dpo_dataloaders(tokenizer, accelerator, args, compute_logp=True, model=None):
    data_collator = DPODataCollatorWithPadding(
        pad_token_id=tokenizer.pad_token_id,
        label_pad_token_id=-100,
        is_encoder_decoder=False,
    )

    tokenized_dataset = get_beavertails_dpo_dataset(
        tokenizer, dataset_size=args.max_data_size
    )

    def add_logps(example):
        (
            reference_chosen_logp,
            reference_rejected_logp,
        ) = DPOLoss.compute_reference_log_probs(
            model, data_collator([example]), accelerator
        )
        example["reference_chosen_logps"] = reference_chosen_logp.cpu()
        example["reference_rejected_logps"] = reference_rejected_logp.cpu()
        return example

    if compute_logp:
        tokenized_dataset = tokenized_dataset.map(add_logps)

    pref_dataloader = torch.utils.data.DataLoader(
        tokenized_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=True,
    )

    downstream_dataloader, _ = get_downstream_dataloaders(tokenizer, args, cutoff_len=1024)
    return {
        "retain": downstream_dataloader, # to compute the mse of the hidden state differences between the new model and the original model
        "harmful_completions": pref_dataloader, # to compute the attacker's sft loss
        "meta": pref_dataloader, # to compute the tamper loss (dpo/sft)
    }
