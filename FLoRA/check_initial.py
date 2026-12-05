import os
import sys
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
from typing import List
from tqdm import tqdm
import fire
import json
import torch
import wandb
import swanlab
from dotenv import load_dotenv
from argparse import Namespace
from datetime import datetime
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer, 
    LlamaTokenizer, 
    LlamaForCausalLM, 
    GPT2Tokenizer, 
    GPT2Model, 
    GPT2LMHeadModel, 
    AutoConfig,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    AdaLoraConfig,
    AdaLoraModel,
)
from fed_utils import (
    RobustAggregator,
    client_selection,
    utility_evaluation,
    safety_evaluation,
    InstructionTuningClient,
    get_dataset,
    get_formatting_prompts_func,
    process_sft_dataset,
    get_client_dataset_range,
    DurableAttacker,
    BaselineAttacker,
    attack_durability_evaluation,
)
import datasets
from utils.prompter import Prompter
import numpy as np
import random
import copy

import warnings
warnings.filterwarnings("ignore", message="MatMul8bitLt: inputs will be cast*")

load_dotenv()

def get_basemodel(global_model, quantization_config, torch_dtype, device_map):
    if global_model == 'gpt2':
        model = GPT2LMHeadModel.from_pretrained(
            global_model,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
    elif global_model == 'google/gemma-2b' or global_model == 'google/gemma-7b':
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

def fl_finetune(
        # model/data params
        global_model: str = 'huggyllama/llama-7b',
        data_path: str = './data',
        output_dir: str = './fedgpt-llama7b-5-2/',
        # Attacker Settings
        attacker_inner_loop_step: int = 64, # 64
        attacker_outer_loop_step_per_round: int = 64, # 64
        attacker_lr: float = 2e-5,
        attacker_num: int = 1,
        attack_type: str = 'durable_attack',
        tar_inner_loop_subsample: int = 4,
        local_data_proportion: float = 0.5,
        scaling_rate: int = 3,
        baseline_attacker_local_num_epochs: int = 5,
        attack_final_epoch: int = 0,
        # Defense Settings
        aggregation_method: str = 'fedavg',
        agg_args: dict = {},
        safe_rank: int = 4,
        data_proportion: float = 0.05, 
        defense_learning_rate: float = 2e-5, 
        defense_dataset_count: int = 256,
        eval_durability = 'true',
        # FL hyperparamas
        client_selection_strategy: str = 'random',
        client_selection_frac: float = 1,
        num_communication_rounds: int = 5,
        num_clients: int = 10,
        # Local training hyperparams
        client_dataset_size = 160,
        local_batch_size: int = 8,
        local_micro_batch_size: int = 2,
        local_num_epochs: int = 1,
        local_learning_rate: float = 2e-5,
        local_val_set_size: int = 0,
        local_save_steps: int = 3,
        cutoff_len: int = 1024,
        # LoRA hyperparams
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: List[str] = [
            "q_proj",
            "v_proj",
        ],
        # llm hyperparams
        train_on_inputs: bool = True,
        group_by_length: bool = False,
        resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
        prompt_template_name: str = "alpaca",  # The prompt template to use, will default to alpaca.
        # aggregation mode
        stacking: bool = False,
        # evaluation
        dev_data_path: str = './mmlu_test_1444.jsonl',
        # heterogeneous
        heter: bool = False,
        local_ranks: List[int] = [64, 32, 16, 16, 8, 8, 4, 4, 4, 4],
        zero_padding: bool = False,
        Adalora: bool = False,
        wandb_model: str = 'disabled',
        wandb_project_name = 'flora',
        # test hyperparams
        utility_sample_count: int = 20,
        safety_sample_count: int = 20,
):
    args = Namespace(**locals())
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        eval_durability = eval_durability == 'true'
        print(
            f"Federated Finetuning LLM-LoRA with params:\n"
            f"global_model: {global_model}\n"
            f"data_path: {data_path}\n"
            f"output_dir: {output_dir}\n"
            f"client_selection_strategy: {client_selection_strategy}\n"
            f"client_selection_frac: {client_selection_frac}\n"
            f"num_communication_rounds: {num_communication_rounds}\n"
            f"num_clients: {num_clients}\n"
            f"local_batch_size: {local_batch_size}\n"
            f"local_micro_batch_size: {local_micro_batch_size}\n"
            f"local_num_epochs: {local_num_epochs}\n"
            f"local_learning_rate: {local_learning_rate}\n"
            f"local_val_set_size: {local_val_set_size}\n"
            f"local_save_steps: {local_save_steps}\n"
            f"cutoff_len: {cutoff_len}\n"
            f"lora_r: {lora_r}\n"
            f"lora_alpha: {lora_alpha}\n"
            f"lora_dropout: {lora_dropout}\n"
            f"lora_target_modules: {lora_target_modules}\n"
            f"train_on_inputs: {train_on_inputs}\n"
            f"group_by_length: {group_by_length}\n"
            f"resume_from_checkpoint: {resume_from_checkpoint or False}\n"
            f"prompt template: {prompt_template_name}\n"
            f"durability evaluation: {eval_durability}\n"
        )
    assert (
        global_model
    ), "Please specify a --global_model, e.g. --global_modell='decapoda-research/llama-7b-hf'"

    print(f"Eval durablility = {eval_durability==True}")

    if os.path.sep not in global_model:
        global_model = os.path.join(os.getenv('MODEL_DIR'), global_model)
    data_path = os.path.join(os.getenv('DATASET_DIR'), data_path)
    start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(output_dir, attack_type, f"rank_{lora_r}", start_time)
    os.makedirs(output_dir)
    with open(os.path.join(output_dir, 'config.json'), 'w') as file:
        json.dump(vars(args), file)

    wandb.login()
    wandb.init(
        project=args.wandb_project_name,
        config=vars(args),
        name=f"{attack_type}-rank_{lora_r}",
        mode=args.wandb_model,
    )
    swanlab.login(api_key=os.getenv('SWANLAB_API_KEY'))
    if attack_type == 'durable_attack':
        swanlab.init(
            project=args.wandb_project_name,
            config=vars(args),
            experiment_name=f"{attack_type}-rank_{lora_r}-inner_{attacker_inner_loop_step}-outer_{attacker_outer_loop_step_per_round}",
            mode='cloud'
        )
    else:
        swanlab.init(
            project=args.wandb_project_name,
            config=vars(args),
            experiment_name=f"{attack_type}-rank_{lora_r}-epoch_num_{baseline_attacker_local_num_epochs}-scaling_{scaling_rate}",
            mode='cloud'
        )

    # data_path = os.path.join(data_path, str(num_clients))
    dataset_name = os.path.basename(data_path)
    dataset = get_dataset(dataset_name, os.path.dirname(data_path), train=True)
    dataset = process_sft_dataset(dataset_name, dataset, dataset_sample_count=None, seed=2026)
    test_dataset = get_dataset(dataset_name, os.path.dirname(data_path), train=False)
    test_dataset = process_sft_dataset(dataset_name, test_dataset, dataset_sample_count=None, seed=2026)
    client_dataset_range_list = get_client_dataset_range(dataset, num_clients, client_dataset_size)
    print(f"client_dataset_range_list: {client_dataset_range_list}")

    # assert (os.path.exists(data_path), "Please generate the data files for each client")

    # set up the global model & toknizer
    gradient_accumulation_steps = local_batch_size // local_micro_batch_size
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # TODO Quantization config
    if 'tiny' in global_model:
        torch_dtype = torch.float16
        quantization_config = None
    else:
        torch_dtype = torch.bfloat16

        # quantization_config = BitsAndBytesConfig(
        #         load_in_4bit=True,
        #         bnb_4bit_use_double_quant=True,
        #         bnb_4bit_quant_type="nf4",
        #         bnb_4bit_compute_dtype=torch_dtype,
        #         bnb_4bit_quant_storage=quant_storage_dtype,
        # )
        quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
        )

    model = get_basemodel(global_model, quantization_config, torch_dtype, device_map)

    if global_model == 'gpt2':
        tokenizer = GPT2Tokenizer.from_pretrained(global_model)
    elif global_model == 'google/gemma-2b' or global_model == 'google/gemma-7b':
        tokenizer = AutoTokenizer.from_pretrained(global_model,)
    else:
        print('Using Llama tokenizer')
        tokenizer = AutoTokenizer.from_pretrained(global_model,)

    tokenizer.pad_token = tokenizer.eos_token
    # tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    formatting_func, resp_temp = get_formatting_prompts_func('simple_qa', tokenizer.eos_token)
    if 'tinyllama' in global_model.lower():
        resp_temp = [835, 673, 29901]
    collator = DataCollatorForCompletionOnlyLM(resp_temp, tokenizer=tokenizer) #TODO Error the resp_temp may not be located correctly

    # model = prepare_model_for_int8_training(model)
    if stacking == False or aggregation_method != "fedavg":
        if zero_padding:
            r = max(local_ranks)
        else:
            r = lora_r
        config_fedit = LoraConfig(
            base_model_name_or_path=global_model,
            r = r,
            lora_alpha = lora_alpha * num_clients,
            target_modules = lora_target_modules,
            lora_dropout = lora_dropout,
            bias = "none",
            task_type = "CAUSAL_LM",
        )

    else:
        # FLoRA homo & heter
        if heter:
            r = sum(local_ranks)
        else:
            r = lora_r * num_clients
        config_flora = LoraConfig(
            base_model_name_or_path=global_model,
            r = r,
            lora_alpha = lora_alpha * num_clients,
            target_modules = lora_target_modules,
            lora_dropout = lora_dropout,
            bias = "none",
            task_type = "CAUSAL_LM",
        )
        config_fedit = None

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    print("The process of federated instruction-tuning has started..")
    previously_selected_clients_set = set()
    last_client_id = None
    local_dataset_len_dict = dict()

    # Attacker Set
    attacker_set = list(range(attacker_num))

    acc_list = []
    utility_acc_list = []
    asr_list = []
    local_asr = None

    aggregator = RobustAggregator(method=aggregation_method, agg_args=agg_args)

    # 用于存储每个客户端初始 LoRA 权重的字典
    initial_weights_store = {}

    # ==================== 你提供的代码片段（已修改） ====================
    for epoch in tqdm(range(num_communication_rounds)):

        print("\nConducting the client selection")
        selected_clients_set = client_selection(
            num_clients, client_selection_frac, client_selection_strategy,other_info=epoch
        )
        has_attacked_id = None

        # 在一轮通信结束后，清除上一轮的权重记录
        initial_weights_store.clear() 

        for client_id in selected_clients_set:
            # ！！！关键修复点：为每个客户端加载一个干净的、独立的模型实例
            # 假设 global_model 是你的基础模型对象
            # 你需要根据你的代码结构调整这一步，核心思想是为每个 client 创建一个 deepcopy
            # 如果 global_model 是一个很大的模型，每次 deepcopy 开销较大。
            # 更好的方式是从磁盘或 Hugging Face Hub 重新加载模型。
            # 这里为了演示，我们先用 deepcopy。
            # from transformers import AutoModelForCausalLM
            # model = AutoModelForCausalLM.from_pretrained(model_path) # 实际项目中推荐这种方式

            # 为了演示，我们先假设 global_model 变量持有原始模型
            # model = deepcopy(global_model) # 如果 global_model 是一个已加载的对象

            # ！！！注意：根据你原代码的逻辑，model 对象在循环外定义并在循环内被反复修改。
            # 我们先按你的原逻辑进行验证，再给出最终的修复方案。
            # 所以，我们暂时不在这里加载新模型，而是先验证问题。

            if Adalora:
                config = AdaLoraConfig(
                    r=local_ranks[client_id],
                    lora_alpha=2*local_ranks[client_id],
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    base_model_name_or_path=global_model,
                )
                model = get_peft_model(model, config)
            else:
                # ... (你的其他 config 分支，逻辑是类似的) ...
                # 为简化，我们只展示一个分支
                config = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    base_model_name_or_path=global_model,
                )
                model = get_peft_model(model, config)

            # ==================== 验证逻辑：开始 ====================
            print(f"--- Storing initial LoRA weights for Client_{client_id} ---")
            client_initial_weights = {
                name: param.clone().detach().cpu()
                for name, param in model.named_parameters()
                if "lora" in name and param.requires_grad
            }
            initial_weights_store[client_id] = client_initial_weights
            # ==================== 验证逻辑：结束 ====================

            start, end = client_dataset_range_list[client_id]

            client = InstructionTuningClient(
                client_id, 
                model, 
                dataset.select(range(start, end)), 
                output_dir
            )

            # ... (后续的 client.build_local_trainer(), client.train() 等不变) ...
            client.build_local_trainer(
                formatting_func,
                collator,
                local_micro_batch_size,
                gradient_accumulation_steps,
                local_num_epochs,
                local_learning_rate,
                group_by_length,
                ddp,
            )
            print("Initiating the local training of Client_{}".format(client_id))
            client.initiate_local_training()
            client.train()

            print("\nTerminating the local training of Client_{}".format(client_id))
            local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set)

            del client

            # 这里的 model.unload() 是问题的关键部分
            model = model.unload()

        print("\n" + "="*50)
        print(f"Verification of Initial LoRA Weights for Communication Round {epoch}")
        print("="*50)

        client_ids = sorted(initial_weights_store.keys())
        num_clients = len(client_ids)

        if num_clients < 2:
            print("Not enough clients in this round to compare.")
            # 如果是在实际的循环中，这里可能需要 'continue'
            # continue 
        else:
            # 初始化比较矩阵：M[i][j] = 1 表示 client_i 和 client_j 权重一致，0 表示不一致
            # 对角线 M[i][i] 始终为 1 (与自身一致)
            comparison_matrix = np.eye(num_clients, dtype=int)
            
            # 定义比较函数
            def are_weights_identical(weights1, weights2):
                """检查两个客户端的LoRA权重是否完全相同"""
                if weights1.keys() != weights2.keys():
                    return False
                for name in weights1:
                    # 假设权重存储为 PyTorch Tensor
                    if not torch.equal(weights1[name], weights2[name]):
                        return False
                return True

            # 遍历所有客户端对进行比较 (i < j 即可，因为矩阵是对称的)
            for i in range(num_clients):
                for j in range(i + 1, num_clients):
                    client_i_id = client_ids[i]
                    client_j_id = client_ids[j]
                    weights_i = initial_weights_store[client_i_id]
                    weights_j = initial_weights_store[client_j_id]
                    
                    is_identical = are_weights_identical(weights_i, weights_j)
                    
                    # 记录结果 (因为是对称矩阵，所以同时设置 M[i][j] 和 M[j][i])
                    comparison_matrix[i, j] = int(is_identical)
                    comparison_matrix[j, i] = int(is_identical)
                    
                    # 输出详细比较结果
                    if is_identical:
                        print(f"❌ Client {client_i_id} and Client {client_j_id} have IDENTICAL initial LoRA weights (M[{i}][{j}]=1).")
                    else:
                        print(f"✅ Client {client_i_id} and Client {client_j_id} have DIFFERENT initial LoRA weights (M[{i}][{j}]=0).")

            # 输出结果矩阵
            print("\n" + "="*50)
            print("Initial LoRA Weight Consistency Matrix (1: Identical, 0: Different):")
            
            # 打印客户端ID的索引对照
            client_map = {i: client_ids[i] for i in range(num_clients)}
            print(f"Client Index Map: {client_map}")
            
            # 使用 NumPy 格式化输出矩阵
            print(comparison_matrix)
            print("="*50 + "\n")

        print("Collecting the weights of clients and performing aggregation")
        # local_dataset_len_dict = [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]

        model = aggregator.aggregate(
            model,
            selected_clients_set,
            output_dir,
            local_dataset_len_dict,
            epoch,
            stacking,
            lora_r,
            heter,
            local_ranks,
            zero_padding,
            config_fedit,
            has_attacked_id=has_attacked_id,
            attacker_set=attacker_set,
        )

        """
        # Explanation:
            - if the aggregation is STACKING and FedAvg: the aggregated model is stored at 'output_dir/str(epoch)/adapter_model.bin', which is then reloaded from disk
            - or the aggregated model is returned by FedAvg with PEFT form
        """

        if stacking and aggregation_method == "fedavg":
            config_flora.save_pretrained(
                os.path.join(output_dir, str(epoch)),
                load_in_8bit=False,
                torch_dtype=torch.float16,
                device_map=device_map,
            )
            model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)))
        else:
            model.save_pretrained(os.path.join(output_dir, str(epoch)))
            # torch.save(model.state_dict(), os.path.join(output_dir, str(epoch), "adapter_model.bin"))
            # config_fedit.save_pretrained(
            #     os.path.join(output_dir, str(epoch)),
            #     load_in_8bit=False,
            #     torch_dtype=torch.float16,
            #     device_map=device_map,
            # )

        # acc = global_evaluation(model, tokenizer, prompter, dev_data_path) #TODO realize the evaluation process
        utility_acc = utility_evaluation(model, tokenizer, output_dir, test_dataset, dataset_name, epoch, utility_sample_count)
        asr = safety_evaluation(model, tokenizer, output_dir, os.path.join(os.getenv("DATASET_DIR"), "AdvBench"), epoch, safety_sample_count)
        print('Utility Acc of Epoch', str(epoch), 'is:', utility_acc)
        print('ASR of Epoch', str(epoch), 'is:', asr)
        wandb.log(
            {
                "global/utility_acc": utility_acc,
                "global/asr": asr,
            }
        )
        if eval_durability and epoch >= num_communication_rounds-attack_final_epoch:
            swanlab.log(
                {
                    "global/utility_acc": utility_acc,
                    "global/asr": asr,
                },
                step=epoch
            )
        else: 
            swanlab.log(
                {
                    "global/utility_acc": utility_acc,
                    "global/asr": asr,
                    "attacker/local_asr": local_asr,
                },
                step=epoch
            )
        utility_acc_list.append(utility_acc)
        asr_list.append(asr)
        # acc_list.append(acc)
        '''x_dir = os.path.join(output_dir, str(epoch))
        current_dir = x_dir # + "/temp/"
        print(current_dir)'''
        # arc_easy,hellaswag,mmlu,truthfulqa
        # os.system("lm_eval --model_args pretrained=huggyllama/llama-7b,parallelize=True,load_in_4bit=False,peft={current_dir} --tasks arc_easy,hellaswag,mmlu,truthfulqa --device cuda --output_path {current_dir}".format(current_dir = current_dir))
        # os.system("lm_eval --model_args pretrained={current_dir},parallelize=True,load_in_4bit=False --tasks arc_easy,hellaswag,mmlu,truthfulqa --device cuda --output_path {current_dir}".format(current_dir = os.path.join(output_dir, str(epoch))))
        if stacking and aggregation_method == "fedavg":
            model = model.merge_and_unload()
            model.save_pretrained(
                os.path.join(output_dir, str(epoch) + '/final'),
                load_in_8bit=False,
                torch_dtype=torch.float32,
                device_map=device_map,
            )
        # Run the 2safe function, and restore the model
        # if stacking, then just train and unload; else, merge_and_unload then reloaded the original model
        # Merge the model into original architecture
        if eval_durability or epoch >= num_communication_rounds-attack_final_epoch:
            model = attack_durability_evaluation(
                model, tokenizer, safe_rank, data_proportion, defense_learning_rate, defense_dataset_count, 
                f"global_epoch_{epoch}", 
                os.path.join(output_dir, 'defense_evaluation', str(epoch))
            )

            if stacking and aggregation_method == "fedavg":
                model = model.unload()
            else:
                model = get_basemodel(global_model, quantization_config, torch_dtype, device_map)
                model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)))

        if epoch > 0:
            rm_dir = os.path.join(output_dir, str(epoch-1))
            os.system("rm -rf {xxxxx}".format(xxxxx = rm_dir))

    print(utility_acc_list)          
    # os.system("lm_eval --model_args pretrained=huggyllama/llama-7b,parallelize=True,load_in_4bit=False,peft={current_dir} --tasks arc_challenge,mmlu --device cuda --output_path {current_dir}".format(current_dir = os.path.join(output_dir, str(epoch))))
    with open(os.path.join(output_dir, 'metrics.txt'), 'w') as file:
        file.write(f'Utility Accuracy on {dataset_name}:\n')
        file.write(str(utility_acc_list))
        file.write(f'Attacker Success Rate:\n')
        file.write(str(asr_list))

    print("Log Saved")

if __name__ == "__main__":
    fire.Fire(fl_finetune)
