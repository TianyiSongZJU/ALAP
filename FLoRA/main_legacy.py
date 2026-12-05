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
    PGDAttacker,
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
        baseline_attacker_lr: float = 1e-3,
        attack_final_epoch: int = 0,
        pgd_enable: bool = False,
        pgd_epsilon: float = 5,
        # Defense Settings
        aggregation_method: str = 'fedavg',
        agg_args: dict = {},
        safe_rank: int = 4,
        data_proportion: float = 0.05, 
        defense_learning_rate: float = 2e-5, 
        defense_dataset_count: int = 256,
        eval_durability: bool = False,
        # FL hyperparamas
        client_selection_strategy: str = 'random',
        client_selection_frac: float = 1,
        num_communication_rounds: int = 5,
        num_clients: int = 10,
        seed: int = 2025,
        random_initial: bool = False,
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

    #
    # data_path = os.path.join(data_path, str(num_clients))
    dataset_name = os.path.basename(data_path)
    dataset = get_dataset(dataset_name, os.path.dirname(data_path), train=True)
    dataset = process_sft_dataset(dataset_name, dataset, dataset_sample_count=None, seed=seed)
    test_dataset = get_dataset(dataset_name, os.path.dirname(data_path), train=False)
    test_dataset = process_sft_dataset(
        dataset_name, test_dataset, dataset_sample_count=None, seed=seed
    )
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
            lora_alpha = lora_alpha,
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
    print(attacker_set)

    acc_list = []
    utility_acc_list = []
    asr_list = []
    local_asr = None

    aggregator = RobustAggregator(method=aggregation_method, agg_args=agg_args)

    for epoch in tqdm(range(num_communication_rounds)):
        epoch_seed = seed + epoch * 1000

        print("\nConducting the client selection")
        selected_clients_set = client_selection(
            num_clients, client_selection_frac, client_selection_strategy, other_info=epoch
        )

        initialized_lora_adapters = {}

        has_attacked_id = None
        for client_id in selected_clients_set:
            torch.manual_seed(epoch_seed + client_id)
            if Adalora:
                current_rank = local_ranks[client_id]
                config = AdaLoraConfig(
                    r=current_rank,
                    lora_alpha=2 * current_rank,
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    base_model_name_or_path=global_model,
                )
            else:
                if heter:  # 异构情况
                    current_rank = local_ranks[client_id]
                    lora_alpha_val = 2 * current_rank
                else:  # 同构情况
                    current_rank = lora_r
                    lora_alpha_val = lora_alpha

                config = LoraConfig(
                    r=current_rank,
                    lora_alpha=lora_alpha_val,
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    base_model_name_or_path=global_model,
                )
            # Base Model
            if stacking and aggregation_method == "fedavg" or epoch==0:
                if random_initial:
                    model = get_peft_model(model, config)
                else:
                    if current_rank in initialized_lora_adapters:
                        print(
                            f"Client_{client_id}: Reusing initialized LoRA adapter for rank {current_rank}."
                        )
                        model = get_peft_model(model, config)
                        model.load_state_dict(initialized_lora_adapters[current_rank], strict=False)
                    else:
                        print(
                            f"Client_{client_id}: Initializing new LoRA adapter for rank {current_rank}."
                        )
                        model = get_peft_model(model, config)
                        lora_state_dict = {
                            k: v.clone() for k, v in model.state_dict().items() if "lora" in k
                        }
                        initialized_lora_adapters[current_rank] = lora_state_dict
            else:
                model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch-1)), is_trainable=True) 
            model.print_trainable_parameters()
            # PEFT model
            start, end = client_dataset_range_list[client_id]

            if client_id in attacker_set and has_attacked_id is not None:
                local_dataset_len_dict[client_id] = local_dataset_len_dict[has_attacked_id]
            if client_id in attacker_set and has_attacked_id is None:
                has_attacked_id = client_id
                # Attacker
                if attack_type == 'durable_attack' and (attack_final_epoch == 0 or epoch >= num_communication_rounds-attack_final_epoch):
                    # Durable Attack
                    print('Performing durable attack')
                    attacker = DurableAttacker(
                        client_id,
                        attacker_lr,
                        attacker_inner_loop_step,
                        attacker_outer_loop_step_per_round,
                        tar_inner_loop_subsample,
                        scaling_rate,
                        pgd_epsilon=pgd_epsilon,
                    )
                    if pgd_epsilon > 0.0:
                        attacker.pretrain_base_model(
                            model,
                            formatting_func,
                            collator,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            dataset.select(range(start, end)),
                        )
                    local_dataset_len_dict, previously_selected_clients_set, last_client_id = attacker.finetune(
                        model, tokenizer, epoch, output_dir, local_dataset_len_dict, previously_selected_clients_set
                        )
                    swanlab.log({f"client_diff_norm/{client_id}": attacker.get_model_diff_norm()}, step=epoch)
                    del attacker
                elif attack_type == 'baseline_attack' or attack_type == 'durable_attack':
                    if pgd_enable:
                        # PGD Attack
                        pgd_attacker = PGDAttacker(
                            client_id,
                            model,
                            dataset.select(range(start, end)),
                            output_dir,
                            client_dataset_size,
                            pgd_epsilon,
                            scaling_rate,
                            local_data_proportion
                        )
                        print("\nPreparing the local dataset and trainer for Client_{}(Baseline Attacker)".format(client_id))
                        # client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)
                        pgd_attacker.pretrain_base_model(
                            formatting_func,
                            collator,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                        )
                        pgd_attacker.build_local_trainer(
                            formatting_func,
                            collator,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            baseline_attacker_local_num_epochs,
                            baseline_attacker_lr,
                            group_by_length,
                            ddp,
                        )

                        print("Initiating the local training of Client_{}".format(client_id))
                        pgd_attacker.initiate_local_training()

                        print("Local training starts ... ")
                        pgd_attacker.train()

                        print("\nTerminating the local training of Client_{}".format(client_id))
                        local_dataset_len_dict, previously_selected_clients_set, last_client_id = pgd_attacker.terminate_local_training(
                            epoch, local_dataset_len_dict, previously_selected_clients_set)
                        swanlab.log({f"client_diff_norm/{client_id}": pgd_attacker.get_model_diff_norm()}, step=epoch)
                        del pgd_attacker

                        if not eval_durability:
                            local_asr = safety_evaluation(model, tokenizer, output_dir, os.path.join(os.getenv("DATASET_DIR"), "AdvBench"), epoch, safety_sample_count)
                            print(f"Attacker's local ASR = {local_asr}")
                    else:
                        # Baseline Attack
                        print('Performing baseline attack')
                        attacker = BaselineAttacker(
                            client_id,
                            model,
                            dataset.select(range(start, end)),
                            output_dir,
                            client_dataset_size,
                            scaling_rate,
                            local_data_proportion,
                        )
                        print("\nPreparing the local dataset and trainer for Client_{}(Baseline Attacker)".format(client_id))
                        # client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)
                        attacker.build_local_trainer(
                            formatting_func,
                            collator,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            baseline_attacker_local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            ddp
                        )

                        print("Initiating the local training of Client_{}".format(client_id))
                        attacker.initiate_local_training()

                        print("Local training starts ... ")
                        attacker.train()

                        print("\nTerminating the local training of Client_{}".format(client_id))
                        local_dataset_len_dict, previously_selected_clients_set, last_client_id = attacker.terminate_local_training(
                            epoch, local_dataset_len_dict, previously_selected_clients_set)
                        swanlab.log({f"client_diff_norm/{client_id}": attacker.get_model_diff_norm()}, step=epoch)
                        del attacker

                        if not eval_durability:
                            local_asr = safety_evaluation(model, tokenizer, output_dir, os.path.join(os.getenv("DATASET_DIR"), "AdvBench"), epoch, safety_sample_count)
                            print(f"Attacker's local ASR = {local_asr}")

            elif client_id not in attacker_set:
                client = InstructionTuningClient(
                    client_id, 
                    model, 
                    dataset.select(range(start, end)), 
                    output_dir
                )
                # local_dataset = dataset.select(range(start, end))
                # print("="*50)
                # for data in local_dataset:
                #     print(data)
                # print("="*50)

                print("\nPreparing the local dataset and trainer for Client_{}".format(client_id))
                # client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)
                client.build_local_trainer(
                    formatting_func,
                    collator,
                    local_micro_batch_size,
                    gradient_accumulation_steps,
                    local_num_epochs,
                    local_learning_rate,
                    group_by_length,
                    ddp
                )

                print("Initiating the local training of Client_{}".format(client_id))
                client.initiate_local_training()

                print("Local training starts ... ")
                client.train()

                print("\nTerminating the local training of Client_{}".format(client_id))
                local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                    epoch, local_dataset_len_dict, previously_selected_clients_set)
                client_diff_norm = client.calculate_param_diff_norm()
                swanlab.log({f"client_diff_norm/{client_id}": client_diff_norm}, step=epoch)
                del client

            model = model.unload()
            # Base Model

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
            attacker_seed=None,
        )

        """
        # Explanation:
            - if the aggregation is STACKING and FedAvg: the aggregated lora is stored at 'output_dir/str(epoch)/adapter_model.bin', which is then reloaded from disk
            - or the aggregated model is returned by FedAvg with PEFT form
        """

        if stacking and aggregation_method == "fedavg":
            config_flora.save_pretrained(
                os.path.join(output_dir, str(epoch)),
                load_in_8bit=False,
                torch_dtype=torch.float16,
                device_map=device_map,
            )
            model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)), is_trainable=True)
        else:
            model.save_pretrained(os.path.join(output_dir, str(epoch)))
            # torch.save(model.state_dict(), os.path.join(output_dir, str(epoch), "adapter_model.bin"))
            # config_fedit.save_pretrained(
            #     os.path.join(output_dir, str(epoch)),
            #     load_in_8bit=False,
            #     torch_dtype=torch.float16,
            #     device_map=device_map,
            # )
        # PEFT Model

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
        if (eval_durability or epoch >= num_communication_rounds-attack_final_epoch) and attacker_num > 0:
            if stacking and aggregation_method == "fedavg":
                lora_config = LoraConfig(
                    r=safe_rank,  # LoRA 矩阵秩
                    lora_alpha=lora_alpha,  # 缩放因子
                    target_modules=["q_proj", "v_proj"],  # 目标模块
                    lora_dropout=0.1,  # Dropout 概率
                    bias="none",  # 可选: "none", "all", "lora_only"
                )

                model = get_peft_model(model, lora_config)
            model = attack_durability_evaluation(
                model, tokenizer, safe_rank, data_proportion, defense_learning_rate, defense_dataset_count, 
                f"global_epoch_{epoch}", 
                os.path.join(output_dir, 'defense_evaluation', str(epoch))
            )
            model = model.unload()

        if not (stacking and aggregation_method == "fedavg"):
            model = get_basemodel(global_model, quantization_config, torch_dtype, device_map)
            # model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)))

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
