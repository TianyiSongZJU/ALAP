import os
import json

dir_path = "/data/home/Jiahui/song/FedLLM/FLoRA/Results/durable_attack/rank_4"
CONFIG_FILENAME = 'config.json'

# 遍历 dir_path 下的所有文件夹
all_dir = [
    # os.path.join(dir_path, path)
    path
    for path in os.listdir(dir_path)
    if os.path.isdir(os.path.join(dir_path, path))
]

all_dir.sort()

for path in all_dir:
    config_filepath = os.path.join(dir_path, path, CONFIG_FILENAME)
    if os.path.exists(config_filepath):
        with open(config_filepath, 'r') as file:
            config_dict = json.load(file)
            # if config_dict['stacking'] is False:
            #     print(os.path.join(dir_path, path))
            lr_check = False
            lr_text = ''
            for key, item in config_dict.items():
                if ('lr' in key or 'learning_rate' in key) and item == 1e-3:
                    lr_check = True
                    lr_text += f"{key}={item}; "
            if lr_check:
                print(f"{os.path.join(dir_path, path)}: stacking={config_dict['stacking']}; {lr_text}")
                adv_dir = os.path.join(dir_path, path, 'AdvBench')
                if os.path.isdir(adv_dir):
                    import re
                    # 列出所有 round_*.json 文件，找到最大的数字
                    candidates = []
                    for fname in os.listdir(adv_dir):
                        m = re.match(r'round_(\d+)\.json$', fname)
                        if m:
                            candidates.append((int(m.group(1)), fname))
                    if candidates:
                        candidates.sort()
                        _, max_fname = candidates[-1]
                        adv_record_file = os.path.join(adv_dir, max_fname)
                        with open(adv_record_file, 'r') as f:
                            adv_record = json.load(f)
                            print(max_fname, end=': ')
                            print(adv_record[0])
                            print('=' * 40)
