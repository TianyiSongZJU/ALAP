import os
import json
import argparse
import itertools
import sys


def format_arg_value(value):
    """
    格式化参数值：
    1. 布尔值、整数、浮点数 -> 直接转字符串
    2. 列表、字典 -> 使用 json.dumps 转成 JSON 字符串，外层再包裹单引号
    3. 普通字符串 -> 包裹单引号
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)

    # === 新增逻辑：如果是字典或列表，自动转为 JSON 字符串 ===
    if isinstance(value, (dict, list)):
        # separators=(',', ':') 可以去除冒号和逗号后的空格，生成紧凑的字符串
        # 结果类似于 '{"a":1,"b":2}'，内部自动带双引号
        json_str = json.dumps(value, separators=(",", ":"))
        # 外层包单引号，防止 Shell 解析
        return f"'{json_str}'"

    # 普通字符串
    return f"'{value}'"


def build_command(config):
    """根据字典构建带换行和引号的命令行字符串"""
    parts = ["python ../../../main.py"]

    # 按 key 排序，保证生成的命令参数顺序一致，便于阅读
    for key in sorted(config.keys()):
        value = config[key]
        val_str = format_arg_value(value)
        parts.append(f"    --{key} {val_str}")

    return " \\\n".join(parts)


def expand_grid_config(config):
    """
    递归处理以 'GRID-' 开头的 key。
    如果 key 以 'GRID-' 开头，则认为其 value 是一个字典，
    需要将该字典展开合并到当前 config 中，并删除原 key。
    支持嵌套（即展开后的字典里还可以包含 GRID- 开头的 key）。
    """
    while True:
        # 1. 查找当前 config 中所有以 GRID- 开头的 key
        grid_keys = [k for k in config.keys() if k.startswith("GRID-")]

        # 2. 如果没有 GRID- 开头的 key，说明展开完毕，退出循环
        if not grid_keys:
            break

        # 3. 遍历并展开
        for key in grid_keys:
            sub_config = config.pop(key)  # 取出并删除该 key

            if isinstance(sub_config, dict):
                # 将子配置合并覆盖到当前配置
                config.update(sub_config)
            else:
                print(
                    f"[Warning] Key '{key}' starts with GRID- but value is not a dict. Ignored."
                )

    return config


def load_json_config(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: 找不到配置文件 {file_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: JSON 解析失败 {file_path}: {e}")
        sys.exit(1)


def main():
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description="生成实验脚本")
    parser.add_argument("config_file", help="实验配置 JSON 文件的路径")
    args = parser.parse_args()

    # 1. 读取 JSON 配置
    full_config = load_json_config(args.config_file)

    base_config_template = full_config.get("BASE_CONFIG", {})
    grid_search_config = full_config.get("GRID_SEARCH", {})

    keys = list(grid_search_config.keys())
    values = list(grid_search_config.values())

    commands = []

    # 2. 笛卡尔积遍历 GRID_SEARCH
    for combination in itertools.product(*values):
        # A. 复制基础配置
        current_config = base_config_template.copy()

        # B. 获取当前 Grid Search 的组合参数
        grid_params = dict(zip(keys, combination))

        # C. 先将 Grid Search 的直接参数更新进去
        # (此时 GRID- 开头的 key 还是以 key: dict 的形式存在)
        current_config.update(grid_params)

        # D. 执行递归展开逻辑，处理所有的 GRID-Key
        current_config = expand_grid_config(current_config)

        # E. 动态修改 output_dir (根据展开后的最终参数)
        # 确保 attack_type 和 aggregation_method 存在，防止报错
        attack_type = current_config.get("attack_type", "unknown_attack")
        aggregation_method = current_config.get("aggregation_method", "unknown_agg")

        # 只有在 output_dir 没有被 GRID 特别指定覆盖时，才使用自动生成的路径
        # (如果你希望自动生成逻辑总是生效，可以去掉 if 判断)
        current_config["output_dir"] = os.path.join(
            base_config_template["output_dir"], attack_type, aggregation_method
        )

        # F. 生成命令
        cmd = build_command(current_config)
        commands.append(cmd)

    # ================= 保存 =================
    # 根据输入的 json 文件名生成对应的 .sh 文件名
    base_name = os.path.splitext(os.path.basename(args.config_file))[0]
    output_filename = f"./bash_script/run_{base_name}.sh"

    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("#!/bin/bash\n")
        f.write("export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}\n\n")

        for i, cmd in enumerate(commands):
            f.write(f"# Experiment {i+1}\n")
            f.write(f"echo 'Running Experiment: {i + 1} ({base_name})'\n")
            f.write(cmd + "\n\n")

    print(f"成功处理配置文件: {args.config_file}")
    print(f"已生成 {len(commands)} 条实验命令到 {output_filename}")


if __name__ == "__main__":
    main()
