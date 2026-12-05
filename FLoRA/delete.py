import os
import shutil

# --- 配置 ---
parent_dirpath = "/data/home/Jiahui/song/FedLLM/FLoRA/Results/durable_attack/rank_4"
# 在实际运行中，将 Dry Run 设置为 False 来执行删除操作
DRY_RUN = (
    False  # 设置为 True 时只打印将要执行的操作，不实际删除；设置为 False 时实际执行删除
)

# --- 核心逻辑 ---


def remove_target_directory(target_dir):
    """
    彻底删除指定的文件夹及其所有内容。
    """
    if DRY_RUN:
        print(f"!!! [DRY RUN] 将删除整个目录: {target_dir}")
        return True  # 在 Dry Run 模式下，假定删除成功，返回 True

    print(f"**彻底删除目录**: {target_dir}")
    try:
        shutil.rmtree(target_dir)
        print(f"    - 目录 {target_dir} 已成功删除。")
        return True
    except Exception as e:
        print(f"    - **错误**: 无法删除目录 {target_dir}: {e}")
        return False


def recursive_search_and_remove(current_dir):
    """
    递归遍历当前文件夹下的所有子文件夹，并对符合条件的文件夹执行彻底删除操作。
    """
    # 获取当前目录下的所有条目名称列表。我们使用一个副本，因为在遍历时可能会删除目录。
    try:
        # 使用 os.listdir 获取列表，然后遍历这个列表
        entries = os.listdir(current_dir)
    except FileNotFoundError:
        print(f"**警告**: 路径 {current_dir} 不存在或已被删除。跳过。")
        return
    except Exception as e:
        print(f"**错误**: 遍历目录 {current_dir} 时发生异常: {e}")
        return

    for name in entries:
        subpath = os.path.join(current_dir, name)

        if not os.path.isdir(subpath):
            continue

        # 检查文件夹名称是否符合删除条件
        # 条件：以数字命名 (name.isdigit()) 或 名称为 "trainer_saved"
        if name.isdigit() or name == "trainer_saved":
            print(f"\n--- 发现目标文件夹: {subpath} ---")
            # 彻底删除该文件夹
            was_removed = remove_target_directory(subpath)

            # 如果文件夹被成功删除（或在 Dry Run 模式下），
            # 那么我们不需要对它进行递归，因为它已经不存在了。
            # 注意：在 os.listdir() 的结果上迭代时，如果删除项目，不会影响迭代本身，
            # 只是后续不能再访问这个 subpath 了。
        else:
            # 如果不符合删除条件，则递归进入该子文件夹继续搜索
            recursive_search_and_remove(subpath)


# --- 主程序入口 ---

if not os.path.isdir(parent_dirpath):
    raise FileNotFoundError(f"parent_dirpath not found: {parent_dirpath}")

if DRY_RUN:
    print("==========================================================")
    print("             *** 正在进行 Dry Run (模拟运行) ***")
    print("      将只打印操作，不会实际删除任何文件或目录。请检查输出。")
    print("       要执行实际删除，请将代码中的 DRY_RUN 设置为 False。")
    print("==========================================================")
else:
    print("==========================================================")
    print("             *** 正在进行实际删除操作 (彻底删除) ***")
    print("==========================================================")

# 从顶层父目录开始递归搜索和删除
recursive_search_and_remove(parent_dirpath)

print("\n--- 递归搜索和删除操作完成 ---")
