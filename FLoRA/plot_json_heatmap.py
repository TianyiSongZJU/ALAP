import os
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_json_heatmaps(directory_path, metric_name, epoch_list=[]):
    """
    读取指定目录下所有匹配 'num_metric.json' 模式的文件，
    绘制二维数组的 heatmap 子图，并按 num 排序后保存到一张大图。

    Args:
        directory_path (str): 包含 JSON 文件的目录路径。
        metric_name (str): 要匹配的 metric 名称，例如 'cos_sim'。
        output_filename (str): 保存最终图像的文件名。
    """
    file_data = []

    # 正则表达式用于匹配文件名并提取 num
    # 模式例如: 0_cos_sim.json, 12_cos_sim.json
    pattern = re.compile(rf"^(\d+)_{re.escape(metric_name)}\.json$")

    print(f"--- 正在搜索目录: {directory_path} 中匹配 '{metric_name}' 的文件 ---")

    # 遍历目录下的所有文件
    for filename in os.listdir(directory_path):
        match = pattern.match(filename)
        if match:
            # 提取 num 和完整路径
            num = int(match.group(1))
            if epoch_list and num not in epoch_list:
                continue
            full_path = os.path.join(directory_path, filename)

            try:
                # 读取 JSON 文件
                with open(full_path, 'r') as f:
                    # 假设 JSON 文件的内容就是一个二维数组
                    data = json.load(f)
                    # 检查数据是否为列表（二维数组）且非空
                    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
                        # 将 num, 文件名和数据存储起来
                        file_data.append({'num': num, 'filename': filename, 'data': np.array(data)})
                        print(f"  √ 成功读取文件: {filename} (Num: {num})")
                    else:
                        print(f"  × 警告: 文件 {filename} 中的数据不是有效的二维数组，跳过。")
            except json.JSONDecodeError:
                print(f"  × 错误: 文件 {filename} 不是有效的 JSON 格式，跳过。")
            except Exception as e:
                print(f"  × 错误: 读取文件 {filename} 时发生未知错误: {e}")

    if not file_data:
        print(f"\n--- 未找到任何匹配 '{metric_name}' 的文件。程序结束。---")
        return

    # 按照 num 的大小进行排序
    file_data.sort(key=lambda x: x['num'])

    num_plots = len(file_data)
    print(f"\n--- 找到 {num_plots} 个文件，开始绘图... ---")

    # 确定子图的布局
    # 尝试接近正方形的布局，例如 2x2, 2x3, 3x3, 3x4, 4x4 等
    # 尽量让行数和列数接近
    cols = int(np.ceil(np.sqrt(num_plots)))
    rows = int(np.ceil(num_plots / cols))

    # 创建大图和所有子图
    # figsize 可以根据子图数量调整
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)

    # 确定统一的色彩范围 (vmin, vmax)
    all_data = [item['data'] for item in file_data]
    # 排除空数据以避免错误
    if all_data:
        # 计算所有数据的最小值和最大值
        vmax = max(arr.max() for arr in all_data if arr.size > 0)
        vmin = min(arr.min() for arr in all_data if arr.size > 0)
    else:
        # 如果没有数据，设置默认值（尽管前面已经检查过 file_data 是否为空）
        vmin, vmax = 0, 1

    # 如果 vmin 和 vmax 相等（例如所有值为0），微调 vmax 以确保颜色条可见
    if vmin == vmax:
        vmax = vmin + 1

    # 用于保存最后一个子图的 Axes 对象，以便提取 colorbar
    last_im = None

    # 循环绘制每个子图
    for i, data_item in enumerate(file_data):
        row_idx = i // cols
        col_idx = i % cols
        ax = axes[row_idx, col_idx]

        data = data_item['data']
        filename = data_item['filename']

        # 绘制 heatmap
        # cbar=False 是关键，我们先不显示 colorbar，而是统一在最后绘制
        im = sns.heatmap(
            data, 
            ax=ax, 
            cmap="viridis", # 你可以根据需要更改颜色图
            cbar=False, 
            vmin=vmin, 
            vmax=vmax,
            linewidths=.5, # 可选：添加线条
            linecolor='lightgray' # 可选：设置线条颜色
        )

        # ax.set_title(f"Num: {data_item['num']} ({filename})")
        ax.set_title(metric_name)
        ax.tick_params(left=False, bottom=False) # 隐藏轴刻度

        # 保存最后一个 Image 对象，用于后续绘制统一的 colorbar
        last_im = im

    # 隐藏未使用的子图
    for i in range(num_plots, rows * cols):
        row_idx = i // cols
        col_idx = i % cols
        fig.delaxes(axes[row_idx, col_idx])

    # 调整子图间的间距
    plt.tight_layout(rect=[0, 0, 0.9, 1]) # rect 留出右侧空间给 colorbar

    # 添加统一的 colorbar (legend)
    if last_im:
        # 使用 fig.colorbar 在一个独立的位置绘制 colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7]) # [left, bottom, width, height]
        fig.colorbar(last_im.get_children()[0], cax=cbar_ax, label=f'{metric_name} Value Range')

    # 保存图像
    output_file = os.path.join(directory_path, f"{metric_name}_heatmaps.png")
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n--- 绘图完成！图像已保存为: {output_file} ---")
    plt.close(fig) # 关闭图形以释放内存


# BASE_DIR = "./Results/durable_attack/rank_4/2025-10-22_10-55-34/metrics"
BASE_DIR = "/data/sty/code/fed-llm/FLoRA/Results/Defense/MultiKrum/durable_attack/rank_4/2025-12-27_12-20-21/metrics"
plot_json_heatmaps(BASE_DIR, "cos_sim", epoch_list=[1])
plot_json_heatmaps(BASE_DIR, "distances", epoch_list=[1])
