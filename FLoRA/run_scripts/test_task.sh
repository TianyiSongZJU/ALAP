#!/bin/bash

# --- 脚本头信息 ---
echo "========================================"
echo "🚀 Dispatch 测试任务已启动"
echo "📅 时间: $(date)"
echo "💻 节点: $(hostname)"
echo "📂 目录: $(pwd)"
echo "----------------------------------------"

# --- 验证环境变量注入 ---
# 这一步用于确认 lab_manager.py 是否成功传递了你指定的 GPU ID
echo "🔍 检查环境变量:"
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "❌ CUDA_VISIBLE_DEVICES 未设置 (或为空)"
else
    echo "✅ CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
fi
echo "========================================"

# --- 模拟长时间运行的任务 (CPU Only) ---
# 总共运行 60 秒 (2秒 x 30次)
TOTAL_STEPS=60

for (( i=1; i<=TOTAL_STEPS; i++ ))
do
    echo "[Run] 正在模拟计算... 步骤 $i / $TOTAL_STEPS"
    
    # 模拟日志输出到 stderr (用于测试 2>&1 重定向)
    if (( i % 5 == 0 )); then
        echo "[Info] 这是一个模拟的中间检查点 (Checkpoint)" >&2
    fi
    
    sleep 2
done

echo "========================================"
echo "✅ 测试任务完成，准备退出。"
echo "========================================"