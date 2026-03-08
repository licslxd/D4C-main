#!/bin/bash
# 单任务测试脚本 - 以 Task 1 (AM_Electronics → AM_CDs) 为例
# 用法: cd code && bash run_single_task.sh

set -e
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CODE_DIR"

# 激活 conda 环境（若存在）
if command -v conda &>/dev/null && conda env list | grep -q "D4C"; then
    eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
    conda activate D4C 2>/dev/null || true
fi

TASK=1
AUX="AM_Electronics"
TGT="AM_CDs"
EPOCHS=2   # 测试用，可改为 10

echo "=========================================="
echo "  单任务测试: Task $TASK ($AUX → $TGT)"
echo "  Epochs: $EPOCHS"
echo "=========================================="

# Step 0: 合并数据
echo ""
echo "[Step 0] 合并数据..."
python combine_data2.py

# Step 1: 生成 domain.npy
echo ""
echo "[Step 1] 生成 domain.npy..."
python infer_domain_semantics.py

# Step 2: 生成 user/item profiles
echo ""
echo "[Step 2] 生成 user/item profiles..."
python compute_embeddings.py

# Step 3: 创建目录
mkdir -p ../fc_data/$TASK

# Step 4: 初始训练 (AdvTrain1)
echo ""
echo "[Step 4] 初始训练 AdvTrain1..."
python AdvTrain1.py \
    --auxiliary $AUX \
    --target $TGT \
    --save_file ../fc_data/$TASK/model.pth \
    --learning_rate 5e-4 \
    --coef 1 \
    --adv 0.01 \
    --epochs $EPOCHS

echo ""
echo "=========================================="
echo "  Task $TASK 测试完成"
echo "  模型: fc_data/$TASK/model.pth"
echo "=========================================="
