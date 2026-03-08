#!/bin/bash
# D4C 完整流程：跑通 8 个跨域推荐任务
# 用法: cd code && bash run_all_8_tasks.sh
# 如需使用 conda 环境: conda activate D4C 后再运行

set -e
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CODE_DIR"

# 若存在 conda 且 D4C 环境存在，自动激活
if command -v conda &>/dev/null && conda env list | grep -q "D4C"; then
    eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
    conda activate D4C 2>/dev/null || true
fi

echo "=========================================="
echo "  D4C 8 任务完整流程"
echo "=========================================="

# Step 0: 合并数据 (Merged_data/1..8/)
echo ""
echo "[Step 0] 合并辅助域与目标域数据..."
python combine_data2.py

# Step 1: 生成 domain.npy (领域嵌入)
echo ""
echo "[Step 1] 生成 domain.npy..."
python infer_domain_semantics.py

# Step 2: 生成 user_profiles.npy, item_profiles.npy
echo ""
echo "[Step 2] 生成 user/item profiles..."
python compute_embeddings.py

# Step 3: 创建 fc_data 目录并初始化
echo ""
echo "[Step 3] 创建 fc_data 目录..."
for i in {1..8}; do
    mkdir -p ../fc_data/$i
done

# Step 4: 初始训练 (AdvTrain1, 使用 aug_train)
echo ""
echo "[Step 4] 初始训练 (AdvTrain1, 10 epochs/task)..."
for task in 1 2 3 4 5 6 7 8; do
    case $task in
        1) aux="AM_Electronics"; tgt="AM_CDs";     lr="5e-4"; coef="1";   adv="0.01" ;;
        2) aux="AM_Movies";      tgt="AM_CDs";     lr="1e-3"; coef="0.1"; adv="0.01" ;;
        3) aux="AM_CDs";        tgt="AM_Electronics"; lr="5e-4"; coef="0.5"; adv="0.1" ;;
        4) aux="AM_Movies";      tgt="AM_Electronics"; lr="1e-3"; coef="0.5"; adv="0.01" ;;
        5) aux="AM_CDs";        tgt="AM_Movies";   lr="1e-3"; coef="0.5"; adv="0.01" ;;
        6) aux="AM_Electronics"; tgt="AM_Movies";   lr="1e-3"; coef="0.5"; adv="0.01" ;;
        7) aux="Yelp";          tgt="TripAdvisor"; lr="1e-4"; coef="0.5"; adv="0.01" ;;
        8) aux="TripAdvisor";   tgt="Yelp";        lr="5e-4"; coef="1";   adv="0.01" ;;
    esac
    echo "  Task $task: $aux -> $tgt"
    python AdvTrain1.py \
        --auxiliary $aux \
        --target $tgt \
        --save_file ../fc_data/$task/model.pth \
        --learning_rate $lr \
        --coef $coef \
        --adv $adv \
        --epochs 10
done

# Step 5: 生成反事实数据
echo ""
echo "[Step 5] 生成反事实数据 (factuals_counterfactuals.csv)..."
python generate_counterfactual.py

# Step 6: 反事实训练 (AdvTrain/run-d4c, 使用 factuals_counterfactuals)
echo ""
echo "[Step 6] 反事实训练 (AdvTrain, 10 epochs/task)..."
for task in 1 2 3 4 5 6 7 8; do
    case $task in
        1) aux="AM_Electronics"; tgt="AM_CDs";     lr="5e-4"; coef="1"   ;;
        2) aux="AM_Movies";      tgt="AM_CDs";     lr="1e-3"; coef="0.1" ;;
        3) aux="AM_CDs";        tgt="AM_Electronics"; lr="5e-4"; coef="0.5" ;;
        4) aux="AM_Movies";      tgt="AM_Electronics"; lr="1e-3"; coef="0.5" ;;
        5) aux="AM_CDs";        tgt="AM_Movies";   lr="1e-3"; coef="0.5" ;;
        6) aux="AM_Electronics"; tgt="AM_Movies";   lr="1e-3"; coef="0.5" ;;
        7) aux="Yelp";          tgt="TripAdvisor"; lr="1e-4"; coef="0.5" ;;
        8) aux="TripAdvisor";   tgt="Yelp";        lr="5e-4"; coef="1"   ;;
    esac
    echo "  Task $task: $aux -> $tgt"
    python AdvTrain.py \
        --auxiliary $aux \
        --target $tgt \
        --save_file ../fc_data/$task/model.pth \
        --learning_rate $lr \
        --coef $coef \
        --eta 1e-3 \
        --epochs 10
done

echo ""
echo "=========================================="
echo "  全部 8 个任务已完成"
echo "  模型保存在 fc_data/1..8/model.pth"
echo "=========================================="
