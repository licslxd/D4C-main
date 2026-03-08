# #!/bin/bash
# set -e  # 任一命令失败立即停止

# echo "🚀 Starting training all tasks (10 epochs per task)..."

# # ----------------------------
# # Task 1: AM_Electronics → AM_CDs
# echo "🔥 Training Task 1: AM_Electronics → AM_CDs (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_Electronics \
#   --target AM_CDs \
#   --save_file 1/model.pth \
#   --learning_rate 5e-4 \
#   --coef 1 \
#   --adv 0.01 \
#   --epochs 10

# # ----------------------------
# # Task 2: AM_Movies → AM_CDs
# echo "🔥 Training Task 2: AM_Movies → AM_CDs (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_Movies \
#   --target AM_CDs \
#   --save_file 2/model.pth \
#   --learning_rate 1e-3 \
#   --coef 0.1 \
#   --adv 0.01 \
#   --epochs 10

# # ----------------------------
# # Task 3: AM_CDs → AM_Electronics
# echo "🔥 Training Task 3: AM_CDs → AM_Electronics (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_CDs \
#   --target AM_Electronics \
#   --save_file 3/model.pth \
#   --learning_rate 5e-4 \
#   --coef 0.5 \
#   --adv 0.1 \
#   --epochs 10

# # ----------------------------
# # Task 4: AM_Movies → AM_Electronics
# echo "🔥 Training Task 4: AM_Movies → AM_Electronics (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_Movies \
#   --target AM_Electronics \
#   --save_file 4/model.pth \
#   --learning_rate 1e-3 \
#   --coef 0.5 \
#   --adv 0.01 \
#   --epochs 10

# # ----------------------------
# # Task 5: AM_CDs → AM_Movies
# echo "🔥 Training Task 5: AM_CDs → AM_Movies (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_CDs \
#   --target AM_Movies \
#   --save_file 5/model.pth \
#   --learning_rate 1e-3 \
#   --coef 0.5 \
#   --adv 0.01 \
#   --epochs 10

# ----------------------------
# Task 6: AM_Electronics → AM_Movies
# echo "🔥 Training Task 6: AM_Electronics → AM_Movies (10 epochs)"
# python AdvTrain1.py \
#   --auxiliary AM_Electronics \
#   --target AM_Movies \
#   --save_file 6/model.pth \
#   --learning_rate 1e-3 \
#   --coef 0.5 \
#   --adv 0.01 \
#   --epochs 10

# ----------------------------
# Task 7: Yelp → TripAdvisor
echo "🔥 Training Task 7: Yelp → TripAdvisor (10 epochs)"
python AdvTrain1.py \
  --auxiliary Yelp \
  --target TripAdvisor \
  --save_file ../fc_data/7/model.pth \
  --learning_rate 1e-4 \
  --coef 0.5 \
  --adv 0.01 \
  --epochs 10

# ----------------------------
# Task 8: TripAdvisor → Yelp
echo "🔥 Training Task 8: TripAdvisor → Yelp (10 epochs)"
python AdvTrain1.py \
  --auxiliary TripAdvisor \
  --target Yelp \
  --save_file ../fc_data/8/model.pth \
  --learning_rate 5e-4 \
  --coef 1 \
  --adv 0.01 \
  --epochs 10

echo "🎉 All 8 tasks completed successfully! (10 epochs each)"