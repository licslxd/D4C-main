# evaluate_task2.py
import os
import sys
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_CODE_DIR))
from base_utils import *
from config import DATA_DIR, MERGED_DATA_DIR, FC_DATA_DIR
import torch
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from AdvTrain import Model, Processor, evalModel, T5Tokenizer, Dataset, DatasetDict

# ----------------------------
# 配置：Task 2: AM_Movies → AM_CDs
# ----------------------------
auxiliary = "AM_Movies"
target = "AM_CDs"
task_dir = "2"                     # 对应 fc_data/2/
model_path = os.path.join(FC_DATA_DIR, task_dir, "model.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 定义任务列表（与 AdvTrain.py 一致）
tasks = [
    ("AM_Electronics", "AM_CDs"),
    ("AM_Movies", "AM_CDs"),        # ← Task 2 (index=1 → task_idx=2)
    ("AM_CDs", "AM_Electronics"),
    ("AM_Movies", "AM_Electronics"),
    ("AM_CDs", "AM_Movies"),
    ("AM_Electronics", "AM_Movies"),
    ("Yelp", "TripAdvisor"),
    ("TripAdvisor", "Yelp")
]

# 验证任务存在
task_idx = None
for idx, (aux, tgt) in enumerate(tasks):
    if aux == auxiliary and tgt == target:
        task_idx = idx + 1
        break
assert task_idx == int(task_dir), f"Task mismatch! Expected dir {task_idx}, got {task_dir}"
print(f"✅ Evaluating Task {task_idx}: {auxiliary} → {target}")

# ----------------------------
# Step 1: 从 TRAIN 集获取 nuser / nitem（关键！）
# ----------------------------
train_df = pd.read_csv(os.path.join(MERGED_DATA_DIR, task_dir, "aug_train.csv"))
nuser = int(train_df['user_idx'].max()) + 1
nitem = int(train_df['item_idx'].max()) + 1
print(f"📊 Model vocab size — Users: {nuser}, Items: {nitem}")

# ----------------------------
# Step 2: 加载验证集（用于评估）
# ----------------------------
valid_df = pd.read_csv(os.path.join(MERGED_DATA_DIR, task_dir, "aug_valid.csv"))
valid_df['item'] = valid_df['item'].astype(str)  # 兼容 tokenizer 处理

processor = Processor(auxiliary, target)
valid_dataset_hf = Dataset.from_pandas(valid_df)
encoded_valid = valid_dataset_hf.map(processor)
encoded_valid.set_format("torch")

valid_dataset = TensorDataset(
    encoded_valid['user_idx'],
    encoded_valid['item_idx'],
    encoded_valid['rating'],
    encoded_valid['explanation_idx'],
    encoded_valid['domain_idx']
)
valid_dataloader = DataLoader(valid_dataset, batch_size=128, shuffle=False)

# ----------------------------
# Step 3: 加载用户/物品/领域 profiles
# ----------------------------
def load_profile(path):
    return torch.tensor(np.load(path), dtype=torch.float)

suser_profiles = load_profile(os.path.join(DATA_DIR, auxiliary, "user_profiles.npy"))
sitem_profiles = load_profile(os.path.join(DATA_DIR, auxiliary, "item_profiles.npy"))
sdomain_profiles = load_profile(os.path.join(DATA_DIR, auxiliary, "domain.npy"))

tuser_profiles = load_profile(os.path.join(DATA_DIR, target, "user_profiles.npy"))
titem_profiles = load_profile(os.path.join(DATA_DIR, target, "item_profiles.npy"))
tdomain_profiles = load_profile(os.path.join(DATA_DIR, target, "domain.npy"))

domain_profiles = torch.cat([sdomain_profiles.unsqueeze(0), tdomain_profiles.unsqueeze(0)], dim=0)
user_profiles = torch.cat([tuser_profiles, suser_profiles], dim=0)
item_profiles = torch.cat([titem_profiles, sitem_profiles], dim=0)

# ----------------------------
# Step 4: 构建模型（参数必须与训练时一致！）
# ----------------------------
model = Model(
    nuser=nuser,
    nitem=nitem,
    ntoken=32128,
    emsize=768,
    nhead=2,
    nhid=2048,
    nlayers=2,
    dropout=0.2,
    user_profiles=user_profiles,
    item_profiles=item_profiles,
    domain_profiles=domain_profiles
).to(device)

# ----------------------------
# Step 5: 加载已保存的模型权重
# ----------------------------
print(f"📥 Loading model from: {model_path}")
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
print("✅ Model weights loaded successfully.")

# ----------------------------
# Step 6: 执行评估
# ----------------------------
print("\n🔍 Starting evaluation on validation set...")
results = evalModel(model, valid_dataloader, device)

# ----------------------------
# Step 7: 打印结果
# ----------------------------
rec = results['recommendation']
exp = results['explanation']

print("\n" + "="*70)
print("🎯 FINAL EVALUATION RESULTS")
print("="*70)
print(f"📌 Recommendation Metrics:")
print(f"   MAE  = {rec['mae']:.4f}")
print(f"   RMSE = {rec['rmse']:.4f}")
print()
print(f"📝 Explanation Metrics:")
print(f"   ROUGE-1/2/L: {exp['rouge']['1']:.4f} / {exp['rouge']['2']:.4f} / {exp['rouge']['l']:.4f}")
print(f"   BLEU-1/2/3/4: {exp['bleu']['1']:.4f} / {exp['bleu']['2']:.4f} / {exp['bleu']['3']:.4f} / {exp['bleu']['4']:.4f}")
print(f"   DIST-1/2: {exp['dist']['1']:.4f} / {exp['dist']['2']:.4f}")
print(f"   METEOR: {exp['meteor']:.4f}")
print(f"   BERTScore: {exp['bert']:.4f}")
print("="*70)