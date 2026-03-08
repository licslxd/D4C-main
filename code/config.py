import os

# 项目根目录（D4C-main1），code/、data/、fc_data/、Merged_data/ 的父目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 常用路径
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FC_DATA_DIR = os.path.join(PROJECT_ROOT, "fc_data")
MERGED_DATA_DIR = os.path.join(PROJECT_ROOT, "Merged_data")
LOG_DIR = os.path.join(PROJECT_ROOT, "log")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
TOKENIZER_DIR = os.path.join(MODEL_DIR, "t5-small-tokenizer")
if not os.path.isdir(TOKENIZER_DIR):
    TOKENIZER_DIR = os.path.join(PROJECT_ROOT, "t5-small-tokenizer")

# sentence-transformers/all-mpnet-base-v2 本地路径（离线用）
def _resolve_mpnet_path():
    # 1. 环境变量
    p = os.environ.get("MPNET_MODEL_PATH")
    if p and os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    # 2. models/all-mpnet-base-v2
    p = os.path.join(MODEL_DIR, "all-mpnet-base-v2")
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    # 3. 项目根目录
    p = os.path.join(PROJECT_ROOT, "all-mpnet-base-v2")
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    # 4. HuggingFace 缓存 ~/.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/<rev>/
    hf_cache = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    cache_dir = os.path.join(hf_cache, "models--sentence-transformers--all-mpnet-base-v2", "snapshots")
    if os.path.isdir(cache_dir):
        for rev in sorted(os.listdir(cache_dir), reverse=True):
            p = os.path.join(cache_dir, rev)
            if os.path.isfile(os.path.join(p, "config.json")):
                return p
    return None

MPNET_MODEL_DIR = _resolve_mpnet_path()

task_configs = {
    1: {
        "auxiliary": "AM_Electronics",
        "target": "AM_CDs",
        "lr": 5e-4,
        "coef": 1,
        "adv": 0.01
    },
    2: {
        "auxiliary": "AM_Movies",
        "target": "AM_CDs",
        "lr": 1e-3,
        "coef": 0.1,
        "adv": 0.01
    },
   3: {
        "auxiliary": "AM_CDs",
        "target": "AM_Electronics",
        "lr": 5e-4,
        "coef": 0.5,
        "adv": 0.1
    },
   4: {
        "auxiliary": "AM_Movies",
        "target": "AM_Electronics",
        "lr": 1e-3,
        "coef": 0.5,
        "adv": 0.01
    },
   5: {
        "auxiliary": "AM_CDs",
        "target": "AM_Movies",
        "lr": 1e-3,
        "coef": 0.5,
        "adv": 0.01
    },
   6: {
        "auxiliary": "AM_Electronics",
        "target": "AM_Movies",
        "lr": 1e-3,
        "coef": 0.5,
        "adv": 0.01
    },
    7: {
        "auxiliary": "Yelp",
        "target": "TripAdvisor",
        "lr": 1e-4,
        "coef": 0.5,
        "adv": 0.01
    },
    8: {
        "auxiliary": "TripAdvisor",
        "target": "Yelp",
        "lr": 5e-4,
        "coef": 1,
        "adv": 0.01
    }
}

def get_task_config(task_idx):
    return task_configs.get(task_idx, None)
