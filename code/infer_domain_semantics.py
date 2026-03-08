import os
import config as project_config
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# 优先使用本地模型（离线环境，服务器无网时必需）
_model_path = project_config.MPNET_MODEL_DIR
if not _model_path:
    _err = (
        "未找到 all-mpnet-base-v2 本地模型，且服务器无法联网。\n"
        "请在有网络的机器上运行: python download_mpnet_model.py\n"
        "然后将 models/all-mpnet-base-v2 拷贝到本机，或设置 MPNET_MODEL_PATH 环境变量。"
    )
    raise FileNotFoundError(_err)
tokenizer = AutoTokenizer.from_pretrained(_model_path, local_files_only=True)
model = AutoModel.from_pretrained(_model_path, local_files_only=True).to(device)

def compute_embedding(texts, tokenizer, model):
    inputs = tokenizer(texts, return_tensors='pt', truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings

def split_into_chunks(text, max_chunk_length=512):
    words = text.split()
    for i in range(0, len(words), max_chunk_length):
        yield " ".join(words[i:i + max_chunk_length])

data_folder = project_config.DATA_DIR
dataset_folders = ["AM_Electronics", "AM_CDs", "AM_Movies", "TripAdvisor", "Yelp"]

for dataset in dataset_folders:
    file_path = os.path.join(data_folder, dataset, 'train.csv')
    data = pd.read_csv(file_path)

    aggregated_reviews = " ".join(data['review'].astype(str).tolist())

    chunks = list(split_into_chunks(aggregated_reviews))

    chunk_embeddings = []
    for chunk in tqdm(chunks, desc=f"Processing {dataset}"):
        embedding = compute_embedding([chunk], tokenizer, model)
        chunk_embeddings.append(embedding)

    domain_embedding = torch.stack(chunk_embeddings).mean(dim=0).squeeze().cpu().numpy()

    output_file = os.path.join(data_folder, dataset, 'domain.npy')
    np.save(output_file, domain_embedding)
    print(f"Domain embedding saved to {output_file}")
