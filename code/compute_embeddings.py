import os
import config as project_config
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
from tqdm.auto import tqdm

def extract_embeddings_in_batches(encoded_inputs, model, device, batch_size=8):
    # Move model to device
    model.to(device)
    model.eval()

    # Prepare for batch processing
    total_batches = (encoded_inputs.input_ids.size(0) + batch_size - 1) // batch_size
    total_embeddings = []
    for i in tqdm(range(0, encoded_inputs.input_ids.size(0), batch_size), total=total_batches, desc="Processing batches"):
        # Process inputs in batches
        batch_input_ids = encoded_inputs.input_ids[i:i+batch_size].to(device)
        batch_attention_mask = encoded_inputs.attention_mask[i:i+batch_size].to(device)
        
        with torch.no_grad():
            outputs = model(input_ids=batch_input_ids, attention_mask=batch_attention_mask)
        
        batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        total_embeddings.append(batch_embeddings)

    # Concatenate all batch embeddings
    return np.concatenate(total_embeddings, axis=0)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 优先使用本地模型（离线环境，服务器无网时必需）
    _model_path = project_config.MPNET_MODEL_DIR
    if not _model_path:
        raise FileNotFoundError(
            "未找到 all-mpnet-base-v2 本地模型。请在有网络机器运行 download_mpnet_model.py，"
            "将 models/all-mpnet-base-v2 拷贝到本机。"
        )
    tokenizer = AutoTokenizer.from_pretrained(_model_path, local_files_only=True)
    model = AutoModel.from_pretrained(_model_path, local_files_only=True)
    datasets=["AM_CDs", "AM_Electronics", "AM_Movies", "TripAdvisor","Yelp"]
    # datasets=["Yelp"]
    for dataset in datasets:
        df = pd.read_csv(os.path.join(project_config.DATA_DIR, dataset, "train.csv"))
        nusers = df['user_idx'].max() + 1
        nitems = df['item_idx'].max() + 1

        # user embeddings
        grouped_reviews = df.groupby('user_idx')['review'].apply(lambda reviews: ' '.join(reviews))
        encoded_input = tokenizer(list(grouped_reviews), padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
        embeddings = extract_embeddings_in_batches(encoded_input, model, device, batch_size=256)
        user_embeddings = np.random.rand(nusers, embeddings.shape[1]).astype(np.float32)
        user_embeddings[grouped_reviews.index] = embeddings
        out_path = os.path.join(project_config.DATA_DIR, dataset, "user_profiles.npy")
        np.save(out_path, user_embeddings)
        print(f"Saved user_profiles to {out_path}")
        
        # item embeddings
        grouped_reviews = df.groupby('item_idx')['review'].apply(lambda reviews: ' '.join(reviews))
        encoded_input = tokenizer(list(grouped_reviews), padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
        embeddings = extract_embeddings_in_batches(encoded_input, model, device, batch_size=256)
        item_embeddings = np.random.rand(nitems, embeddings.shape[1]).astype(np.float32)
        item_embeddings[grouped_reviews.index] = embeddings
        out_path = os.path.join(project_config.DATA_DIR, dataset, "item_profiles.npy")
        np.save(out_path, item_embeddings)
        print(f"Saved item_profiles to {out_path}")
        
        
