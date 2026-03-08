import pandas as pd
import os
import config as project_config

data_folder = project_config.DATA_DIR
output_base = project_config.MERGED_DATA_DIR
folder_pairs = [
    ("AM_Electronics", "AM_CDs"),
    ("AM_Movies", "AM_CDs"),
    ("AM_CDs", "AM_Electronics"),
    ("AM_Movies", "AM_Electronics"),
    ("AM_CDs", "AM_Movies"),
    ("AM_Electronics", "AM_Movies"),
    ("Yelp", "TripAdvisor"),
    ("TripAdvisor", "Yelp")
]

columns = ["user", "item", "rating", "review", "explanation", "user_idx", "item_idx"]

def merge_data(source, target, output_folder):
    # Read the train and valid CSV files
    source_train = os.path.join(data_folder, source, "train.csv")
    target_train = os.path.join(data_folder, target, "train.csv")
    source_valid = os.path.join(data_folder, source, "valid.csv")
    target_valid = os.path.join(data_folder, target, "valid.csv")

    # 读取时指定数据类型
    dtype_mapping = {
        'user': str,
        'item': str,
        'rating': float,
        'review': str,
        'explanation': str,
        'user_idx': int,
        'item_idx': int
    }
    
    source_train_data = pd.read_csv(source_train, dtype=dtype_mapping, low_memory=False)
    target_train_data = pd.read_csv(target_train, dtype=dtype_mapping, low_memory=False)
    source_valid_data = pd.read_csv(source_valid, dtype=dtype_mapping, low_memory=False)
    target_valid_data = pd.read_csv(target_valid, dtype=dtype_mapping, low_memory=False)

    # Find max user and item indices in the target domain
    max_user_idx = target_train_data["user_idx"].max()
    max_item_idx = target_train_data["item_idx"].max()

    # Increment user and item indices in the source domain
    source_train_data["user_idx"] += max_user_idx + 1
    source_train_data["item_idx"] += max_item_idx + 1
    source_valid_data["user_idx"] += max_user_idx + 1
    source_valid_data["item_idx"] += max_item_idx + 1

    # Add the domain column
    source_train_data["domain"] = "auxiliary"
    target_train_data["domain"] = "target"
    source_valid_data["domain"] = "auxiliary"
    target_valid_data["domain"] = "target"

    # Merge source and target data
    merged_train_data = pd.concat([source_train_data[columns + ["domain"]], target_train_data[columns + ["domain"]]], ignore_index=True)
    merged_valid_data = pd.concat([source_valid_data[columns + ["domain"]], target_valid_data[columns + ["domain"]]], ignore_index=True)
    
    # 再次确保数据类型正确
    merged_train_data['user'] = merged_train_data['user'].astype(str)
    merged_train_data['item'] = merged_train_data['item'].astype(str)
    merged_valid_data['user'] = merged_valid_data['user'].astype(str)
    merged_valid_data['item'] = merged_valid_data['item'].astype(str)

    # Save the merged files
    output_path = os.path.join(output_base, output_folder)
    os.makedirs(output_path, exist_ok=True)
    merged_train_data.to_csv(os.path.join(output_path, "aug_train.csv"), index=False)
    merged_valid_data.to_csv(os.path.join(output_path, "aug_valid.csv"), index=False)
    
    print(f"Saved merged data to {output_path}")

# Loop through folder pairs and merge data
for idx, (source, target) in enumerate(folder_pairs, 1):
    merge_data(source, target, str(idx))