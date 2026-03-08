#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在有网络的机器上运行此脚本，下载 all-mpnet-base-v2 模型并保存到本地。
然后将生成的 all-mpnet-base-v2 文件夹拷贝到服务器的 D4C-main1/models/ 目录下。

用法（有网络环境）:
    python download_mpnet_model.py

输出目录: 当前目录下的 all-mpnet-base-v2/
拷贝到服务器: scp -r all-mpnet-base-v2 user@server:/path/to/D4C-main1/models/
"""
import os
import sys

# 添加项目路径
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
sys.path.insert(0, _script_dir)

def main():
    from transformers import AutoTokenizer, AutoModel
    
    model_id = "sentence-transformers/all-mpnet-base-v2"
    out_dir = os.path.join(_project_root, "models", "all-mpnet-base-v2")
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Downloading {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    
    print(f"Saving to {out_dir} ...")
    tokenizer.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    
    print(f"Done! Model saved to: {out_dir}")
    print("")
    print("若需拷贝到无网服务器，可执行:")
    print(f"  scp -r {out_dir} user@server:/path/to/D4C-main1/models/")
    print("或在服务器上设置环境变量:")
    print(f"  export MPNET_MODEL_PATH=/path/to/all-mpnet-base-v2")

if __name__ == "__main__":
    main()
