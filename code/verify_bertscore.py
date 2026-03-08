#!/usr/bin/env python
"""
BERTScore 独立验证脚本
用法:
  python verify_bertscore.py                    # 使用默认样本
  python verify_bertscore.py --device cuda       # 指定设备
  python verify_bertscore.py --model base         # 强制使用 base 模型（显存紧张时）
"""
import os
import sys
import argparse
import torch
from bert_score import score as bertscore_score

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CODE_DIR)
_BERTSCORE_MODEL_PATH = os.environ.get(
    "BERTSCORE_MODEL_PATH",
    os.path.join(_PROJECT_ROOT, "models", "deberta-xlarge-mnli"),
)

# 候选模型配置
MODEL_CONFIGS = {
    "xlarge_local": (os.path.abspath(_BERTSCORE_MODEL_PATH), 40) if os.path.isdir(_BERTSCORE_MODEL_PATH) else None,
    "xlarge": ("microsoft/deberta-xlarge-mnli", None),
    "base": ("microsoft/deberta-base-mnli", 9),
}

DEFAULT_PREDICTIONS = [
    "This product is great and I love it.",
    "The quality is excellent, would buy again.",
    "Fast shipping, good packaging.",
]
DEFAULT_REFERENCES = [
    "This item is wonderful and I really like it.",
    "The quality is outstanding, would purchase again.",
    "Quick delivery, sturdy packaging.",
]


def run_bertscore(predictions, references, model_type, num_layers, device, batch_size=16, rescale=True):
    """执行 BERTScore 计算"""
    preds = [p.strip() if isinstance(p, str) and p.strip() else " " for p in predictions]
    refs = [r.strip() if isinstance(r, str) and r.strip() else " " for r in references]
    try:
        P, R, F1 = bertscore_score(
            preds, refs,
            lang="en",
            model_type=model_type,
            num_layers=num_layers,
            rescale_with_baseline=rescale,
            batch_size=batch_size,
            device=device,
        )
        return float(P.mean()) * 100, float(R.mean()) * 100, float(F1.mean()) * 100
    except Exception as e:
        if rescale:
            return run_bertscore(predictions, references, model_type, num_layers, device, batch_size, rescale=False)
        raise e


def main():
    parser = argparse.ArgumentParser(description="BERTScore 验证脚本")
    parser.add_argument("--device", type=str, default=None,
                        help="cuda/cpu，默认自动检测")
    parser.add_argument("--model", type=str, default="auto",
                        choices=["auto", "xlarge_local", "xlarge", "base"],
                        help="模型选择: auto=按优先级尝试, xlarge_local/base=指定模型")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pred", type=str, nargs="+", default=None,
                        help="预测文本，空格分隔")
    parser.add_argument("--ref", type=str, nargs="+", default=None,
                        help="参考文本，需与 pred 一一对应")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    predictions = args.pred or DEFAULT_PREDICTIONS
    references = args.ref or DEFAULT_REFERENCES

    if len(predictions) != len(references):
        print("错误: pred 与 ref 数量必须一致")
        sys.exit(1)

    print("=" * 60)
    print("BERTScore 验证")
    print("=" * 60)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"样本数: {len(predictions)}")
    print()

    configs_to_try = []
    if args.model == "auto":
        configs_to_try = [
            ("xlarge_local", MODEL_CONFIGS["xlarge_local"]),
            ("xlarge", MODEL_CONFIGS["xlarge"]),
            ("base", MODEL_CONFIGS["base"]),
        ]
    else:
        cfg = MODEL_CONFIGS.get(args.model)
        if cfg is None and args.model == "xlarge_local":
            print("本地 xlarge 模型不存在，跳过")
            configs_to_try = [("xlarge", MODEL_CONFIGS["xlarge"]), ("base", MODEL_CONFIGS["base"])]
        else:
            configs_to_try = [(args.model, cfg or MODEL_CONFIGS["base"])]

    for name, cfg in configs_to_try:
        if cfg is None:
            continue
        model_type, num_layers = cfg
        print(f"尝试模型: {name} ({model_type})")
        try:
            P, R, F1 = run_bertscore(
                predictions, references,
                model_type=model_type,
                num_layers=num_layers,
                device=device,
                batch_size=args.batch_size,
            )
            print(f"  BERTScore: {F1:.2f}  (P={P:.2f}, R={R:.2f})")
            print()
            print("=" * 60)
            print("验证通过")
            print("=" * 60)
            return 0
        except Exception as e:
            print(f"  失败: {e}")
            continue

    print("所有模型均失败")
    sys.exit(1)


if __name__ == "__main__":
    main()
