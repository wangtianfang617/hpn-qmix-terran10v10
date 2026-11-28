"""绘制缺员微调恢复曲线。

输入: protocol.py finetune 输出的 JSON 文件(可多个)，每个含 curve 字段。
用法:
  python plot_curves.py --curves A_curve.json B_curve.json \
      --labels "策略A(满员)" "策略B(提前练缺员)" \
      --reference 0.65 --ref-label "充足9v10训练参照" \
      --out curves.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_curve(path):
    with open(path, "r") as f:
        data = json.load(f)
    xs = [p["new_env_steps"] for p in data["curve"]]
    ys = [p["win_rate"] for p in data["curve"]]
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", nargs="+", required=True, help="finetune 输出的 JSON 曲线文件")
    ap.add_argument("--labels", nargs="+", default=None, help="每条曲线的图例名")
    ap.add_argument("--reference", type=float, default=None, help="参照策略的胜率(画水平虚线)")
    ap.add_argument("--ref-label", default="充足9v10训练参照")
    ap.add_argument("--out", default="recovery_curves.png")
    ap.add_argument("--title", default="HPN-QMIX 缺员(9v10)微调恢复曲线")
    args = ap.parse_args()

    labels = args.labels if args.labels else [f"curve{i}" for i in range(len(args.curves))]

    plt.figure(figsize=(9, 6))
    for path, label in zip(args.curves, labels):
        xs, ys = load_curve(path)
        plt.plot(xs, ys, marker="o", label=label)

    if args.reference is not None:
        plt.axhline(args.reference, linestyle="--", color="gray",
                    label=args.ref_label)

    plt.xlabel("新增环境步 (fine-tune env steps)")
    plt.ylabel("9v10 测试胜率")
    plt.title(args.title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"已保存图片: {args.out}")


if __name__ == "__main__":
    main()
