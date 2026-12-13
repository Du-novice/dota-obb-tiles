# -*- coding: utf-8 -*-
"""
上云第一步：测真实训练速度，决定要不要在这台机器上跑完整训练。

做三件事：
  1. 打印 GPU 型号与显存（"虚拟卡"必须看这个，截图上不会写）
  2. 用 10% 数据跑 1 个 epoch（关掉验证，只测训练速度）
  3. 按实测速度推算 18 轮要多久，并给出"该不该留在这台机器上"的判定

用法：
    python scripts/bench_speed.py                  # 测 n 和 s 两个模型
    python scripts/bench_speed.py --models s       # 只测 s
    python scripts/bench_speed.py --batch 16
"""
import argparse
import os
import shutil
import sys
import time

import torch

# 18 轮、全量 19639 张、batch=B 时每轮迭代数
TRAIN_IMAGES = 19639
TARGET_EPOCHS = 18

# 判定线按「18 轮预计小时数」划，与 batch 无关（it/s 会随 batch 变，小时数不会）
# 本地 RTX 3050 Laptop 4GB 的参考值：yolov8n batch=4，18 轮约 8.6 小时
GATES = [
    (0.5, "✅ 很好", "半小时内出结果"),
    (1.5, "✅ 可接受", "1~1.5 小时"),
    (3.0, "⚠️ 勉强", "3 小时左右，看你还有多少时间"),
    (float("inf"), "❌ 不正常", "先查是否在跑 CPU / 数据盘太慢 / 被限速"),
]


def gpu_info():
    print("=" * 62)
    print("1) GPU 信息（截图上不写型号，这里才看得到）")
    print("=" * 62)
    if not torch.cuda.is_available():
        print("  ❌ torch.cuda.is_available() = False —— 这台机器用不了 GPU")
        sys.exit(2)
    p = torch.cuda.get_device_properties(0)
    print(f"  型号      : {torch.cuda.get_device_name(0)}")
    print(f"  显存      : {p.total_memory / 1024 ** 3:.1f} GB")
    print(f"  算力      : {p.major}.{p.minor}")
    print(f"  torch     : {torch.__version__} / CUDA {torch.version.cuda}")
    return p.total_memory / 1024 ** 3


def bench_one(model_name, args, gpu_gb):
    """跑 1 个 epoch 的 10% 数据，用耗时反推 it/s。"""
    from ultralytics import YOLO

    print()
    print("=" * 62)
    print(f"2) 测速：{model_name}  batch={args.batch}  fraction={args.fraction}")
    print("=" * 62)

    frac_images = int(TRAIN_IMAGES * args.fraction)
    iters = max(1, frac_images // args.batch)
    name = f"_bench_{model_name.replace('-obb.pt', '')}_{args.batch}"

    try:
        model = YOLO(model_name)
    except Exception as e:
        print(f"  ❌ 加载权重失败：{e}")
        print("     提示：把 yolov8*-obb.pt 一起传到云上，别让它现下载（GitHub 会卡）")
        return None

    t0 = time.time()
    try:
        model.train(
            data=args.data,
            epochs=1,
            fraction=args.fraction,
            batch=args.batch,
            imgsz=args.imgsz,
            amp=not args.no_amp,
            seed=0,
            name=name,
            exist_ok=True,
            plots=False,
            val=False,        # 关键：关掉验证，只测训练速度
            workers=args.workers,
            cache=False,
            verbose=False,
        )
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg:
            print(f"  ❌ 显存不足（卡片 {gpu_gb:.0f} GB）。把 --batch 减半再试。")
            return None
        raise
    t1 = time.time()

    total = t1 - t0
    startup = 20.0                       # 加载权重 + 建 dataloader 的固定开销
    train_s = max(1.0, total - startup)
    it_s = iters / train_s               # 保守估计（扣了启动开销）
    it_s_raw = iters / total             # 含启动开销的下限

    per_epoch = TRAIN_IMAGES / args.batch / max(it_s_raw, 0.1)
    per_epoch_with_val = per_epoch * 1.35   # 验证约占 35%
    total_h = per_epoch_with_val * TARGET_EPOCHS / 3600

    print(f"  迭代数    : {iters}（{frac_images} 张 / batch {args.batch}）")
    print(f"  总耗时    : {total:.1f} s（含约 {startup:.0f} s 启动开销）")
    print(f"  训练速度  : {it_s_raw:.1f} it/s（保守口径 {it_s:.1f} it/s）")
    print(f"  {TARGET_EPOCHS} 轮预计 : {total_h:.1f} 小时（含验证，按 {it_s_raw:.1f} it/s 估）")

    # 清理探针输出
    for d in (os.path.join("runs", "obb", name), os.path.join("runs", "detect", name)):
        shutil.rmtree(d, ignore_errors=True)

    return {"model": model_name, "it_s": it_s_raw, "hours": total_h}


def judge(results):
    print()
    print("=" * 62)
    print("3) 判定")
    print("=" * 62)
    for r in results:
        gate = next((g for g in GATES if r["hours"] <= g[0]), GATES[-1])
        print(f"  {r['model']:18} {r['it_s']:>7.1f} it/s   {r['hours']:>5.2f} h   {gate[1]}（{gate[2]}）")
    print()
    print("  对照：本地 RTX 3050 Laptop 4GB，yolov8n batch=4 → 18 轮 8.6 小时")
    print("  注意：it/s 会随 batch 变化（batch 4→16 约 ×4），所以判定只看「小时数」那一列")
    print()
    print("  ⚠️ 请现在回答这个问题再决定开不开训练：")
    print("     若 18 轮预计超过 3 小时，我的止损动作是 ________（关机换平台 / 继续等）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="n,s", help="逗号分隔，如 n,s 或 s 或 n,s,m")
    ap.add_argument("--data", default="data/dota_tiles.yaml")
    ap.add_argument("--batch", type=int, default=16, help="云上建议 16；24GB 卡可 32")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=0.1, help="用多少比例的训练集")
    ap.add_argument("--workers", type=int, default=8, help="Linux 上 8；Windows 用 0")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(os.path.dirname(args.data) or "."):
        print(f"❌ 找不到 {args.data}，请在 rsdet/ 目录下运行本脚本")
        sys.exit(1)

    gpu_gb = gpu_info()

    results = []
    for tag in [t.strip() for t in args.models.split(",") if t.strip()]:
        result = bench_one(f"yolov8{tag}-obb.pt", args, gpu_gb)
        if result:
            results.append(result)

    if results:
        judge(results)


if __name__ == "__main__":
    main()
