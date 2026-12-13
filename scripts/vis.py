"""把预测框画到图上，用于报告配图。

报告里最抓眼球的不是表格，是"原图 vs 预测"的对比图。
导师看一眼就知道你的模型有没有在工作。

用法：
    # 用训练好的权重跑 5 张验证图
    F:\\anaconda\\envs\\DL\\python.exe scripts\\vis.py --weights runs/detect/baseline_n/weights/best.pt --source data/dota_subset/images/val --limit 5

    # 指定输出目录和置信度
    F:\\anaconda\\envs\\DL\\python.exe scripts\\vis.py --weights ... --source ... --out runs/vis_baseline --conf 0.3
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="图片目录或单张图片")
    p.add_argument("--out", default="runs/vis", help="输出目录")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=5, help="最多画几张")
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights

    model = YOLO(str(weights))
    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    if src.is_dir():
        imgs = sorted([p for p in src.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    else:
        imgs = [src]
    imgs = imgs[: args.limit]

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in imgs:
        r = model.predict(str(p), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        dst = out_dir / f"{p.stem}_pred.jpg"
        r.save(filename=str(dst))
        n = 0 if r.boxes is None else len(r.boxes)
        print(f"[ok] {p.name} -> {dst.name}  boxes={n}")

    print(f"\n共 {len(imgs)} 张，输出目录：{out_dir}")


if __name__ == "__main__":
    main()
