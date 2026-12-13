"""统一的 OBB 训练入口。

所有实验都走这个脚本，保证协议一致（同样的 imgsz / batch / seed / 数据划分），
这样实验之间才可比。报告里"实验设置"一节直接照抄这里的默认值。

用法：
    F:\\anaconda\\envs\\DL\\python.exe scripts\\train_obb.py --data data/dota_subset.yaml --name baseline_n
    F:\\anaconda\\envs\\DL\\python.exe scripts\\train_obb.py --data data/dota_subset.yaml --model yolov8s-obb.pt --batch 2 --name baseline_s
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="YOLO-OBB training with a fixed protocol")
    p.add_argument("--model", default="yolov8n-obb.pt", help="权重文件（本地路径或模型名）")
    p.add_argument("--data", default="data/dota_subset.yaml", help="数据集 yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4, help="4GB 显存建议 4；跑 s 模型降到 2")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="exp", help="实验名（输出到 runs/ 下）")
    p.add_argument("--workers", type=int, default=0, help="Windows 上 0 最稳")
    p.add_argument("--max-det", type=int, default=300,
                   help="每张图最多输出多少个框，NMS 之后做一次 [:N] 截断。"
                        "注意：实测 300->1000 对 DOTA 无提升（模型本来就输出不了那么多），别指望它涨点")
    p.add_argument("--no-amp", action="store_true", help="关掉混合精度（显存够就别关）")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    model_path = args.model
    local = ROOT / Path(args.model).name
    if local.exists():
        model_path = str(local)

    model = YOLO(model_path)
    results = model.train(
        data=str((ROOT / args.data) if not Path(args.data).is_absolute() else args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        amp=not args.no_amp,
        workers=args.workers,
        max_det=args.max_det,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        save=True,
        val=True,
        resume=args.resume,
    )

    print("\n" + "=" * 60)
    print("RUN_DIR :", results.save_dir)
    print("METRICS :", results.results_dict)
    print("=" * 60)
    print("把上面这行 METRICS 抄进 experiments.csv")


if __name__ == "__main__":
    main()
