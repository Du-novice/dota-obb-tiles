"""低成本探针实验：只改推理设置，不重新训练。

跑三组，都在同一个 best.pt 上：
  1) iou=0.5   —— NMS 更宽松，看 storage tank 这类"成排紧挨"的能否被救回
  2) iou=0.7   —— NMS 更严格
  3) TTA       —— 多尺度+翻转增强推理，标准涨点手段

每组的 conf 固定 0.001（ultralytics 默认评测口径），保证与训练结束时的报告可比。
用法：python scripts/val_probe.py --weights runs/sub30_det1000/weights/best.pt
"""
import argparse
import json
from pathlib import Path


from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def run(model, tag, data, imgsz, max_det, **kw):
    r = model.val(data=data, imgsz=imgsz, max_det=max_det, conf=0.001,
                  plots=False, verbose=False, workers=0, batch=2, **kw)
    box = r.box
    # per-class mAP50（r.box.ap50 与 r.names 对齐，仅含有实例的类）
    ap50 = {}
    try:
        names = r.names
        for c, v in zip(r.box.ap_class_index, r.box.ap50):
            ap50[names[int(c)]] = round(float(v), 4)
    except Exception:
        pass
    return {
        "tag": tag,
        "P": round(float(box.mp), 4),
        "R": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "ap50": ap50,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/sub30_det1000/weights/best.pt")
    ap.add_argument("--data", default="data/dota_all.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--out", default="runs/val_probe.json")
    args = ap.parse_args()

    w = str(ROOT / args.weights) if not Path(args.weights).is_absolute() else args.weights
    if not Path(w).exists():
        raise SystemExit(f"权重不存在: {w}")
    print(f"[weights] {w}")

    model = YOLO(w)
    results = []

    plan = [
        ("iou0.5", dict(iou=0.5)),
        ("iou0.7", dict(iou=0.7)),
        ("tta",    dict(augment=True)),
    ]
    for tag, kw in plan:
        print(f"\n=== {tag} ===")
        try:
            r = run(model, tag, args.data, args.imgsz, args.max_det, **kw)
        except Exception as e:
            print(f"  跳过 {tag}: {type(e).__name__}: {e}")
            continue
        print(f"  P {r['P']}  R {r['R']}  mAP50 {r['mAP50']}  mAP50-95 {r['mAP50_95']}")
        results.append(r)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out}")

    # 汇总表
    print("\n" + "=" * 66)
    print(f"{'设置':<10}{'P':>9}{'R':>9}{'mAP50':>10}{'mAP50-95':>12}")
    for r in results:
        print(f"{r['tag']:<10}{r['P']:>9.4f}{r['R']:>9.4f}{r['mAP50']:>10.4f}{r['mAP50_95']:>12.4f}")
    print("=" * 66)


if __name__ == "__main__":
    main()
