# -*- coding: utf-8 -*-
"""
虚警成因分解（fp_breakdown.py）

目的：不做"再调一个参数试试"，而是把虚警按**成因**拆开，回答三个问题：
  1. 有多少虚警是"可以修的伪影"（同类重复框、巨框、跨类重叠）？
  2. 有多少是"模型固有虚警"（孤立、小、在无目标区域）？
  3. 修掉可修的那部分，最好的情况能把 P 提到多少？

判定口径与 slide_eval.py 完全一致（同 match_predictions、同 val 标注），
保证结论能和 0.7286 那个数并排比较。

用法：
  F:\\anaconda\\envs\\DL\\python.exe scripts\\fp_breakdown.py ^
      --weights runs/tiles20/weights/best.pt --limit 12 --conf 0.001
"""
import argparse
import importlib.util
import json
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def load_slide_eval():
    """复用 slide_eval.py 的推理与匹配函数，避免两套口径漂移。"""
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("se", here / "slide_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def classify_fp(pred, conf, cls, keep_fp, img_w, img_h, dup_iou):
    """把虚警分成四桶。输入 keep_fp 是布尔掩码，只对 False 的样本分类。

    判定顺序有讲究：先判"巨框"，再判"重复"，最后剩下的才是"孤立虚警"。
    因为巨框往往同时和别的框重叠，先判重复会把巨框错算成可去重的。
    """
    idx = np.where(keep_fp)[0]
    if idx.size == 0:
        return {}
    p, c, k = pred[idx], conf[idx], cls[idx]

    long_side = np.maximum(p[:, 2], p[:, 3])          # OBB 的 w/h 就是两条边长
    area_ratio = (p[:, 2] * p[:, 3]) / float(img_w * img_h)

    buckets = {
        "giant_artifact": np.zeros(len(p), bool),      # 巨框：接近或超过窗口尺寸
        "dup_same_cls": np.zeros(len(p), bool),        # 同类重复：同类高分区已有更强的框
        "cross_cls": np.zeros(len(p), bool),           # 跨类重叠：和别类的框几乎重合
        "isolated": np.zeros(len(p), bool),            # 孤立虚警：以上都不是
    }
    buckets["giant_artifact"] = (long_side > 512) | (area_ratio > 0.02)

    # 同类/跨类重叠用概率 IoU（旋转框真实交并比），阈值取 dup_iou
    try:
        import torch
        from ultralytics.utils.metrics import batch_probiou

        t = torch.from_numpy(p.astype(np.float32))
        iou_all = batch_probiou(t, t).numpy()
    except Exception:
        iou_all = None

    if iou_all is not None:
        for i in range(len(p)):
            if buckets["giant_artifact"][i]:
                continue
            same = (k == k[i])
            same[i] = False
            cross = ~same
            cross[i] = False
            if same.any() and (iou_all[i, same] > dup_iou).any():
                buckets["dup_same_cls"][i] = True
            elif cross.any() and (iou_all[i, cross] > dup_iou).any():
                buckets["cross_cls"][i] = True

    buckets["isolated"] = ~(
        buckets["giant_artifact"] | buckets["dup_same_cls"] | buckets["cross_cls"]
    )
    return {b: float(v.sum()) for b, v in buckets.items()}, {
        "long_side_median": float(np.median(long_side)),
        "area_ratio_median": float(np.median(area_ratio)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/dota_all.yaml")
    ap.add_argument("--limit", type=int, default=12, help="跑前 N 张（按文件名排序），0=全部")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--merge-iou", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dup-iou", type=float, default=0.5, help="判重复框的重叠阈值")
    ap.add_argument("--out", default="runs/fp_breakdown.json")
    args = ap.parse_args()

    se = load_slide_eval()
    from ultralytics import YOLO

    img_dir, lab_dir, names = se.load_dataset(args.data)
    images = se.list_images(img_dir)
    if args.limit:
        images = images[: args.limit]

    infer_args = argparse.Namespace(
        tile=args.tile, overlap=args.overlap, stride=args.tile - args.overlap,
        imgsz=args.imgsz, conf=args.conf, nms_iou=args.nms_iou,
        max_det=args.max_det, batch=args.batch, device=None, mode="slide",
        merge_iou=args.merge_iou,
    )

    model = YOLO(args.weights)
    tot_pred = tot_gt = tot_tp = 0
    agg = {"giant_artifact": 0.0, "dup_same_cls": 0.0, "cross_cls": 0.0, "isolated": 0.0}
    per_img = []

    for i, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        gt, gtc = se.read_gt(lab_dir / (p.stem + ".txt"), W, H)
        pred, conf, cls = se.infer_image(model, img, infer_args)

        if len(pred) == 0:
            per_img.append({"image": p.name, "pred": 0, "gt": len(gt), "tp": 0})
            tot_gt += len(gt)
            continue

        tp = se.match_predictions(pred, cls, gt, gtc)          # (n_pred, 10)
        is_tp = tp[:, 0] if tp.size else np.zeros(len(pred), bool)
        n_tp = int(is_tp.sum())

        res = classify_fp(pred, conf, cls, ~is_tp, W, H, args.dup_iou)
        if isinstance(res, tuple):
            b, _ = res
            for k in agg:
                agg[k] += b.get(k, 0.0)

        tot_pred += len(pred)
        tot_gt += len(gt)
        tot_tp += n_tp
        per_img.append({"image": p.name, "pred": len(pred), "gt": len(gt), "tp": n_tp})
        print(f"  [{i}/{len(images)}] {p.name:<14} {W}x{H}  pred={len(pred):>5} gt={len(gt):>4} tp={n_tp:>5}", flush=True)

    n_fp = tot_pred - tot_tp
    fixable = agg["giant_artifact"] + agg["dup_same_cls"] + agg["cross_cls"]
    report = {
        "weights": args.weights,
        "conf": args.conf,
        "merge_iou": args.merge_iou,
        "n_images": len(per_img),
        "n_pred": tot_pred,
        "n_gt": tot_gt,
        "n_tp": tot_tp,
        "n_fp": n_fp,
        "precision_measured": round(tot_tp / max(tot_pred, 1), 4),
        "fp_buckets": {k: int(v) for k, v in agg.items()},
        "fp_fixable_ratio": round(fixable / max(n_fp, 1), 4),
        "precision_if_fixable_removed": round(tot_tp / max(tot_pred - fixable, 1), 4),
        "per_image": per_img,
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print(f"图像 {report['n_images']} 张 | 预测 {tot_pred} | GT {tot_gt} | TP {tot_tp} | FP {n_fp}")
    print(f"实测 P = {report['precision_measured']:.4f}")
    print("-" * 62)
    for k, v in report["fp_buckets"].items():
        print(f"  {k:<16} {v:>7}  {100*v/max(n_fp,1):>5.1f}% of FP")
    print("-" * 62)
    print(f"可修伪影占比 {100*report['fp_fixable_ratio']:.1f}%  "
          f"→ 若全修掉 P 上限 {report['precision_if_fixable_removed']:.4f}")
    print(f"已写 {out}")


if __name__ == "__main__":
    sys.exit(main())
