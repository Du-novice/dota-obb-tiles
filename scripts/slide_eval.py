#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""滑窗推理 + 坐标还原 + 拼接去重 + 原图口径评测。

要解决什么问题
--------------
切片训练（用 640 瓦片训练）的模型，如果直接在 640 瓦片 val 上算 mAP，
得到的数字天然偏高（目标更大更清晰），但和"整图压到 640"的 baseline
（0.3907）不是同一把尺子 —— 瓦片 val 上也装不下横跨全图的 bridge。

本脚本做的是：把大图切成窗口 → 逐窗推理 → 坐标加回全局 → 跨窗口去重，
然后在**原图标注**上算 mAP。这样得到的数字才和 baseline 直接可比。

三种模式
--------
--mode slide : 滑窗推理（默认），论文/答辩真正该报的那个数
--mode whole : 整图缩放推理，用来校准 —— 应能复现 baseline 附近的值
--mode both  : 同上，但两种都跑，左右对照（推荐首次运行用这个）

用法
----
# 先小样本校准，确认脚本本身没写错（10 张图，2 分钟）
python scripts/slide_eval.py --weights runs/tiles2/weights/best.pt --mode both --limit 10

# 全量
python scripts/slide_eval.py --weights runs/tiles2/weights/best.pt --mode both

# 换窗口大小 / 重叠，比较拼接策略
python scripts/slide_eval.py --weights ... --tile 1024 --overlap 256

设计要点（改代码前请先读这三条）
------------------------------
1. GT 一律用 data/DOTAv1/labels/val 这一份（YOLO-OBB 归一化 8 点）。baseline 的
   0.3907 就是用它算的，换标注等于换尺子，结论立刻失真。
2. AP 计算直接调 ultralytics.utils.metrics.ap_per_class，不自己重写。
   自己写的 AP 和官方差一个插值方式，数字就没法和 baseline 并列。
3. IoU 用 batch_probiou（旋转框概率 IoU），和 ultralytics OBB 验证器同源。
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.metrics import ap_per_class, batch_probiou
from ultralytics.utils.ops import xywhr2xyxyxyxy, xyxyxyxy2xywhr

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IOUV = np.linspace(0.5, 0.95, 10)          # 与 ultralytics val 默认阈值一致


# ----------------------------------------------------------------------------
# 数据读取
# ----------------------------------------------------------------------------
def load_dataset(data_yaml):
    """从 yaml 反推 val 图片目录与 labels 目录，兼容 ultralytics 的 path/val 约定。"""
    d = YAML.load(str(data_yaml))
    root = Path(d.get("path", Path(data_yaml).parent))
    val = d["val"]
    img_dir = (root / val) if isinstance(val, str) else Path(val)
    # 约定：<root>/images/val -> <root>/labels/val
    label_dir = img_dir.parent.parent / "labels" / img_dir.name
    names = {int(k): v for k, v in d["names"].items()} if isinstance(d["names"], dict) \
        else {i: v for i, v in enumerate(d["names"])}
    return img_dir, label_dir, names


def list_images(img_dir):
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def read_gt(label_path, w, h):
    """YOLO-OBB 归一化 8 点 -> xywhr(像素, 弧度) + cls。

    用 xyxyxyxy2xywhr 转换，和 ultralytics 验证器内部完全同源，
    这样 probiou 比较时两边定义一致。
    """
    if not label_path.exists():
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.int64)
    rows = [ln.split() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.int64)
    cls = np.array([int(r[0]) for r in rows], np.int64)
    pts = np.array([[float(v) for v in r[1:9]] for r in rows], np.float32).reshape(-1, 4, 2)
    pts[..., 0] *= w
    pts[..., 1] *= h
    xywhr = xyxyxyxy2xywhr(torch.from_numpy(pts)).numpy().astype(np.float32)
    return xywhr, cls


# ----------------------------------------------------------------------------
# 滑窗与去重
# ----------------------------------------------------------------------------
def make_grid(size, tile, stride):
    """生成一维窗口起点。末位补齐，保证图像右/下边缘不被漏掉。"""
    if size <= tile:
        return [0]
    pos = list(range(0, size - tile + 1, stride))
    if pos[-1] + tile < size:
        pos.append(size - tile)
    return pos


def aabb_nms(xywhr, scores, thr):
    """轴对齐粗筛：旋转框用 cx±w/2 的正框近似。只用于去重，不做最终判定。"""
    x1 = xywhr[:, 0] - xywhr[:, 2] / 2
    y1 = xywhr[:, 1] - xywhr[:, 3] / 2
    x2 = xywhr[:, 0] + xywhr[:, 2] / 2
    y2 = xywhr[:, 1] + xywhr[:, 3] / 2
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[i] + areas[rest] - inter + 1e-9
        order = rest[(inter / union) <= thr]
    return np.array(keep, np.int64)


def prob_nms(xywhr, scores, thr):
    """旋转框精确 NMS。输入应已粗筛过，规模控制在千级以内。"""
    t = torch.from_numpy(xywhr.astype(np.float32)).cpu()
    iou_mat = batch_probiou(t, t).numpy()
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[iou_mat[i, rest] <= thr]
    return np.array(keep, np.int64)


def merge_detections(xywhr, conf, cls, coarse, fine):
    """按类分别去重。跨窗口的重复框位置几乎完全重合，粗筛+精筛两级足够。"""
    if len(xywhr) == 0:
        return xywhr, conf, cls
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        k = aabb_nms(xywhr[idx], conf[idx], coarse)
        idx, k2 = idx[k], prob_nms(xywhr[idx[k]], conf[idx[k]], fine)
        keep.append(idx[k2])
    keep = np.concatenate(keep) if keep else np.zeros((0,), np.int64)
    return xywhr[keep], conf[keep], cls[keep]


# ----------------------------------------------------------------------------
# 单图推理
# ----------------------------------------------------------------------------
def infer_image(model, img, args):
    """返回 (xywhr, conf, cls)，坐标一律在**原图像素**空间。"""
    H, W = img.shape[:2]

    # 图比窗口还小时直接整图推理，避免出现尺寸不一的 crop（predict 要求 batch 内同尺寸）
    if args.mode == "whole" or W < args.tile or H < args.tile:
        windows = [(0, 0, W, H)]
    else:
        xs = make_grid(W, args.tile, args.stride)
        ys = make_grid(H, args.tile, args.stride)
        windows = [(x, y, args.tile, args.tile) for y in ys for x in xs]

    all_box, all_conf, all_cls = [], [], []
    # 累积窗口内的 crop，攒够 args.batch 就前向一次，控制显存
    buf, meta = [], []

    def flush():
        if not buf:
            return
        # predict 把 list 堆成一个 batch，要求尺寸一致。正常都是 tile×tile，
        # 这里只做兜底：尺寸不齐就退化成逐张推理。
        same = len({c.shape for c in buf}) == 1
        groups = [list(buf)] if same else [[c] for c in buf]
        metas = [list(meta)] if same else [[m] for m in meta]
        for g, gmeta in zip(groups, metas):
            preds = model.predict(g, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
                                  max_det=args.max_det, verbose=False, device=args.device)
            for r, (x, y) in zip(preds, gmeta):
                obb = getattr(r, "obb", None)
                if obb is None or len(obb) == 0:
                    continue
                b = obb.xywhr.cpu().numpy().astype(np.float32).copy()
                b[:, 0] += x          # 关键一步：窗口内坐标 -> 原图坐标
                b[:, 1] += y
                all_box.append(b)
                all_conf.append(obb.conf.cpu().numpy().astype(np.float32))
                all_cls.append(obb.cls.cpu().numpy().astype(np.int64))
        buf.clear()
        meta.clear()

    for (x, y, w, h) in windows:
        crop = np.ascontiguousarray(img[y:y + h, x:x + w])
        if crop.size == 0:
            continue
        buf.append(crop)
        meta.append((x, y))
        if len(buf) >= args.batch:
            flush()
    flush()

    if not all_box:
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    xywhr = np.concatenate(all_box)
    conf = np.concatenate(all_conf)
    cls = np.concatenate(all_cls)
    if args.mode == "slide":
        xywhr, conf, cls = merge_detections(
            xywhr, conf, cls, coarse=max(0.6, args.merge_iou + 0.1), fine=args.merge_iou)
    return xywhr, conf, cls


# ----------------------------------------------------------------------------
# 匹配与 AP（复刻 ultralytics OBBValidator.match_predictions 的逻辑）
# ----------------------------------------------------------------------------
def match_predictions(pred_xywhr, pred_cls, gt_xywhr, gt_cls):
    """返回 correct (N_pred, 10) bool：第 j 列表示 IoU 阈值 IOUV[j] 下该预测是否正确。"""
    correct = np.zeros((len(pred_xywhr), len(IOUV)), dtype=bool)
    if len(gt_xywhr) == 0 or len(pred_xywhr) == 0:
        return correct
    iou = batch_probiou(torch.from_numpy(gt_xywhr), torch.from_numpy(pred_xywhr)).numpy()
    # 只有同类才算命中；不同类的 IoU 直接置 0
    iou *= (gt_cls[:, None] == pred_cls[None, :])
    for j, thr in enumerate(IOUV):
        gi, pi = np.nonzero(iou >= thr)
        if len(gi) == 0:
            continue
        order = np.argsort(-iou[gi, pi])          # IoU 高的优先
        gi, pi = gi[order], pi[order]
        _, first_p = np.unique(pi, return_index=True)   # 一个预测只配一个 GT
        gi, pi = gi[first_p], pi[first_p]
        _, first_g = np.unique(gi, return_index=True)   # 一个 GT 只被配一次
        gi, pi = gi[first_g], pi[first_g]
        correct[pi, j] = True
    return correct


def evaluate(model, images, label_dir, args, names):
    confs, cls_list, tps = [], [], []
    n_gt_per_cls = np.zeros(max(names) + 1, np.int64)
    n_pred, n_gt = 0, 0
    t0 = time.time()

    for k, p in enumerate(images, 1):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)   # 强制 3 通道，DOTA 有 4 通道图
        if img is None:
            print(f"  [跳过] 读不出 {p.name}")
            continue
        H, W = img.shape[:2]
        gt_xywhr, gt_cls = read_gt(label_dir / (p.stem + ".txt"), W, H)
        pred_xywhr, pred_conf, pred_cls = infer_image(model, img, args)

        for c in gt_cls:
            n_gt_per_cls[c] += 1
        n_gt += len(gt_cls)
        n_pred += len(pred_xywhr)

        if len(pred_xywhr):
            tp = match_predictions(pred_xywhr, pred_cls, gt_xywhr, gt_cls)
            confs.append(pred_conf)
            cls_list.append(pred_cls)
            tps.append(tp)

        if k % 20 == 0 or k == len(images):
            el = time.time() - t0
            eta = el / k * (len(images) - k)
            print(f"  [{k}/{len(images)}] {p.name} {W}x{H} 检出{len(pred_xywhr):>4} GT{len(gt_cls):>4}"
                  f"  已用{el/60:.1f}min 预计剩余{eta/60:.1f}min")

        if args.save_vis > 0 and k <= args.save_vis:
            save_vis(img, gt_xywhr, gt_cls, pred_xywhr, pred_cls, args.vis_dir / f"{p.stem}_slide.jpg")

    if not confs:
        return None

    tp = np.concatenate(tps)
    conf = np.concatenate(confs)
    pred_cls = np.concatenate(cls_list)
    target_cls = np.repeat(np.arange(len(n_gt_per_cls)), n_gt_per_cls)

    out = ap_per_class(tp, conf, pred_cls, target_cls, plot=False, names=names)
    # 8.4.228 返回 (tp, fp, p, r, f1, ap, ap_class, p_curve, r_curve, f1_curve, x, prec_values)
    # p/r/f1 已是 max-F1 点取值（与 ultralytics 报 box.mp/mr 同口径），不用再取列
    _, _, p, r, f1, ap, ap_class = out[:7]

    map50 = float(np.nanmean(ap[:, 0]))
    map95 = float(np.nanmean(ap))
    ap50 = {names[int(c)]: round(float(ap[i2, 0]), 4) for i2, c in enumerate(ap_class)}
    return {
        "mode": args.mode,
        "mAP50": round(map50, 4),
        "mAP50_95": round(map95, 4),
        "P": round(float(p.mean()), 4),
        "R": round(float(r.mean()), 4),
        "ap50": ap50,
        "n_images": len(images),
        "n_gt": int(n_gt),
        "n_pred": int(n_pred),
        "seconds": round(time.time() - t0, 1),
    }


# ----------------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------------
def save_vis(img, gt, gt_cls, pred, pred_cls, path):
    """GT 画绿色，预测画红色。长边压到 1600 便于肉眼看。"""
    H, W = img.shape[:2]
    scale = min(1.0, 1600.0 / max(W, H))
    canvas = cv2.resize(img, (int(W * scale), int(H * scale))) if scale < 1 else img.copy()
    thick = max(1, int(round(scale * 3)))

    def draw(boxes, classes, color):
        if len(boxes) == 0:
            return
        polys = xywhr2xyxyxyxy(torch.from_numpy(boxes)).numpy().reshape(-1, 4, 2)
        polys = (polys * scale).astype(np.int32)
        for poly, c in zip(polys, classes):
            cv2.polylines(canvas, [poly], True, color, thick)

    draw(gt, gt_cls, (0, 200, 0))
    draw(pred, pred_cls, (0, 0, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="滑窗推理 + 拼接去重 + 原图口径 mAP")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/dota_all.yaml", help="必须指向**原图**数据集")
    ap.add_argument("--mode", default="both", choices=["slide", "whole", "both"])
    ap.add_argument("--tile", type=int, default=640, help="滑窗边长（像素）")
    ap.add_argument("--overlap", type=int, default=160, help="相邻窗口重叠（像素）")
    ap.add_argument("--stride", type=int, default=None, help="默认 tile-overlap")
    ap.add_argument("--imgsz", type=int, default=640, help="送进网络的尺寸")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.7, help="窗口内 NMS")
    ap.add_argument("--merge-iou", type=float, default=0.5, help="跨窗口拼接去重阈值")
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8, help="每次前向的窗口数，显存小就调低")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张，0=全部")
    ap.add_argument("--save-vis", type=int, default=0, help="保存前 N 张可视化")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    args.stride = args.stride or (args.tile - args.overlap)
    if args.stride <= 0:
        raise SystemExit("stride 必须 > 0")

    wpath = Path(args.weights)
    wpath = wpath if wpath.is_absolute() else ROOT / wpath
    if not wpath.exists():
        raise SystemExit(f"权重不存在: {wpath}")

    img_dir, label_dir, names = load_dataset(str(ROOT / args.data))
    images = list_images(img_dir)
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise SystemExit(f"没找到图片: {img_dir}")

    print(f"[weights] {wpath}")
    print(f"[data]    原图 {img_dir}")
    print(f"[labels]  {label_dir}")
    print(f"[images]  {len(images)} 张")
    args.vis_dir = ROOT / "runs" / "slide_eval" / "vis"

    model = YOLO(str(wpath))
    modes = ["slide", "whole"] if args.mode == "both" else [args.mode]
    results = []
    for m in modes:
        args.mode = m
        extra = f"tile={args.tile} stride={args.stride}" if m == "slide" else "整图缩放"
        print(f"\n=== {m} ({extra}) ===")
        r = evaluate(model, images, label_dir, args, names)
        if r is None:
            print("  没有任何预测，跳过")
            continue
        print(f"  P {r['P']}  R {r['R']}  mAP50 {r['mAP50']}  mAP50-95 {r['mAP50_95']}"
              f"  预测{r['n_pred']} GT{r['n_gt']}  {r['seconds']/60:.1f}min")
        results.append(r)

    if not results:
        raise SystemExit("两种模式都没出结果")

    out = Path(args.out) if args.out else (ROOT / "runs" / "slide_eval" / "metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out}")

    # per-class 对照表
    all_cls = sorted({c for r in results for c in r["ap50"]})
    print("\n" + "=" * 78)
    print(f"{'class':<18}" + "".join(f"{r['mode']:>12}" for r in results))
    for c in all_cls:
        print(f"{c:<18}" + "".join(f"{r['ap50'].get(c, float('nan')):>12.4f}" for r in results))
    print("-" * 78)
    print(f"{'mAP50':<18}" + "".join(f"{r['mAP50']:>12.4f}" for r in results))
    print(f"{'mAP50-95':<18}" + "".join(f"{r['mAP50_95']:>12.4f}" for r in results))
    print(f"{'P':<18}" + "".join(f"{r['P']:>12.4f}" for r in results))
    print(f"{'R':<18}" + "".join(f"{r['R']:>12.4f}" for r in results))
    print("=" * 78)
    print("注意：whole 用来校准脚本正确性（应接近 baseline），slide 才是要报的数。")


if __name__ == "__main__":
    main()
