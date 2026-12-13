#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计 val 集每类目标的真实像素尺寸，用来预测"切片该救哪几类"。

为什么需要它
------------
"小目标"这个词很容易凭印象说，但拍脑袋举例会被数字打脸。
比如我原先以为 bridge 是"贯穿全图的长条、640 装不下"——实测 bridge 长边中位数
只有 41px，97% 的桥在 640 窗口里装得下，它其实是和小车同量级的小目标。

这个脚本只读标注文件 + 图片头（不解码图像），几十秒跑完，用来：
  1. 量化"缩放把目标压到多少像素"——这是分辨率假设的直接证据；
  2. 产出 per-class 的预判（该涨 / 该持平），训练完拿来对照，避免事后编故事。

用法：python scripts/gt_size_stats.py --data data/dota_all.yaml --split val
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics.utils import YAML

Image.MAX_IMAGE_PIXELS = None      # DOTA 有 13000px 的图，关掉解压炸弹保护
ROOT = Path(__file__).resolve().parent.parent


def rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(a, b):
    """秩相关。环境里没有 scipy，手算：对秩做 Pearson 即可。"""
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dota_all.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640, help="缩放后的目标尺寸按这个算")
    ap.add_argument("--ap-json", default="runs/val_probe.json",
                    help="已有 per-class AP 的结果文件，用来算相关性（可省略）")
    ap.add_argument("--out", default="runs/gt_size_stats.json")
    args = ap.parse_args()

    d = YAML.load(str(ROOT / args.data))
    root = Path(d.get("path", ROOT))
    img_dir = root / d[args.split]
    lab_dir = img_dir.parent.parent / "labels" / img_dir.name
    names = {int(k): v for k, v in d["names"].items()}

    long_side = {c: [] for c in names}      # 原图像素长边
    eff_side = {c: [] for c in names}       # 压缩到 imgsz 后的长边
    scales = []

    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif"}:
            continue
        W, H = Image.open(p).size            # 只读头，不解码
        s = args.imgsz / max(W, H)
        scales.append(s)
        t = lab_dir / (p.stem + ".txt")
        if not t.exists():
            continue
        for ln in t.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) < 9:
                continue
            pts = np.array([float(x) for x in v[1:9]]).reshape(4, 2) * np.array([W, H])
            e = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
            ls = max(e[0] + e[2], e[1] + e[3]) / 2   # 对边长之和的一半
            c = int(v[0])
            long_side[c].append(ls)
            eff_side[c].append(ls * s)

    print(f"[原图] {len(scales)} 张，缩到 {args.imgsz} 的系数中位 {np.median(scales):.3f}"
          f"（即缩小 {1/np.median(scales):.1f} 倍）\n")

    rows = []
    for c, v in long_side.items():
        if not v:
            continue
        a, b = np.array(v), np.array(eff_side[c])
        rows.append({
            "class": names[c], "n": len(a),
            "long_p50": round(float(np.median(a)), 1),
            "long_p90": round(float(np.percentile(a, 90)), 1),
            "long_p99": round(float(np.percentile(a, 99)), 1),
            "gt640_ratio": round(float((a > args.imgsz).mean()), 3),
            "eff_p50": round(float(np.median(b)), 2),
        })
    rows.sort(key=lambda r: -r["long_p50"])

    hdr = f"{'类别':<19}{'数量':>7}{'长边p50':>9}{'p90':>7}{'p99':>7}{'>640px':>8}{'压到640后':>10}  预判"
    print(hdr)
    print("-" * len(hdr) * 1)
    for r in rows:
        e = r["eff_p50"]
        tag = "必救↑↑" if e < 8 else ("该涨↑" if e < 15 else ("难涨→" if e > 25 else "小幅↑"))
        r["pred"] = tag
        print(f"{r['class']:<19}{r['n']:>7}{r['long_p50']:>9.0f}{r['long_p90']:>7.0f}"
              f"{r['long_p99']:>7.0f}{r['gt640_ratio']*100:>7.1f}%{e:>10.1f}  {tag}")

    # 分组均值：单调性比单点相关更能说明问题（把样本量差异摊平了）
    print()
    for lo, hi, label in [(0, 8, "必救组 <8px"), (8, 15, "该涨组 8-15px"), (25, 9999, "难涨组 >25px")]:
        g = [r["eff_p50"] for r in rows if lo <= r["eff_p50"] < hi]
        print(f"  {label:<16} {len(g)} 类，压到640后长边均值 {np.mean(g):.1f}px")

    # 与已有 AP 做相关（可选）
    apj = ROOT / args.ap_json
    if apj.exists():
        recs = json.loads(apj.read_text(encoding="utf-8"))
        best = min(recs, key=lambda r: abs(r["mAP50"] - 0.39))   # 取最接近主实验的那组
        ap50 = best["ap50"]
        pairs = [(r["eff_p50"], ap50[r["class"]], r["n"]) for r in rows if r["class"] in ap50]
        if len(pairs) > 3:
            eff, a, nn = zip(*pairs)
            print(f"\n  与 baseline AP50（{best['tag']}）的秩相关：")
            print(f"    压到640后长边 ↔ AP50 : {spearman(eff, a):+.3f}")
            print(f"    实例数      ↔ AP50 : {spearman(nn, a):+.3f}")
            print("    → 尺寸只解释了一部分，样本量也在里面。别把相关性说成因果。")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
