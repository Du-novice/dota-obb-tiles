"""把 DOTA 大图切成带重叠的瓦片（tiling），标注同步裁剪。

为什么需要这一步：
    原始图片中位数 2700x2200，最大 13383x4287。baseline 训练用 imgsz=640，
    等于把整张图压了 4~21 倍 —— 一个 40 像素的船压完只剩 2 像素，模型根本看不见。
    切片不缩放，直接把大图切成 tile x tile 的小块，目标保持原生分辨率。

标注处理策略（三种，用 --mode 选）：
    trunc（默认）  把多边形真正裁剪到瓦片内。若裁剪后顶点超过 4 个，
                   用 cv2.minAreaRect 拟合最小外接旋转矩形（mmrotate 'trunc' 的做法）。
                   好处：坐标永远在瓦片内，标签一定合法。
    keep          只保留"大部分在瓦片内"的目标，坐标原样平移到瓦片坐标系
                   （mmrotate 'iof' 的做法）。几何完全不变形，但坐标可能略微越界。

过滤规则（与模式无关）：
    ratio = 裁剪后面积 / 原始面积
    ratio < --min-keep-ratio 的目标直接丢弃。
    原因：只剩一角的框形状已经完全错了，喂给模型是负样本噪声。
    默认 0.3；想更严格可以给 0.5~0.7。

用法：
    # 先小样本验证流程（10 张图）
    python scripts/make_tiles.py --limit 10

    # 全量生成（train + val）
    python scripts/make_tiles.py

    # 自定义瓦片大小
    python scripts/make_tiles.py --tile 1024 --overlap 200 --dst data/dota_tiles1024
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import ultralytics

ROOT = Path(__file__).resolve().parent.parent
REF = Path(ultralytics.__file__).resolve().parent / "cfg" / "datasets" / "DOTAv1.yaml"


# ---------------------------------------------------------------- 几何工具

def poly_area(pts):
    """鞋带公式算多边形面积（像素²）。"""
    if len(pts) < 3:
        return 0.0
    x = np.array([p[0] for p in pts], dtype=np.float64)
    y = np.array([p[1] for p in pts], dtype=np.float64)
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _intersect(a, b, axis, bound):
    """线段 a->b 与 axis=bound 这条边界线的交点。"""
    da = b[axis] - a[axis]
    t = 0.0 if da == 0 else (bound - a[axis]) / da
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _clip_edge(pts, axis, bound, keep_greater):
    """Sutherland-Hodgman 单边裁剪。keep_greater=True 表示保留 axis>=bound 的部分。"""
    if not pts:
        return []
    out = []
    prev = pts[-1]
    prev_in = (prev[axis] >= bound) if keep_greater else (prev[axis] <= bound)
    for cur in pts:
        cur_in = (cur[axis] >= bound) if keep_greater else (cur[axis] <= bound)
        if cur_in:
            if not prev_in:
                out.append(_intersect(prev, cur, axis, bound))
            out.append(cur)
        elif prev_in:
            out.append(_intersect(prev, cur, axis, bound))
        prev, prev_in = cur, cur_in
    return out


def clip_to_rect(pts, w, h):
    """把多边形裁剪到 [0,w] x [0,h] 矩形内（瓦片坐标）。"""
    pts = _clip_edge(pts, 0, 0.0, True)      # x >= 0
    pts = _clip_edge(pts, 1, 0.0, True)      # y >= 0
    pts = _clip_edge(pts, 0, float(w), False)  # x <= w
    pts = _clip_edge(pts, 1, float(h), False)  # y <= h
    return pts


def to_quad(pts):
    """把任意凸多边形转成 4 个角点。正好 4 个就原样返回，否则用最小外接旋转矩形拟合。"""
    if len(pts) == 4:
        return pts
    if len(pts) < 3:
        return None
    rect = cv2.minAreaRect(np.array(pts, dtype=np.float32))
    box = cv2.boxPoints(rect)          # 4x2
    return [(float(x), float(y)) for x, y in box]


# ---------------------------------------------------------------- 标注读写

def read_labels(path, w, h):
    """读 YOLO OBB 标注（归一化 8 点），转成绝对像素坐标的多边形列表。"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 9:
            continue
        cls = int(float(p[0]))
        v = [float(x) for x in p[1:9]]
        pts = [(v[i] * w, v[i + 1] * h) for i in range(0, 8, 2)]
        out.append((cls, pts))
    return out


def fmt_poly(cls, pts, tw, th):
    """把瓦片坐标系下的 4 点转成归一化 YOLO OBB 一行（class + 8 个 0~1 数值）。"""
    vals = []
    for x, y in pts:
        # 数值裁剪到 [0,1]，避免浮点误差导致的 1.0000001 被判为非法标签
        vals.append(min(max(x / tw, 0.0), 1.0))
        vals.append(min(max(y / th, 0.0), 1.0))
    return f"{cls} " + " ".join(f"{v:.6f}" for v in vals)


# ---------------------------------------------------------------- 主流程

def tile_positions(total, tile, stride):
    """算出该方向所有瓦片起点，最后一个贴边对齐（避免右侧/下侧留白被丢掉）。"""
    if total <= tile:
        return [0]
    pos = list(range(0, total - tile + 1, stride))
    if pos[-1] != total - tile:
        pos.append(total - tile)
    return pos


def read_names():
    names = {}
    for ln in REF.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and s[0].isdigit() and ":" in s:
            k, v = s.split(":", 1)
            names[k.strip()] = v.strip()
    return names


def write_yaml(dst, out_path):
    lines = []
    for ln in REF.read_text(encoding="utf-8").splitlines():
        s = ln.rstrip()
        if s.startswith("path:"):
            lines.append(f"path: {dst.as_posix()}")
        elif s.startswith("download:") or s.startswith("test:"):
            continue
        else:
            lines.append(s)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/DOTAv1")
    ap.add_argument("--dst", default="data/dota_tiles")
    ap.add_argument("--tile", type=int, default=640, help="瓦片边长（训练 imgsz 与它保持一致）")
    ap.add_argument("--overlap", type=int, default=160, help="相邻瓦片重叠像素，防止目标被切断")
    ap.add_argument("--mode", choices=["trunc", "keep"], default="trunc")
    ap.add_argument("--min-keep-ratio", type=float, default=0.3,
                    help="目标落在瓦片内的面积占比低于此值则丢弃")
    ap.add_argument("--min-area", type=float, default=16.0, help="裁剪后面积小于此值(px²)则丢弃")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张图（调试用）")
    ap.add_argument("--keep-empty", action="store_true", help="保留没有任何目标的瓦片（默认丢弃）")
    ap.add_argument("--quality", type=int, default=95, help="JPEG 质量")
    args = ap.parse_args()

    if args.overlap >= args.tile:
        raise SystemExit("[x] --overlap 必须小于 --tile")
    stride = args.tile - args.overlap

    src = ROOT / args.src if not Path(args.src).is_absolute() else Path(args.src)
    dst = ROOT / args.dst if not Path(args.dst).is_absolute() else Path(args.dst)
    if not (src / "images").exists():
        raise SystemExit(f"[x] 找不到 {src / 'images'}")

    print(f"[设置] tile={args.tile} overlap={args.overlap} stride={stride} mode={args.mode} "
          f"min_keep_ratio={args.min_keep_ratio}")
    print(f"[输出] {dst}")

    grand = Counter()
    for split in args.splits:
        img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            print(f"[跳过] {split} 不存在")
            continue

        out_img = dst / "images" / split
        out_lbl = dst / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if args.limit:
            imgs = imgs[: args.limit]

        st = Counter()
        for i, p in enumerate(imgs, 1):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                st["读图失败"] += 1
                continue
            h, w = im.shape[:2]
            polys = read_labels(lbl_dir / (p.stem + ".txt"), w, h)

            xs = tile_positions(w, args.tile, stride)
            ys = tile_positions(h, args.tile, stride)

            for y0 in ys:
                for x0 in xs:
                    tw = min(args.tile, w - x0)
                    th = min(args.tile, h - y0)
                    lines = []

                    for cls, poly in polys:
                        # 平移到瓦片坐标系
                        local = [(x - x0, y - y0) for x, y in poly]
                        orig_area = poly_area(local)
                        if orig_area <= 0:
                            continue
                        inside = clip_to_rect(local, tw, th)
                        inter_area = poly_area(inside)
                        ratio = inter_area / orig_area
                        if ratio < args.min_keep_ratio:
                            st["丢弃:出界过多"] += 1
                            continue
                        if args.mode == "trunc":
                            if inter_area < args.min_area:
                                st["丢弃:面积过小"] += 1
                                continue
                            quad = to_quad(inside)
                            if quad is None:
                                st["丢弃:无法拟合"] += 1
                                continue
                            lines.append(fmt_poly(cls, quad, tw, th))
                            st["保留:trunc"] += 1
                        else:  # keep：几何原样，只是平移
                            lines.append(fmt_poly(cls, local, tw, th))
                            st["保留:keep"] += 1

                    if not lines and not args.keep_empty:
                        st["丢弃:空瓦片"] += 1
                        continue

                    name = f"{p.stem}__{x0}_{y0}"
                    cv2.imwrite(str(out_img / f"{name}.jpg"), im[y0:y0 + th, x0:x0 + tw],
                                [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                    (out_lbl / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                         encoding="utf-8")
                    st["瓦片"] += 1

            if i % 100 == 0 or i == len(imgs):
                print(f"  [{split}] {i}/{len(imgs)} 张图 -> 累计瓦片 {st['瓦片']}")

        print(f"[{split}] 完成：{len(imgs)} 张原图 -> {st['瓦片']} 张瓦片")
        for k in ("保留:trunc", "保留:keep", "丢弃:出界过多", "丢弃:面积过小", "丢弃:空瓦片", "丢弃:无法拟合", "读图失败"):
            if st[k]:
                print(f"    {k:<12} {st[k]}")
        grand.update(st)

    yaml_path = dst.parent / f"{dst.name}.yaml"
    write_yaml(dst, yaml_path)
    print(f"\n[yaml] {yaml_path}")

    total_tiles = grand["瓦片"]
    if total_tiles:
        kept = grand["保留:trunc"] + grand["保留:keep"]
        print(f"\n总瓦片 {total_tiles}，保留标注 {kept} 个，"
              f"平均每瓦片 {kept / total_tiles:.1f} 个目标")

    # 估算训练量：切片后"一个 epoch 的迭代数"约为 baseline 的多少倍
    print("\n提示：切片把图片数放大了很多倍，比较实验时要按『迭代数』对齐，")
    print("      而不是按『epoch 数』对齐 —— 否则两次训练看到的像素量差一个数量级。")


if __name__ == "__main__":
    main()
