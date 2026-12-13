"""为 DOTA 数据集生成 yaml；可选抽样出子集。

两种用法：
  1) 直接用全量（推荐，本数据集只有 1411 train / 458 val，已经很小了）
     python scripts/make_subset.py --all
     -> 生成 data/dota_all.yaml，不复制文件

  2) 抽更小的子集（想更快迭代时用）
     python scripts/make_subset.py --n-train 800 --n-val 200
     -> 复制到 data/dota_subset，生成 data/dota_subset.yaml
"""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import ultralytics

ROOT = Path(__file__).resolve().parent.parent
REF = Path(ultralytics.__file__).resolve().parent / "cfg" / "datasets" / "DOTAv1.yaml"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/DOTAv1")
    p.add_argument("--dst", default="data/dota_subset")
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--n-val", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--all", action="store_true", help="不抽样不复制，直接用源目录生成 yaml")
    return p.parse_args()


def read_names():
    names = {}
    for ln in REF.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and s[0].isdigit() and ":" in s:
            k, v = s.split(":", 1)
            names[k.strip()] = v.strip()
    return names


def write_yaml(target_dir, out_path):
    lines = []
    for ln in REF.read_text(encoding="utf-8").splitlines():
        s = ln.rstrip()
        if s.startswith("path:"):
            lines.append(f"path: {target_dir.as_posix()}")
        elif s.startswith("download:") or s.startswith("test:"):
            continue
        else:
            lines.append(s)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[yaml] {out_path}")


def stat_labels(label_dir):
    c = Counter()
    for f in Path(label_dir).glob("*.txt"):
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if parts:
                c[parts[0]] += 1
    return c


def main():
    args = parse_args()
    src = ROOT / args.src if not Path(args.src).is_absolute() else Path(args.src)
    if not (src / "images").exists():
        raise SystemExit(f"[x] 找不到 {src / 'images'}，先把 DOTAv1.zip 解压到 data/")

    if args.all:
        print("[mode] 全量模式：不复制文件，只生成 yaml")
        write_yaml(src, src.parent / "dota_all.yaml")
        report(src / "labels" / "train")
        return

    random.seed(args.seed)
    dst = ROOT / args.dst if not Path(args.dst).is_absolute() else Path(args.dst)
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        imgs = sorted([p for p in (src / "images" / split).glob("*")
                       if p.suffix.lower() in {".jpg", ".png"}])
        picked = random.sample(imgs, min(n, len(imgs)))
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        missing = 0
        for p in picked:
            shutil.copy2(p, dst / "images" / split / p.name)
            lb = src / "labels" / split / (p.stem + ".txt")
            if lb.exists():
                shutil.copy2(lb, dst / "labels" / split / lb.name)
            else:
                missing += 1
        print(f"[{split}] 源 {len(imgs)} 张 -> 抽 {len(picked)} 张，缺标注 {missing} 个")

    write_yaml(dst, dst.parent / "dota_subset.yaml")
    report(dst / "labels" / "train")


def report(label_dir):
    names = read_names()
    c = stat_labels(label_dir)
    print("\n各类实例数：")
    for k in sorted(c, key=lambda x: int(x)):
        print(f"  {k:>2} {names.get(k, '?'):<20} {c[k]}")
    if c:
        miss = [names.get(k, k) for k in names if k not in c]
        print(f"\n最少的一类有 {min(c.values())} 个实例。")
        if miss:
            print("没有抽到任何实例的类：", ", ".join(miss))


if __name__ == "__main__":
    main()
