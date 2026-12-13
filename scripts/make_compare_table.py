# -*- coding: utf-8 -*-
"""把多次 slide_eval 的结果并成一张「可直接并排」的 markdown 表。

只做一件事：把 JSON 里的数字摆成正表，并且**检查它们是不是同一口径**。
图数不一致的直接报警——那是最常见的"看起来能比、其实不能比"。

用法：
    python scripts/make_compare_table.py
        # 自动收集 runs/slide_eval/*_slide.json

    python scripts/make_compare_table.py --add 本地参考=tiles20_merge30.json
        # 额外并入历史结果做参照（标签=路径，相对 rsdet/ 或绝对路径）
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "runs" / "slide_eval"


def pick_slide(path):
    """slide_eval 的 json 是 list（whole/slide 各一条），取出 mode=slide 那条。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    items = [i for i in items if isinstance(i, dict)]
    for it in items:
        if it.get("mode") == "slide":
            return it
    return items[0] if items else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="*", default=[], help="额外行，格式 标签=json路径")
    ap.add_argument("--glob", default="*_slide.json", help="runs/slide_eval 下的匹配模式")
    args = ap.parse_args()

    rows = []
    for f in sorted(EVAL_DIR.glob(args.glob)):
        label = f.stem[:-len("_slide")] if f.stem.endswith("_slide") else f.stem
        rows.append((label, f))
    for spec in args.add:
        label, sep, p = spec.partition("=")
        if not sep:
            print(f"跳过无法解析的 --add 项：{spec}（应写成 标签=路径）")
            continue
        pp = Path(p)
        rows.append((label, pp if pp.is_absolute() else ROOT / pp))

    if not rows:
        print(f"没有找到任何结果：{EVAL_DIR}/{args.glob}")
        sys.exit(1)

    print("| 实验 | 口径 | mAP50 | mAP50-95 | P | R | 检出框 | 图数 |")
    print("|---|---|---|---|---|---|---|---|")

    n_images = set()
    for label, p in rows:
        try:
            d = pick_slide(p)
        except Exception as e:
            print(f"| {label} | ❌ {type(e).__name__}: {e} | | | | | | |")
            continue
        if not d:
            print(f"| {label} | ❌ 空文件 | | | | | | |")
            continue
        n_images.add(d.get("n_images"))
        print("| {l} | {m} | **{a}** | {b} | {c} | {r} | {np} | {ni} |".format(
            l=label,
            m=d.get("mode"),
            a=d.get("mAP50"),
            b=d.get("mAP50_95"),
            c=d.get("P"),
            r=d.get("R"),
            np=d.get("n_pred"),
            ni=d.get("n_images"),
        ))

    print()
    if len(n_images) > 1:
        print(f"⚠️ 参与比较的图数不一致 {sorted(n_images)} —— 这些数不能并排放")
        sys.exit(2)
    print(f"✅ 全部基于 {n_images.pop()} 张原图，同一口径，可直接横向比较")


if __name__ == "__main__":
    main()
