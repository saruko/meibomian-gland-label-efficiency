"""
5.1：画像ごとの指標（元の解像度 1280×640）。
- Dice、IoU：両方空なら 1、片方だけ空なら 0
- Precision、Recall：分母が 0 なら欠測
- clDice：jocpae/clDice の cldice.py と同じ式（skimage の細線化）。片方が空なら 0
- HD95（画素）：monai。予測か正解が空なら 1,431（件数は pred_empty、gt_empty で数える）
出力：results/per_image_metrics.csv（val は per_image_metrics_val.csv）

使い方：python p2_metrics.py --split {val,test}
"""
import argparse
import json
import re
import numpy as np
import pandas as pd

import p2_config as C

DIR_RE = re.compile(rf"^n({C.FULL}|\d+)_s(\d)(_e1000)?(_autolid)?$")


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2 * (p & g).sum() / s


def iou(p, g):
    u = (p | g).sum()
    return 1.0 if u == 0 else (p & g).sum() / u


def precision(p, g):
    return np.nan if p.sum() == 0 else (p & g).sum() / p.sum()


def recall(p, g):
    return np.nan if g.sum() == 0 else (p & g).sum() / g.sum()


def cldice(p, g):
    """clDice（jocpae/clDice の cldice.py：cl_score(v, s) = Σ(v·s)/Σs）。両方空は 1（計画に記載なし。Dice に合わせた）"""
    if p.sum() == 0 and g.sum() == 0:
        return 1.0
    if p.sum() == 0 or g.sum() == 0:
        return 0.0
    from skimage.morphology import skeletonize
    sp, sg = skeletonize(p), skeletonize(g)
    tprec = (p * sg).sum() / sg.sum()
    tsens = (g * sp).sum() / sp.sum()
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def hd95(p, g):
    """片方だけ空なら対角線 1,431。両方空は 0（計画に記載なし）"""
    if p.sum() == 0 and g.sum() == 0:
        return 0.0
    if p.sum() == 0 or g.sum() == 0:
        return float(C.DIAG)
    import torch
    from monai.metrics import compute_hausdorff_distance
    t = lambda m: torch.from_numpy(m)[None, None].float()
    return float(compute_hausdorff_distance(t(p), t(g), percentile=95)[0, 0])


def all_metrics(p, g):
    return dict(dice=dice(p, g), iou=iou(p, g), precision=precision(p, g), recall=recall(p, g),
                cldice=cldice(p, g), hd95=hd95(p, g), pred_empty=bool(p.sum() == 0), gt_empty=bool(g.sum() == 0))


def pred_dirs(split):
    """予測フォルダの下の (model, n, seed, フォルダ)。条件の印（_e1000、_autolid）は model 名に付ける"""
    root = C.preds_root(split)
    out = []
    for md in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "eyelid"):
        if md.name in ("z1", "z2", "z3"):
            out.append((md.name, "", "", md))
            continue
        for cd in sorted(p for p in md.iterdir() if p.is_dir()):
            m = DIR_RE.match(cd.name)
            if not m:
                raise ValueError(f"想定外のフォルダ: {cd}")
            out.append((md.name + (m.group(3) or "") + (m.group(4) or ""), m.group(1), int(m.group(2)), cd))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    a = ap.parse_args()
    splits = json.load(open(C.processed() / "splits.json"))
    stems = sorted(k for k, v in splits.items() if v["split"] == a.split)
    gl = C.find_files(C.raw_dir() / "Meibomian Gland Labels")
    gt = {st: C.load_mask(gl[st]) for st in stems}
    rows = []
    for model, n, s, d in pred_dirs(a.split):
        have = {p.stem for p in d.glob("*.png")}
        if not have:
            continue
        if have != set(stems):
            raise ValueError(f"{d}: 予測が {a.split} の画像と一致しない（{len(have)} 枚 / {len(stems)} 枚）")
        print(d)
        for st in stems:
            info = splits[st]
            rows.append(dict(image=st, group_id=info["group_id"], lid=info["lid"], eye=info["eye"], split=a.split,
                             model=model, n=n, seed=s, **all_metrics(C.load_mask(d / f"{st}.png"), gt[st])))
    if not rows:
        raise SystemExit("予測がない")
    C.RESULTS.mkdir(exist_ok=True)
    f = C.RESULTS / ("per_image_metrics.csv" if a.split == "test" else "per_image_metrics_val.csv")
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"{len(rows)} 行 → {f}")


if __name__ == "__main__":
    main()
