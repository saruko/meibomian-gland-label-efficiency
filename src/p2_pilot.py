"""
4 章のパイロット（val だけ。test は使わない）。
- M2〜M4：N = 25（s = 0）と全数で、反復数 1,000、3,000、6,000 を学習し、val の Dice を出す。
  p2_train.py／p2_predict.py は保存先に反復数を含まないので、1 回ごとに重みと予測を *_pilot/ に移す。
  train_log.csv と infer_time.csv の該当行は pilot_train_log.csv、pilot_infer_time.csv に移す（本番の記録と混ぜない）。
- M1：全数の nnU-Net（250 エポック）を学習し、val を予測する。重みは本番の全数の条件でそのまま使う（同じ設定のため）。
- 反復数の選択：モデルごとに、2 条件の val の Dice（画像ごとの平均）の平均が最大の反復数。
出力：results/pilot_val.csv（画像ごと）、results/pilot_summary.csv、results/pilot_choice.csv

使い方：python p2_pilot.py --models unet sam2 [dino] [--nnunet]
途中で止めても、済んだ組（*_pilot/ に予測があるもの）は飛ばして再開できる。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import pandas as pd

import p2_config as C
import p2_metrics as MT

ITERS = [1000, 3000, 6000]
PILOT_NS = [25, C.FULL]


def sh(args):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=C.PLAN2 / "src")


def move_rows(src, dst, keep_models=()):
    """src の CSV の行を dst に追記して src から消す。model が keep_models の行は src に残す"""
    f, g = C.RESULTS / src, C.RESULTS / dst
    if not f.exists():
        return
    d = pd.read_csv(f)
    mv = ~d["model"].isin(keep_models)
    if mv.any():
        d[mv].to_csv(g, mode="a", header=not g.exists(), index=False)
    if (~mv).any():
        d[~mv].to_csv(f, index=False)
    else:
        f.unlink()


def score(pred_dir, model, n, iters):
    """val の画像ごとの指標（5.1）"""
    splits = json.load(open(C.processed() / "splits.json"))
    stems = sorted(k for k, v in splits.items() if v["split"] == "val")
    gl = C.find_files(C.raw_dir() / "Meibomian Gland Labels")
    rows = []
    for st in stems:
        rows.append(dict(image=st, group_id=splits[st]["group_id"], lid=splits[st]["lid"], model=model, n=n, iters=iters,
                         **MT.all_metrics(C.load_mask(pred_dir / f"{st}.png"), C.load_mask(gl[st]))))
    return rows


def append(rows):
    f = C.RESULTS / "pilot_val.csv"
    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)


def done(model, n, iters):
    f = C.RESULTS / "pilot_val.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f, dtype={"n": str})
    return bool(((d["model"] == model) & (d["n"] == str(n)) & (d["iters"] == iters)).any())


def run_model(model):
    D = C.data_root()
    for n in PILOT_NS:
        for it in ITERS:
            if done(model, n, it):
                print(f"済み: {model} n={n} iters={it}")
                continue
            sh(["p2_train.py", "--model", model, "--n", n, "--seed", 0, "--iters", it])
            sh(["p2_predict.py", "--split", "val", "--model", model, "--n", n, "--seed", 0])
            move_rows("train_log.csv", "pilot_train_log.csv", keep_models=("nnunet", "nnunet_e1000"))
            move_rows("infer_time.csv", "pilot_infer_time.csv")
            tag = C.cond_name(n, 0)
            ck = D / "checkpoints_pilot" / model / f"{tag}_it{it}"
            pr = D / "preds_val_pilot" / model / f"{tag}_it{it}"
            for src, dst in ((D / "checkpoints" / model / tag, ck), (C.preds_root("val") / model / tag, pr)):
                if dst.exists():
                    shutil.rmtree(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            append(score(pr, model, n, it))


def run_nnunet():
    if done("nnunet", C.FULL, 250 * 250):
        print("済み: nnunet full")
        return
    sh(["p2_nnunet.py", "--n", C.FULL, "--seed", 0, "--split", "val"])
    append(score(C.preds_root("val") / "nnunet" / C.cond_name(C.FULL, 0), "nnunet", C.FULL, 250 * 250))


def summarize():
    d = pd.read_csv(C.RESULTS / "pilot_val.csv", dtype={"n": str})
    s = d.groupby(["model", "n", "iters"])[["dice", "iou", "precision", "recall", "cldice", "hd95"]].mean().reset_index()
    s.to_csv(C.RESULTS / "pilot_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    ch = []
    for model, g in s[s["model"].isin(["unet", "sam2", "dino"])].groupby("model"):
        m = g.groupby("iters")["dice"].agg(["mean", "count"])
        m = m[m["count"] == len(PILOT_NS)]
        if len(m) == len(ITERS):
            ch.append(dict(model=model, iters=int(m["mean"].idxmax()), mean_val_dice=round(float(m["mean"].max()), 4)))
    if ch:
        pd.DataFrame(ch).to_csv(C.RESULTS / "pilot_choice.csv", index=False)
        print(pd.DataFrame(ch).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], choices=["unet", "sam2", "dino"])
    ap.add_argument("--nnunet", action="store_true")
    a = ap.parse_args()
    C.git_commit()
    for m in a.models:
        run_model(m)
    if a.nnunet:
        run_nnunet()
    summarize()


if __name__ == "__main__":
    main()
