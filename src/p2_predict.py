"""
M2〜M4 の推論と全画像への貼り戻し（3.1 の評価）：確率を切り出しの大きさに双線形で戻し、0.5 で二値化し、1280×640 に貼る。
1 枚あたりの推論時間（バッチ 1、準備運転 20 枚の後の 200 枚の平均、5.3）も記録する。
出力：preds/（val は preds_val/）{model}/n{N}_s{s}[_autolid]/{画像名}.png、results/infer_time.csv

使い方：python p2_predict.py --split {val,test} --model {unet,sam2,dino} --n N --seed s [--autolid]
（CAMG（6.3）は p2_camg.py）
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch

import p2_config as C
import p2_prepare as P
import p2_train as T


def predict_one(net, img, box, dev, shape=(C.IMG_H, C.IMG_W)):
    """切り出し画像 → 全画像（大きさ shape）の二値マスク"""
    x, _, _, hw = T.canvas(img, None, net)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logit = T.run(net, T.normalize(x, net)[None].to(dev), torch.tensor([hw]))
    prob = torch.sigmoid(logit.float())[0, 0].cpu().numpy()
    return P.binarize(P.paste(P.unletterbox(prob, hw, img.shape), box, shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--model", required=True, choices=["unet", "sam2", "dino"])
    ap.add_argument("--n", required=True, type=C.parse_n)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--autolid", action="store_true", help="6.4：自動の眼瞼マスクで切り出した test")
    a = ap.parse_args()
    if a.autolid and a.split != "test":
        raise SystemExit("--autolid は test だけ")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が使えない")
    dev = "cuda"
    splits = json.load(open(C.processed() / "splits.json"))
    stems = sorted(k for k, v in splits.items() if v["split"] == a.split)
    crops = C.processed() / ("crops_autolid" if a.autolid else "crops")
    net = T.load_weights(a.model, T.ckpt_dir(a.model, a.n, a.seed) / "final.pt").to(dev).eval()
    out = C.preds_root(a.split) / a.model / (C.cond_name(a.n, a.seed) + ("_autolid" if a.autolid else ""))
    data = {st: P.load_crop(crops, st) for st in stems}
    for st in stems:
        img, _, box = data[st]
        C.save_mask(out / f"{st}.png", predict_one(net, img, box, dev))
    print(f"{len(stems)} 枚 → {out}")
    # 推論時間：準備運転 20 枚の後の 200 枚（画像が 220 枚に満たなければ先頭から繰り返す）
    times = []
    for i in range(220):
        img, _, box = data[stems[i % len(stems)]]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        predict_one(net, img, box, dev)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    f = C.RESULTS / "infer_time.csv"
    row = dict(model=a.model, n=a.n, seed=a.seed, split=a.split, ms_per_image=1000 * float(np.mean(times[20:])))
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)

if __name__ == "__main__":
    main()
