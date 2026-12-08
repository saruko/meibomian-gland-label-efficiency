"""
3.3：M1（nnU-Net v2、2D）の前処理・学習・推論の呼び出し。最終の重み（fold all）を使い、val は使わない。
予測の確率（--save_probabilities）を全画像に貼り戻し、0.5 で二値化して保存する。
出力：nnunet/results/、preds/nnunet/n{N}_s{s}[_e1000][_autolid]/、results/train_log.csv

使い方：
  python p2_nnunet.py --n N --seed s --split {val,test} [--epochs 1000] [--autolid]
  python p2_nnunet.py --eyelid      6.4：眼瞼用（ID 530）を学習し、test の全画像の眼瞼を予測 → preds/eyelid/
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import p2_config as C
import p2_prepare as P

TRAINER = {250: "nnUNetTrainer_250epochs", 1000: "nnUNetTrainer"}


def set_env():
    nn = C.data_root() / "nnunet"
    for k, sub in (("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"), ("nnUNet_results", "results")):
        (nn / sub).mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(nn / sub)
    if "nnUNet_n_proc_DA" not in os.environ:
        raise SystemExit("環境変数 nnUNet_n_proc_DA を設定する（データ拡張のプロセス数、3.3）")


def sh(cmd):
    """nnU-Net のコマンドは、環境を有効化していなくても動くよう、実行中の Python と同じ Scripts から呼ぶ"""
    print(">", " ".join(cmd), flush=True)
    exe = Path(sys.executable).parent / (cmd[0] + ".exe")
    # PYTHONUTF8=1 のままだと、nnU-Net が hostname の出力（日本語版 Windows では cp932）を UTF-8 で読んで止まる
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    subprocess.run([str(exe) if exe.exists() else cmd[0], *cmd[1:]], check=True, env=env)


def train_dir(did, trainer):
    d = list((C.data_root() / "nnunet" / "results").glob(f"Dataset{did}_*"))
    if len(d) != 1:
        raise FileNotFoundError(f"Dataset{did} の結果フォルダが {len(d)} 個")
    return d[0] / f"{trainer}__nnUNetPlans__2d" / "fold_all"


def train(did, trainer):
    """未学習なら前処理と学習を行う。学習時間を返す（学習済みなら None）"""
    pre = C.data_root() / "nnunet" / "preprocessed"
    if not list(pre.glob(f"Dataset{did}_*")):
        sh(["nnUNetv2_plan_and_preprocess", "-d", str(did), "--verify_dataset_integrity"])
    if list((C.data_root() / "nnunet" / "results").glob(f"Dataset{did}_*")) and (train_dir(did, trainer) / "checkpoint_final.pth").exists():
        return None
    t0 = time.time()
    sh(["nnUNetv2_train", str(did), "2d", "all", "-tr", trainer])
    return (time.time() - t0) / 60


def predict(did, trainer, inp, out):
    sh(["nnUNetv2_predict", "-i", str(inp), "-o", str(out), "-d", str(did), "-c", "2d", "-f", "all", "-tr", trainer, "--save_probabilities"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=C.parse_n)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--split", choices=["val", "test"])
    ap.add_argument("--epochs", type=int, default=250, choices=[250, 1000])
    ap.add_argument("--autolid", action="store_true")
    ap.add_argument("--eyelid", action="store_true")
    a = ap.parse_args()
    set_env()
    D = C.data_root()
    if a.eyelid:
        did, tr = C.NNUNET_EYELID_ID, TRAINER[250]
        train(did, tr)
        tmp = D / "nnunet" / "out" / "eyelid_test"
        predict(did, tr, D / "nnunet" / "inputs" / "full_test", tmp)
        for f in sorted(tmp.glob("*.png")):
            C.save_mask(D / "preds" / "eyelid" / f.name, C.load_gray(f) == 1)
        return
    if a.n is None or a.seed is None or a.split is None:
        raise SystemExit("--n、--seed、--split が必要")
    if (a.n, a.seed) not in C.NNUNET_IDS:
        raise SystemExit(f"条件 {(a.n, a.seed)} は 21 条件にない")
    if a.epochs == 1000 and a.n != C.FULL:
        raise SystemExit("1,000 エポックは全数の条件だけ（3.3）")
    if a.autolid and a.split != "test":
        raise SystemExit("--autolid は test だけ")
    did, tr = C.NNUNET_IDS[(a.n, a.seed)], TRAINER[a.epochs]
    minutes = train(did, tr)
    if minutes is not None:
        ck = torch.load(train_dir(did, tr) / "checkpoint_final.pth", map_location="cpu", weights_only=False)
        row = dict(model="nnunet" if a.epochs == 250 else "nnunet_e1000", n=a.n, seed=a.seed, iters=a.epochs * 250,
                   trainable_params=sum(v.numel() for v in ck["network_weights"].values() if v.dtype.is_floating_point),
                   train_minutes=round(minutes, 2), peak_gpu_mb=np.nan, final_loss=np.nan, git_commit=C.git_commit(),
                   device=torch.cuda.get_device_name(0))
        f = C.RESULTS / "train_log.csv"
        C.RESULTS.mkdir(exist_ok=True)
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    crops_name = "crops_autolid" if a.autolid else "crops"
    tag = C.cond_name(a.n, a.seed) + ("_e1000" if a.epochs == 1000 else "") + ("_autolid" if a.autolid else "")
    tmp = D / "nnunet" / "out" / f"{tag}_{a.split}"
    predict(did, tr, D / "nnunet" / "inputs" / f"{crops_name}_{a.split}", tmp)
    splits = json.load(open(C.processed() / "splits.json"))
    stems = sorted(k for k, v in splits.items() if v["split"] == a.split)
    out = C.preds_root(a.split) / "nnunet" / tag
    for st in stems:
        f = tmp / f"{st}.npz"
        if not f.exists():
            raise FileNotFoundError(f"nnU-Net の確率がない: {f}")
        prob = np.load(f)["probabilities"]           # (クラス, 1, 縦, 横)：2D の png は z=1 として扱われる
        img, _, box = P.load_crop(C.processed() / crops_name, st)
        p = prob[1].reshape(prob.shape[-2:])
        if p.shape != img.shape:
            raise ValueError(f"確率の大きさ {p.shape} が切り出し {img.shape} と違う: {st}")
        C.save_mask(out / f"{st}.png", P.binarize(P.paste(p, box)))
    print(f"{len(stems)} 枚 → {out}")


if __name__ == "__main__":
    main()
