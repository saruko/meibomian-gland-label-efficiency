"""
3.6：M2〜M4 の学習。反復数は固定、最終反復の重みを保存する（検証による早期終了や重みの選択はしない）。
出力：checkpoints/{model}/n{N}_s{s}/final.pt、results/train_log.csv

使い方：python p2_train.py --model {unet,sam2,dino} --n {10,25,50,100,full} --seed s --iters K [--accum 2]
"""
import argparse
import json
import math
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import p2_config as C
import p2_prepare as P
import p2_models as M


def canvas(img, mask, model):
    """切り出し → letterbox（SAM2 は 1024×1024 の左上に置く）。返り値：画像 (H,W)、マスク、有効範囲 (H,W) bool、(hn, wn)"""
    lb, (hn, wn) = P.letterbox(img, model.size)
    H, W = lb.shape
    if isinstance(model, M.SAM2LoRA):
        H = W = model.side
    x = np.zeros((H, W), np.float32)
    x[:lb.shape[0], :lb.shape[1]] = lb
    v = np.zeros((H, W), bool)
    v[:hn, :wn] = True
    t = np.zeros((H, W), np.float32)
    if mask is not None:
        t[:lb.shape[0], :lb.shape[1]] = P.binarize(P.letterbox(mask.astype(np.float32), model.size)[0])
    return x, t, v, (hn, wn)


def normalize(x, model):
    """グレースケール（0〜255）→ 3 チャンネルに複製し、事前学習の平均・標準偏差で正規化"""
    x = torch.as_tensor(x / 255.0, dtype=torch.float32)[None].repeat(3, 1, 1)
    m = torch.tensor(model.mean)[:, None, None]
    s = torch.tensor(model.std)[:, None, None]
    return (x - m) / s


def run(model, x, hw):
    """hw: (B,2) の有効範囲。SAM2 には有効範囲全体の枠を与える"""
    if isinstance(model, M.SAM2LoRA):
        boxes = torch.stack([torch.zeros(len(hw)), torch.zeros(len(hw)), hw[:, 1].float(), hw[:, 0].float()], 1).to(x.device)
        return model(x, boxes)
    return model(x)


def augmenter(seed):
    import albumentations as A
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.8, 1.2), rotate=(-10, 10), shear=(-5, 5)),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
        A.RandomGamma(gamma_limit=(80, 120)),
    ], seed=seed)


def loss_fn(logit, t, v):
    """Dice 損失 ＋ BCE（等しい重み）。余白を除いた範囲だけで計算"""
    p = torch.sigmoid(logit)
    inter = (p * t * v).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / ((p * v).sum((1, 2, 3)) + (t * v).sum((1, 2, 3)) + 1)
    bce = (F.binary_cross_entropy_with_logits(logit, t, reduction="none") * v).sum() / v.sum()
    return dice.mean() + bce


def lr_at(i, iters, warm=100):
    return (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(iters - warm, 1)))


def ckpt_dir(model, n, s):
    return C.data_root() / "checkpoints" / model / C.cond_name(n, s)


def save_weights(net, name, path):
    keep = {k for k, p in net.named_parameters() if p.requires_grad}
    sd = {k: v for k, v in net.state_dict().items() if name == "unet" or k in keep}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, path)


def load_weights(name, path):
    if not path.exists():
        raise FileNotFoundError(f"重みがない: {path}")
    net = M.build(name)
    r = net.load_state_dict(torch.load(path, map_location="cpu"), strict=(name == "unet"))
    if r.unexpected_keys:
        raise RuntimeError(f"重みのキーが合わない: {r.unexpected_keys[:4]}")
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unet", "sam2", "dino"])
    ap.add_argument("--n", required=True, type=C.parse_n)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--iters", required=True, type=int)
    ap.add_argument("--accum", type=int, default=1, choices=[1, 2], help="2 なら バッチ 2 × 勾配累積 2")
    a = ap.parse_args()
    if a.n == C.FULL and a.seed != 0:
        raise SystemExit("全数の条件は seed 0 だけ")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が使えない")
    commit = C.git_commit()
    seed = C.SEED + a.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    names = json.load(open(C.processed() / "subsets.json"))[str(a.n)][str(a.seed)]
    crops = C.processed() / "crops"
    data = [P.load_crop(crops, st)[:2] for st in names]
    aug = augmenter(seed)

    dev = "cuda"
    net = M.build(a.model).to(dev)
    n_tr = M.n_trainable(net)
    print(f"{a.model} n={a.n} s={a.seed}: 学習するパラメータ {n_tr:,}")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_at(i, a.iters))
    bs = 4 // a.accum
    rng = np.random.default_rng(seed)
    order = []
    torch.cuda.reset_peak_memory_stats()
    t0, losses = time.time(), []
    net.train()
    for it in range(a.iters):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.accum):
            xs, ts, vs, hws = [], [], [], []
            for _ in range(bs):
                if not order:
                    order = list(rng.permutation(len(data)))
                img, msk = data[order.pop()]
                o = aug(image=img, mask=msk.astype(np.uint8))
                x, t, v, hw = canvas(o["image"], o["mask"] > 0, net)
                xs.append(normalize(x, net)); ts.append(torch.from_numpy(t)[None]); vs.append(torch.from_numpy(v)[None].float()); hws.append(hw)
            x, t, v = torch.stack(xs).to(dev), torch.stack(ts).to(dev), torch.stack(vs).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = run(net, x, torch.tensor(hws))
            loss = loss_fn(logit.float(), t, v) / a.accum
            loss.backward()
            tot += loss.item()
        opt.step(); sched.step()
        losses.append(tot)
        if (it + 1) % 100 == 0:
            print(f"  {it + 1}/{a.iters} loss {np.mean(losses[-100:]):.4f}")
    minutes = (time.time() - t0) / 60
    out = ckpt_dir(a.model, a.n, a.seed)
    save_weights(net, a.model, out / "final.pt")
    row = dict(model=a.model, n=a.n, seed=a.seed, iters=a.iters, trainable_params=n_tr, train_minutes=round(minutes, 2),
               peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20), final_loss=float(np.mean(losses[-100:])),
               git_commit=commit, device=torch.cuda.get_device_name(0))
    C.RESULTS.mkdir(exist_ok=True)
    f = C.RESULTS / "train_log.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(row)


if __name__ == "__main__":
    main()
