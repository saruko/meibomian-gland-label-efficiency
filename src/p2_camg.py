"""
6.3：外部データ CAMG（記述的）。MGD-1K で学習した重み（N = 50 の 5 シードと全数、4 モデル）を再学習せずに当てる。
- 置き場所：PLAN2_DATA/CAMG dataset/{img,roi,seg}/、CAMG dataset.xlsx（figshare v7、100 枚）。
- 腺マスク（seg）と腺の領域のマスク（roi）は 740×350 で、画像（888×414）を縮小した格子にある。
  画像はグレースケールにして 740×350 に双線形で縮小し、指標はこの格子で計算する。
- 画像とマスクの位置の確認（事後追加。逸脱の記録 2026-12-08）：腺マスクを上下左右に −12〜+12 画素（3 刻み）ずらし、
  roi の中で「マスク内 − マスク外」の明るさ（局所の平均を引いた値）が最大になるずれが ±3 画素以内なら、位置が合っているとする。
  合わない組は解析から除く（モデルの予測を見る前に決める）。
- 切り出し：roi の外接矩形を 16 画素広げる（3.1 と同じ関数）。腺面積比の分母は roi。
- ファイル名：画像の「Image 449」は seg・roi・表の 49 番にあたる（位置の確認で一致）。roi の「32 (2)」「39 (2)」は 32 番・39 番。
出力：results/camg_qc.csv、camg_per_image.csv、camg_summary.csv、PLAN2_DATA/preds_camg/

使い方：python p2_camg.py（nnUNet_n_proc_DA を設定しておく）
"""
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

import p2_config as C
import p2_metrics as Mx
import p2_nnunet as PN
import p2_prepare as P
import p2_predict as PR
import p2_stats as ST
import p2_train as T

H, W = 350, 740
CONDS = [(50, s) for s in range(5)] + [(C.FULL, 0)]
IMG_ALIAS = {"49": "449"}
SHIFTS = [(dy, dx) for dy in range(-12, 13, 3) for dx in range(-12, 13, 3)]


def key(p):
    """'Seg 1 .jpg' → '1'、'ROI 32 (2).jpg' → '32'"""
    return re.sub(r"\s*\(2\)$", "", re.sub(r"^(Image|ROI|Seg)\s*", "", p.stem).strip())


def files(d):
    out = {}
    for p in sorted(d.iterdir()):
        k = key(p)
        if k in out:
            raise ValueError(f"番号が重複: {p.name} と {out[k].name}")
        out[k] = p
    return out


def load_img(p):
    return np.asarray(Image.open(p).convert("L").resize((W, H), Image.BILINEAR))


def load_m(p):
    m = np.asarray(Image.open(p).convert("L")) > 127
    if m.shape != (H, W):
        raise ValueError(f"マスクが 740×350 でない: {p}")
    return m


def alignment(img, seg, roi):
    """ずらしたときの明るさの差。返り値：(最大になるずれ, ずれなしの値)"""
    I = img.astype(float) - gaussian_filter(img.astype(float), 15)
    v = {}
    for dy, dx in SHIFTS:
        s = np.roll(np.roll(seg, dy, 0), dx, 1)
        v[(dy, dx)] = I[s & roi].mean() - I[roi & ~s].mean()
    return max(v, key=v.get), v[(0, 0)]


def main():
    R = C.data_root() / "CAMG dataset"
    F = {d: files(R / d) for d in ("img", "roi", "seg")}
    for k, a in IMG_ALIAS.items():
        F["img"][k] = F["img"].pop(a)
    if not (set(F["img"]) == set(F["roi"]) == set(F["seg"])):
        raise ValueError(f"画像・roi・seg の番号が合わない: {set(F['img']) ^ set(F['seg'])}, {set(F['roi']) ^ set(F['seg'])}")
    keys = sorted(F["seg"], key=int)

    # 位置の確認
    qc, data = [], {}
    for k in keys:
        img, seg, roi = load_img(F["img"][k]), load_m(F["seg"][k]), load_m(F["roi"][k])
        best, c0 = alignment(img, seg, roi)
        ok = max(abs(best[0]), abs(best[1])) <= 3
        qc.append(dict(id=k, best_dy=best[0], best_dx=best[1], contrast0=c0, included=ok))
        if ok:
            data[k] = (img, seg, roi, P.crop_box(roi))
    pd.DataFrame(qc).to_csv(C.RESULTS / "camg_qc.csv", index=False)
    inc = sorted(data, key=int)
    print(f"位置が合う {len(inc)} 枚 / {len(keys)} 枚")

    # 推論
    D = C.data_root()
    preds_root = D / "preds_camg"
    inp = D / "nnunet" / "inputs" / "camg"
    inp.mkdir(parents=True, exist_ok=True)
    for k in inc:
        y0, y1, x0, x1 = data[k][3]
        Image.fromarray(data[k][0][y0:y1, x0:x1]).save(inp / f"camg{k}_0000.png")
    PN.set_env()
    for n, s in CONDS:
        tmp = D / "nnunet" / "out" / f"camg_{C.cond_name(n, s)}"
        PN.predict(C.NNUNET_IDS[(n, s)], PN.TRAINER[250], inp, tmp)
        for k in inc:
            prob = np.load(tmp / f"camg{k}.npz")["probabilities"]
            box = data[k][3]
            p = prob[1].reshape(prob.shape[-2:])
            if p.shape != (box[1] - box[0], box[3] - box[2]):
                raise ValueError(f"確率の大きさが切り出しと違う: {k}")
            C.save_mask(preds_root / "nnunet" / C.cond_name(n, s) / f"{k}.png", P.binarize(P.paste(p, box, (H, W))))
    dev = "cuda"
    for model in ("unet", "sam2", "dino"):
        for n, s in CONDS:
            net = T.load_weights(model, T.ckpt_dir(model, n, s) / "final.pt").to(dev).eval()
            for k in inc:
                img, _, _, box = data[k]
                y0, y1, x0, x1 = box
                C.save_mask(preds_root / model / C.cond_name(n, s) / f"{k}.png", PR.predict_one(net, img[y0:y1, x0:x1], box, dev, (H, W)))
            del net
            torch.cuda.empty_cache()

    # 指標と腺面積比（分母は roi）
    rows = []
    for model in ("nnunet", "unet", "sam2", "dino"):
        for n, s in CONDS:
            for k in inc:
                _, seg, roi, _ = data[k]
                p = C.load_mask(preds_root / model / C.cond_name(n, s) / f"{k}.png")
                rows.append(dict(id=k, model=model, n=str(n), seed=s, **Mx.all_metrics(p, seg),
                                 ratio_pred=(p & roi).sum() / roi.sum(), ratio_gt=(seg & roi).sum() / roi.sum()))
    pi = pd.DataFrame(rows)
    pi.to_csv(C.RESULTS / "camg_per_image.csv", index=False)

    # 要約：画像ごとに 5 シードを平均してから集計。ブートストラップは画像（＝小児 1 名）単位
    idx = ST.boot_indices(np.array(inc))
    out = []
    for (model, n), d in pi.groupby(["model", "n"], sort=False):
        t = d.groupby("id").agg(dice=("dice", "mean"), cldice=("cldice", "mean"), hd95=("hd95", "mean"),
                                pred=("ratio_pred", "mean"), gt=("ratio_gt", "first")).reindex(inc)
        dice = t["dice"].to_numpy()
        x, y = t["pred"].to_numpy(), t["gt"].to_numpy()
        diff = x - y
        b_dice = ST.boot_stat(dice, idx)
        b_icc = np.array([ST.icc21(x[i], y[i]) for i in idx])
        b_bias = ST.boot_stat(diff, idx, np.mean)
        pc = lambda b: (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
        out.append(dict(model=model, n=n, n_images=len(inc), n_seeds=d["seed"].nunique(),
                        dice=float(dice.mean()), dice_ci_lo=pc(b_dice)[0], dice_ci_hi=pc(b_dice)[1],
                        cldice=float(t["cldice"].mean()), hd95=float(t["hd95"].mean()),
                        pred_empty=int(d["pred_empty"].sum()),
                        icc21=float(ST.icc21(x, y)), icc21_ci_lo=pc(b_icc)[0], icc21_ci_hi=pc(b_icc)[1],
                        bias=float(diff.mean()), bias_ci_lo=pc(b_bias)[0], bias_ci_hi=pc(b_bias)[1],
                        loa_lo=float(diff.mean() - 1.96 * diff.std(ddof=1)), loa_hi=float(diff.mean() + 1.96 * diff.std(ddof=1))))
    sm = pd.DataFrame(out)
    sm.to_csv(C.RESULTS / "camg_summary.csv", index=False)
    print(sm.round(3).to_string())


if __name__ == "__main__":
    main()
