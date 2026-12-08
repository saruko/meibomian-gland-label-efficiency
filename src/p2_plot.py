"""
9 章の図（原稿の構成、paper/01_claim_evidence_map.md の 2 に合わせる）。出力：figures/
- 図 1：A＝N（対数）× Dice（4 モデルの 5 シード平均 ± シード間の SD）。B＝基盤モデル − nnU-Net の Dice の差と 95% CI（主要比較）、同等の幅 ±0.02
- 図 2：自動 meiboscore の二次重み付き κ（N ごと、5 シード平均 ± SD）と、評価者間・評価者内・正解マスクの参照値
- 補遺の図 S2：腺面積比の Bland–Altman（N = 50 と全数、M1 と全数の Dice が高い方の基盤モデル）
- 補遺の図 S1：予測マスクの例。全数の 4 モデルの Dice の平均が中央値の画像と、下から 10% の画像（test、名前順で同順位なら先）。
  眼瞼の切り出しの範囲を表示し、一致を青緑、予測だけを橙、正解だけを空色で塗る
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import p2_config as C

MODELS = {"nnunet": "M1 nnU-Net", "unet": "M2 U-Net", "sam2": "M3 SAM2.1+LoRA", "dino": "M4 DINOv2+LoRA"}
COL = {"nnunet": "#000000", "unet": "#E69F00", "sam2": "#0072B2", "dino": "#D55E00"}   # Okabe–Ito
MK = {"nnunet": "o", "unet": "s", "sam2": "^", "dino": "D"}
TP, FP, FN = np.array([0, 158, 115]), np.array([230, 159, 0]), np.array([86, 180, 233])
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "font.family": "DejaVu Sans"})


def xticks(ax, xn, n_full):
    ax.set_xscale("log"); ax.set_xticks(list(xn.values())); ax.minorticks_off()
    ax.set_xticklabels([*map(str, C.NS), f"All ({n_full})"])
    ax.set_xlabel("Labeled training images (N)")


def overlay(img, p, g):
    rgb = np.stack([img.astype(float) * 0.7] * 3, -1)
    for m, c in ((p & g, TP), (p & ~g, FP), (~p & g, FN)):
        rgb[m] = c
    return rgb.astype(np.uint8)


def main():
    R, F = C.RESULTS, C.FIGURES
    F.mkdir(exist_ok=True)
    n_full = len(json.load(open(C.processed() / "subsets.json"))[C.FULL]["0"])
    XN = {"10": 10, "25": 25, "50": 50, "100": 100, C.FULL: n_full}
    le = pd.read_csv(R / "label_efficiency.csv", dtype={"n": str})
    d = le[le["metric"] == "dice"]

    # 図 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for m, lab in MODELS.items():
        t = d[d["model"] == m].set_index("n").reindex(list(XN))
        if t["mean"].isna().any():
            raise ValueError(f"{m} の Dice がそろっていない")
        a.errorbar(list(XN.values()), t["mean"], yerr=t["sd_seeds"].fillna(0), marker=MK[m], ms=4, capsize=2, lw=1, label=lab, color=COL[m])
    xticks(a, XN, n_full); a.set_ylabel("Dice (test set)"); a.legend(loc="lower right", frameon=False)
    a.text(-0.16, 1.02, "A", transform=a.transAxes, fontsize=10, fontweight="bold")
    pc = pd.read_csv(R / "primary_comparisons.csv", dtype={"n": str})
    b.axhspan(-C.EQ_MARGIN, C.EQ_MARGIN, color="0.9", lw=0, label=f"Equivalence margin (±{C.EQ_MARGIN})")
    b.axhline(0, color="0.5", lw=0.8)
    for m, off in (("sam2", 0.96), ("dino", 1.04)):
        t = pc[pc["a"] == m].set_index("n").reindex(list(XN))
        x = np.array(list(XN.values())) * off
        b.errorbar(x, t["diff"], yerr=[t["diff"] - t["ci95_lo"], t["ci95_hi"] - t["diff"]], fmt=MK[m], ms=4, capsize=2, lw=1,
                   color=COL[m], label=f"{MODELS[m]} − M1 nnU-Net")
    xticks(b, XN, n_full); b.set_ylabel("Difference in Dice (95% CI)"); b.legend(loc="upper right", frameon=False)
    b.text(-0.16, 1.02, "B", transform=b.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(F / "fig1_label_efficiency.png", dpi=600); plt.close(fig)

    # 図 2
    ag = pd.read_csv(R / "meiboscore_agreement.csv", dtype={"n": str})
    ag = ag[ag["subset"] == "complete"]
    fig, ax = plt.subplots(figsize=(3.5, 4.0))
    refs =(("intra_rater1", "Intra-rater, grader 1", "#CC79A7", "-."), ("intra_rater2", "Intra-rater, grader 2", "#56B4E9", "-."),
            ("inter_rater", "Inter-rater", "#009E73", "--"), ("gt_mask", "Reference: ground-truth gland mask", "0.4", ":"))
    for k, lab, c, ls in refs:
        ax.axhline(float(ag[ag["model"] == k]["qwk"].iloc[0]), color=c, ls=ls, lw=1, label=lab)
    for i, m in enumerate(MODELS):
        x = np.array(list(XN.values())) * (0.94 + 0.04 * i)
        g = ag[ag["model"] == m].groupby("n")["qwk"]
        mu, sd = g.mean().reindex(list(XN)), g.std(ddof=1).reindex(list(XN)).fillna(0)
        ax.errorbar(x, mu, yerr=sd, marker=MK[m], ms=4, capsize=2, lw=1, color=COL[m], label=MODELS[m])
    xticks(ax, XN, n_full); ax.set_ylabel("Quadratic weighted κ"); ax.set_ylim(0.2, 0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(F / "fig2_meiboscore_kappa.png", dpi=600); plt.close(fig)

    # 補遺の図 S2（Bland–Altman）
    best = max(("sam2", "dino"), key=lambda m: float(d[(d["model"] == m) & (d["n"] == C.FULL)]["mean"].iloc[0]))
    gr = pd.read_csv(R / "gland_ratio.csv", dtype={"n": str})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey=True)
    for i, n in enumerate(("50", C.FULL)):
        for j, m in enumerate(("nnunet", best)):
            t = gr[(gr["model"] == m) & (gr["n"] == n)].groupby("image").agg(p=("ratio_pred", "mean"), g=("ratio_gt", "first"))
            mean, diff = (t["p"] + t["g"]) / 2, t["p"] - t["g"]
            bias, s = diff.mean(), diff.std(ddof=1)
            ax = axes[i, j]
            ax.scatter(mean, diff, s=5, alpha=0.6, color=COL[m], marker=MK[m], lw=0)
            for y, ls in ((bias, "-"), (bias - 1.96 * s, "--"), (bias + 1.96 * s, "--")):
                ax.axhline(y, color="k", ls=ls, lw=0.8)
            ax.set_title(f"{MODELS[m]}, N = {n if n != C.FULL else f'All ({n_full})'}")
    for ax in axes[-1]:
        ax.set_xlabel("Mean of predicted and ground-truth gland area ratio")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted − ground truth")
    fig.tight_layout(); fig.savefig(F / "figS2_bland_altman.png", dpi=600); plt.close(fig)

    # 補遺の図 S1（予測マスクの例）
    pm = pd.read_csv(R / "per_image_metrics.csv", dtype={"n": str})
    full = pm[pm["model"].isin(list(MODELS)) & (pm["n"] == C.FULL)].groupby("image")["dice"].mean().sort_index()
    order = full.sort_values(kind="stable")
    ex = [order.index[len(order) // 2], order.index[len(order) // 10]]
    boxes = json.load(open(C.processed() / "crops" / "boxes.json"))
    raw = C.raw_dir()
    im, gl = C.find_files(raw / "Original Images"), C.find_files(raw / "Meibomian Gland Labels")
    fig, axes = plt.subplots(5, 4, figsize=(7.0, 4.6))
    for e, st in enumerate(ex):
        y0, y1, x0, x1 = boxes[st]
        img, g = C.load_gray(im[st])[y0:y1, x0:x1], C.load_mask(gl[st])[y0:y1, x0:x1]
        for c, n in enumerate(("10", C.FULL)):
            col = 2 * e + c
            axes[0, col].imshow(img if c == 0 else overlay(img, g, g), cmap="gray")
            axes[0, col].set_title((f"Example {e + 1}: image" if c == 0 else "Ground truth"))
            for r, m in enumerate(MODELS, start=1):
                p = C.load_mask(C.preds_root("test") / m / C.cond_name(n, 0) / f"{st}.png")[y0:y1, x0:x1]
                dsc = 2 * (p & g).sum() / (p.sum() + g.sum())
                axes[r, col].imshow(overlay(img, p, g))
                axes[r, col].set_title(f"{MODELS[m]}, N = {n if n != C.FULL else 'All'} (Dice {dsc:.2f})", fontsize=6)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(); fig.savefig(F / "figS1_examples.png", dpi=600); plt.close(fig)
    json.dump({"median": ex[0], "lower_decile": ex[1]}, open(F / "figS1_examples.json", "w"), indent=1)


if __name__ == "__main__":
    main()
