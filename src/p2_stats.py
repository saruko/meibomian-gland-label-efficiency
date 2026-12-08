"""
6 章の統計。ブートストラップはすべて test のグループ単位（2,000 回、シード 20261004、パーセンタイル法）。
- 6.1 主要比較 10 個：M3・M4 対 M1 × N（10、25、50、100、全数）。Holm 補正。
- 6.2 副次（記述）：全モデル・全条件の各指標、M2−M1 と M3−M4、nnU-Net 全数 − 0.02 に届く最小の N、
  腺面積比の ICC(2,1) と Bland–Altman、層別（上下眼瞼、meiboscore 0／1／2〜3）。
出力：results/primary_comparisons.csv、label_efficiency.csv、secondary_comparisons.csv、min_n.csv、icc_bland_altman.csv、strata.csv
"""
import numpy as np
import pandas as pd

import p2_config as C
from p2_verify_data import load_meiboscore

METRICS = ["dice", "iou", "precision", "recall", "cldice", "hd95"]
NS_ALL = [str(n) for n in C.NS] + [C.FULL]


def group_resample(groups, rng):
    """グループを復元抽出し、選ばれたグループの画像をすべて入れる（同じグループの画像は一緒に入る）"""
    groups = np.asarray(groups)
    u = np.unique(groups)
    pick = rng.choice(u, size=len(u), replace=True)
    members = {g: np.flatnonzero(groups == g) for g in u}
    return np.concatenate([members[g] for g in pick])


def boot_indices(groups, n_boot=C.N_BOOT, seed=C.SEED):
    rng = np.random.default_rng(seed)
    return [group_resample(groups, rng) for _ in range(n_boot)]


def boot_stat(v, idx, f=np.nanmean):
    return np.array([f(v[i]) for i in idx])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def per_image_seed(pm, model, n, metric="dice"):
    """画像 × シードの表（全数は 1 シード、ほかは 5 シードがそろっていること）"""
    d = pm[(pm["model"] == model) & (pm["n"] == n)]
    if d.empty:
        raise ValueError(f"{model} n={n} の結果がない")
    t = d.pivot(index="image", columns="seed", values=metric).sort_index()
    need = 1 if n == C.FULL else 5
    if t.shape[1] != need or t.isna().all(axis=0).any():
        raise ValueError(f"{model} n={n}: シードが {list(t.columns)}（{need} 個必要）")
    return t


def compare(pm, a, b, n, idx, groups):
    """差 ＝ a − b（画像ごとに 5 シード平均してから差、画像で平均）"""
    A, B = per_image_seed(pm, a, n), per_image_seed(pm, b, n)
    if not A.index.equals(B.index) or not A.index.equals(groups.index):
        raise ValueError("画像がそろっていない")
    d = (A.mean(1) - B.mean(1)).to_numpy()
    bs = boot_stat(d, idx, np.mean)
    diff = float(d.mean())
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    per_seed = (A - B).mean(0)
    return dict(a=a, b=b, n=n, diff=diff, ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5),
                ci90_lo=np.percentile(bs, 5), ci90_hi=np.percentile(bs, 95), p=min(max(p, 1 / C.N_BOOT), 1.0),
                n_seeds=len(per_seed), seeds_same_sign=int((np.sign(per_seed) == np.sign(diff)).sum()))


def icc21(x, y):
    """ICC(2,1)：二元配置変量、絶対一致、単一評価（Shrout & Fleiss）"""
    Y = np.column_stack([x, y])
    n, k = Y.shape
    g = Y.mean()
    ssr = k * ((Y.mean(1) - g) ** 2).sum()
    ssc = n * ((Y.mean(0) - g) ** 2).sum()
    sse = ((Y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def icc_pingouin(x, y):
    import pingouin as pg
    d = pd.DataFrame({"t": np.r_[np.arange(len(x)), np.arange(len(x))], "r": ["p"] * len(x) + ["g"] * len(x), "v": np.r_[x, y]})
    t = pg.intraclass_corr(d, targets="t", raters="r", ratings="v")
    t = t.set_index("Type")
    return float(t.loc["ICC(A,1)" if "ICC(A,1)" in t.index else "ICC2", "ICC"])   # pingouin 0.7 で名前が ICC2 → ICC(A,1)


def per_seed_icc_ba(d, image_index):
    """シード単体ごとの ICC(2,1)・Bland-Altman を算出する（5 シード平均による誤差分散縮小を可視化するため）。"""
    rows = []
    for seed, g in d.groupby("seed", sort=True):
        s_df = g.set_index("image").reindex(image_index)
        if s_df[["ratio_pred", "ratio_gt"]].isna().any().any():
            raise ValueError(f"seed={seed}: 腺面積比が欠けている")
        x, y = s_df["ratio_pred"].to_numpy(), s_df["ratio_gt"].to_numpy()
        diff = x - y
        bias, sd = float(diff.mean()), float(diff.std(ddof=1))
        rows.append(dict(
            seed=seed,
            icc21=float(icc21(x, y)),
            bias=bias,
            sd=sd,
            loa_lo=bias - 1.96 * sd,
            loa_hi=bias + 1.96 * sd,
        ))
    return rows


def decide(r):
    sig = r["p_holm"] < 0.05 and (r["n"] == C.FULL or r["seeds_same_sign"] >= 4)
    if sig:
        return "superior" if r["diff"] > 0 else "inferior"
    if -C.EQ_MARGIN <= r["ci90_lo"] and r["ci90_hi"] <= C.EQ_MARGIN:
        return "equivalent"
    return "inconclusive"


def main():
    R = C.RESULTS
    pm = pd.read_csv(R / "per_image_metrics.csv", dtype={"n": str})
    pm["n"] = pm["n"].fillna("")
    imgs = pm[["image", "group_id", "lid"]].drop_duplicates().set_index("image").sort_index()
    groups = imgs["group_id"]
    idx = boot_indices(groups.to_numpy())

    # 6.1 主要比較
    prim = pd.DataFrame([compare(pm, fm, "nnunet", n, idx, groups) for fm in ("sam2", "dino") for n in NS_ALL])
    prim["p_holm"] = holm(prim["p"])
    prim["decision"] = prim.apply(decide, axis=1)
    prim.to_csv(R / "primary_comparisons.csv", index=False)
    print(prim[["a", "n", "diff", "ci95_lo", "ci95_hi", "p_holm", "decision"]])

    # 6.2.2 副次の差
    sec = [compare(pm, a, b, n, idx, groups) for a, b in (("unet", "nnunet"), ("sam2", "dino")) for n in NS_ALL]
    pd.DataFrame(sec).to_csv(R / "secondary_comparisons.csv", index=False)

    # 6.2.1、6.2.7 全モデル・全条件
    rows = []
    for (model, n), d in pm.groupby(["model", "n"], sort=False):
        for m in METRICS:
            t = d.pivot(index="image", columns="seed", values=m).sort_index() if n else d.set_index("image")[[m]].sort_index()
            seed_means = t.mean(0)
            v = t.mean(1).to_numpy()
            bs = boot_stat(v, idx)
            rows.append(dict(model=model, n=n, metric=m, mean=float(seed_means.mean()),
                             sd_seeds=float(seed_means.std(ddof=1)) if len(seed_means) > 1 else np.nan,
                             ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5), n_seeds=t.shape[1]))
        one_empty = d["pred_empty"] != d["gt_empty"]
        rows.append(dict(model=model, n=n, metric="hd95_imputed_count", mean=float(one_empty.sum()), n_seeds=d["seed"].nunique()))
    le = pd.DataFrame(rows)
    le.to_csv(R / "label_efficiency.csv", index=False)

    # 6.2.3 nnU-Net 全数の Dice − 0.02 に届く最小の N
    dice = le[le["metric"] == "dice"].set_index(["model", "n"])["mean"]
    target = dice[("nnunet", C.FULL)] - C.EQ_MARGIN
    mn = []
    for model in ("nnunet", "unet", "sam2", "dino"):
        ok = [n for n in NS_ALL if (model, n) in dice.index and dice[(model, n)] >= target]
        mn.append(dict(model=model, target=target, min_n=ok[0] if ok else "not reached"))
    pd.DataFrame(mn).to_csv(R / "min_n.csv", index=False)

    # 6.2.4 腺面積比の一致（主解析：5 シード平均後、併記：シード別単体モデルの平均・SD および各シード値）
    gr = pd.read_csv(R / "gland_ratio.csv", dtype={"n": str})
    gr["n"] = gr["n"].fillna("")
    out, out_seed = [], []
    for (model, n), d in gr.groupby(["model", "n"], sort=False):
        if model == "gt_mask":
            continue
        t = d.groupby("image").agg(pred=("ratio_pred", "mean"), gt=("ratio_gt", "first")).reindex(groups.index)
        if t.isna().any().any():
            raise ValueError(f"{model} n={n}: 腺面積比が欠けている")
        x, y = t["pred"].to_numpy(), t["gt"].to_numpy()
        icc = icc21(x, y)
        ip = icc_pingouin(x, y)
        if not np.isclose(icc, ip, atol=1e-8):
            raise RuntimeError(f"ICC(2,1) が pingouin と一致しない: {icc} vs {ip}")
        diff = x - y
        bias, sd = diff.mean(), diff.std(ddof=1)
        b_icc = np.array([icc21(x[i], y[i]) for i in idx])
        b_bias = boot_stat(diff, idx, np.mean)
        b_lo = np.array([diff[i].mean() - 1.96 * diff[i].std(ddof=1) for i in idx])
        b_hi = np.array([diff[i].mean() + 1.96 * diff[i].std(ddof=1) for i in idx])
        pc = lambda k, b: {f"{k}_ci_lo": float(np.percentile(b, 2.5)), f"{k}_ci_hi": float(np.percentile(b, 97.5))}
        seed_rows = per_seed_icc_ba(d, groups.index)
        for sr in seed_rows:
            out_seed.append(dict(model=model, n=n, **sr))
        s_iccs = np.array([sr["icc21"] for sr in seed_rows])
        s_bias = np.array([sr["bias"] for sr in seed_rows])
        s_lo = np.array([sr["loa_lo"] for sr in seed_rows])
        s_hi = np.array([sr["loa_hi"] for sr in seed_rows])
        out.append(dict(
            model=model, n=n, icc21=icc, **pc("icc21", b_icc), bias=bias, **pc("bias", b_bias),
            loa_lo=bias - 1.96 * sd, **pc("loa_lo", b_lo), loa_hi=bias + 1.96 * sd, **pc("loa_hi", b_hi),
            n_seeds=len(seed_rows),
            icc21_seed_mean=float(s_iccs.mean()),
            icc21_seed_sd=float(s_iccs.std(ddof=1)) if len(s_iccs) > 1 else np.nan,
            bias_seed_mean=float(s_bias.mean()),
            loa_lo_seed_mean=float(s_lo.mean()),
            loa_hi_seed_mean=float(s_hi.mean()),
        ))
    pd.DataFrame(out).to_csv(R / "icc_bland_altman.csv", index=False)
    pd.DataFrame(out_seed).to_csv(R / "icc_bland_altman_per_seed.csv", index=False)

    # 6.2.6 層別（Dice）
    ms, _ = load_meiboscore(C.raw_dir())
    stratum = {"lid": imgs["lid"], "meiboscore": ms["score"].reindex(imgs.index).map(lambda s: "none" if pd.isna(s) else ("2-3" if s >= 2 else str(int(s))))}
    rows = []
    for (model, n), d in pm.groupby(["model", "n"], sort=False):
        v = d.groupby("image")["dice"].mean().reindex(groups.index)
        for var, lab in stratum.items():
            for level in sorted(lab.unique()):
                sel = (lab == level).to_numpy()
                sub_idx = boot_indices(groups[sel].to_numpy())
                vv = v[sel].to_numpy()
                bs = boot_stat(vv, sub_idx)
                rows.append(dict(model=model, n=n, stratum=var, level=level, n_images=int(sel.sum()), dice=float(vv.mean()),
                                 ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
    pd.DataFrame(rows).to_csv(R / "strata.csv", index=False)


if __name__ == "__main__":
    main()
