"""
5.2：腺面積比、区切り値、自動 meiboscore、評価者の κ。
- 腺面積比 ＝ 眼瞼マスク内の腺の画素数 ÷ 眼瞼マスクの画素数（主解析は正解の眼瞼マスク）
- 区切り値：train の全画像で、正解マスクの腺面積比と正解の meiboscore の二次重み付き κ が最大の組を 0.005 刻みで総当たり。上下眼瞼で別。
  同点は小さい区切り値の組を採る。比が大きいほど点数が低い（r < c1 → 3、c1 ≤ r < c2 → 2、c2 ≤ r < c3 → 1、r ≥ c3 → 0）。
- 比較の目安：上限（正解マスクの比 → 自動 meiboscore）と、評価者間（同じ回の 3 組の平均）、評価者内（回の 3 組の平均、評価者ごと）。
出力：results/gland_ratio.csv、meiboscore_cutpoints.json、meiboscore_agreement.csv（--autolid では *_autolid）

使い方：python p2_clinical.py [--autolid]
"""
import argparse
import json
from itertools import combinations
import numpy as np
import pandas as pd

import p2_config as C
import p2_metrics as Mx
from p2_verify_data import load_meiboscore


def gland_ratio(gland, lid):
    if lid.sum() == 0:
        raise ValueError("眼瞼マスクが空")
    return (gland & lid).sum() / lid.sum()


def compute_pair_ratios(pred_gland, gt_gland, pred_lid, gt_lid):
    """予測・正解の腺面積比を返す。正解側（ratio_gt）の分母は常に正解の眼瞼マスク（gt_lid）を使う。"""
    return gland_ratio(pred_gland, pred_lid), gland_ratio(gt_gland, gt_lid)


def kappa(a, b, weights):
    """重み付き κ（0〜3）。weights は quadratic か linear"""
    a, b = np.asarray(a, int), np.asarray(b, int)
    k = 4
    O = np.zeros((k, k))
    np.add.at(O, (a, b), 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    i, j = np.indices((k, k))
    W = (i - j) ** 2 if weights == "quadratic" else np.abs(i - j)
    return 1 - (W * O).sum() / (W * E).sum()


def score(ratio, cuts):
    c1, c2, c3 = cuts
    r = np.asarray(ratio)
    return 3 - (r >= c1).astype(int) - (r >= c2) - (r >= c3)


def find_cutpoints(ratio, y, step=C.CUT_STEP):
    """二次重み付き κ が最大の (c1 < c2 < c3) を 0〜1 の step 刻みで総当たり。
    p = 3 − a − b − c（a ⊇ b ⊇ c の指示関数）として Σp、Σp²、Σpy を閉じた形で計算する。"""
    r, y = np.asarray(ratio, float), np.asarray(y, float)
    n = len(r)
    g = np.round(np.arange(0, 1 + step / 2, step), 6)
    I = (r[None, :] >= g[:, None]).astype(float)        # (格子, 画像)
    A, Ay = I.sum(1), I @ y
    Sy, Syy = y.sum(), (y ** 2).sum()
    best, arg = -np.inf, None
    for i in range(len(g) - 2):
        a, ay = A[i], Ay[i]
        b, by = A[i + 1:, None], Ay[i + 1:, None]       # j > i
        c, cy = A[None, i + 1:], Ay[None, i + 1:]       # k > j は下で絞る
        Sp = 3 * n - a - b - c
        Spp = 9 * n - 5 * a - 3 * b - c
        Spy = 3 * Sy - ay - by - cy
        num = n * (Spp - 2 * Spy + Syy)
        den = n * Spp - 2 * Sp * Sy + n * Syy
        with np.errstate(divide="ignore", invalid="ignore"):
            kap = 1 - num / den
        kap[np.tril_indices(kap.shape[0])] = -np.inf    # k > j のみ
        kap[~np.isfinite(kap)] = -np.inf
        jj, kk = np.unravel_index(np.argmax(kap), kap.shape)
        if kap[jj, kk] > best + 1e-12:
            best, arg = kap[jj, kk], (g[i], g[i + 1 + jj], g[i + 1 + kk])
    if arg is None:
        raise ValueError("区切り値が決まらない")
    return tuple(float(v) for v in arg), float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autolid", action="store_true", help="6.4：分母を自動の眼瞼マスクにする（_autolid の予測だけ）")
    a = ap.parse_args()
    raw = C.raw_dir()
    splits = json.load(open(C.processed() / "splits.json"))
    gl = C.find_files(raw / "Meibomian Gland Labels")
    ey = C.find_files(raw / "Eyelid Lebels")
    ms, _ = load_meiboscore(raw)   # あいまいな 2 枚は meiboscore の解析から除く
    test = sorted(k for k, v in splits.items() if v["split"] == "test")
    sfx = "_autolid" if a.autolid else ""

    # 区切り値（train の全画像、正解マスク、正解の眼瞼）
    cuts = {}
    for lid in ("upper", "lower"):
        tr = sorted(k for k, v in splits.items() if v["split"] == "train" and v["lid"] == lid and k in ms.index)
        r = [gland_ratio(C.load_mask(gl[st]), C.load_mask(ey[st])) for st in tr]
        c, k = find_cutpoints(r, ms.loc[tr, "score"].to_numpy())
        cuts[lid] = dict(cutpoints=c, qwk_train=k, n_train=len(tr))
    C.RESULTS.mkdir(exist_ok=True)
    if not a.autolid:
        json.dump(cuts, open(C.RESULTS / "meiboscore_cutpoints.json", "w"), indent=1)

    # 感度分析（事後追加）：各 (n, seed) の学習サブセットのみから区切り値を決めた場合
    subsets_path = C.processed() / "subsets.json"
    subsets = json.load(open(subsets_path)) if subsets_path.exists() else {}
    tr_ratios = {
        st: gland_ratio(C.load_mask(gl[st]), C.load_mask(ey[st]))
        for st, v in splits.items() if v["split"] == "train" and st in ms.index
    }

    gt_lidm = {st: C.load_mask(ey[st]) for st in test}
    lid_src = C.find_files(C.data_root() / "preds" / "eyelid") if a.autolid else ey
    pred_lidm = {st: C.load_mask(lid_src[st]) for st in test} if a.autolid else gt_lidm
    rows = []
    for st in test:   # 上限：正解の腺マスク（--autolid 時は予測眼瞼での分母誤差を評価するため pred_lidm / gt_lidm を分離）
        g_gt = C.load_mask(gl[st])
        rp, rg = compute_pair_ratios(g_gt, g_gt, pred_lidm[st], gt_lidm[st])
        rows.append(dict(image=st, model="gt_mask", n="", seed="", ratio_pred=rp, ratio_gt=rg))
    for model, n, s, d in Mx.pred_dirs("test"):
        if model.endswith("_autolid") != a.autolid or not list(d.glob("*.png")):
            continue
        for st in test:
            f = d / f"{st}.png"
            if not f.exists():
                raise FileNotFoundError(f"予測がない: {f}")
            rp, rg = compute_pair_ratios(C.load_mask(f), C.load_mask(gl[st]), pred_lidm[st], gt_lidm[st])
            rows.append(dict(image=st, model=model, n=n, seed=s, ratio_pred=rp, ratio_gt=rg))
    df = pd.DataFrame(rows)
    df["group_id"] = df["image"].map(lambda st: splits[st]["group_id"])
    df["lid"] = df["image"].map(lambda st: splits[st]["lid"])
    df["auto_score"] = [int(score([r], cuts[l]["cutpoints"])[0]) for r, l in zip(df["ratio_pred"], df["lid"])]
    df["gt_score"] = df["image"].map(ms["score"])                       # あいまいな画像は欠測
    df["rounds_complete"] = df["image"].map(ms["rounds_complete"]).fillna(False).astype(bool)
    df.to_csv(C.RESULTS / f"gland_ratio{sfx}.csv", index=False)

    # 一致：主解析は 6 回すべて評価のある画像。感度分析で全画像
    agree = []
    for subset in ("complete", "all"):
        sub = df[df["gt_score"].notna()] if subset == "all" else df[df["rounds_complete"]]
        for (model, n, s), g in sub.groupby(["model", "n", "seed"], sort=False):
            agree.append(dict(subset=subset, model=model, n=n, seed=s, n_images=len(g),
                              qwk=kappa(g["auto_score"], g["gt_score"], "quadratic"),
                              lwk=kappa(g["auto_score"], g["gt_score"], "linear"),
                              accuracy=float((g["auto_score"] == g["gt_score"]).mean())))
        hm = ms.loc[[st for st in test if st in ms.index]]
        if subset == "complete":
            hm = hm[hm["rounds_complete"]]
        for r in human_kappas_pairwise(hm):
            agree.append(dict(subset=subset, **r))
    pd.DataFrame(agree).to_csv(C.RESULTS / f"meiboscore_agreement{sfx}.csv", index=False)

    # サブセット限定区切り値の感度分析（各 N, seed の学習画像のみで区切り値を最適化）
    if subsets:
        sub_agree = compute_subset_cutpoint_agreement(df, subsets, splits, tr_ratios, ms)
        pd.DataFrame(sub_agree).to_csv(C.RESULTS / f"meiboscore_agreement_subset_cuts{sfx}.csv", index=False)
    print(json.dumps(cuts, indent=1))


def fit_subset_cutpoints(stems, splits, tr_ratios, ms):
    """指定された学習サブセット stems のみで上下眼瞼別の区切り値を探索する。
    片側の眼瞼でラベルが 2 種類未満または探索不能な場合は、サブセット全体（上下統合）にフォールバックする。"""
    valid = [st for st in stems if st in tr_ratios and st in ms.index]
    r_all = [tr_ratios[st] for st in valid]
    y_all = ms.loc[valid, "score"].to_numpy()
    pooled_cut = None
    if len(set(y_all)) >= 2:
        try:
            pooled_cut, _ = find_cutpoints(r_all, y_all)
        except ValueError:
            pooled_cut = None
    out = {}
    pooled_used = False
    for lid in ("upper", "lower"):
        sub = [st for st in valid if splits[st]["lid"] == lid]
        y_sub = ms.loc[sub, "score"].to_numpy() if sub else np.array([])
        c = None
        if len(set(y_sub)) >= 2:
            try:
                c, _ = find_cutpoints([tr_ratios[st] for st in sub], y_sub)
            except ValueError:
                c = None
        if c is None:
            if pooled_cut is None:
                return None, True
            c = pooled_cut
            pooled_used = True
        out[lid] = c
    return out, pooled_used


def compute_subset_cutpoint_agreement(df, subsets, splits, tr_ratios, ms):
    """各 (model, n, seed) について、その学習サブセットのみで決めた区切り値で一致度を算出する。"""
    cache = {}
    rows = []
    for subset in ("complete", "all"):
        sub_df = df[df["gt_score"].notna()] if subset == "all" else df[df["rounds_complete"]]
        for (model, n, s), g in sub_df.groupby(["model", "n", "seed"], sort=False):
            n_key, s_key = str(n), str(s)
            if n_key not in subsets or s_key not in subsets[n_key]:
                continue
            key = (n_key, s_key)
            if key not in cache:
                cache[key] = fit_subset_cutpoints(subsets[n_key][s_key], splits, tr_ratios, ms)
            scuts, pooled_used = cache[key]
            if scuts is None:
                continue
            pred_s = np.array([int(score([r], scuts[l])[0]) for r, l in zip(g["ratio_pred"], g["lid"])])
            gt_s = g["gt_score"].to_numpy()
            rows.append(dict(subset=subset, model=model, n=n, seed=s, n_images=len(g),
                             pooled_lid=pooled_used,
                             qwk=kappa(pred_s, gt_s, "quadratic"),
                             lwk=kappa(pred_s, gt_s, "linear"),
                             accuracy=float((pred_s == gt_s).mean())))
    return rows


def human_kappas_pairwise(ms):
    """評価者間（O1Rk 対 O2Rk の 3 組の平均）と評価者内（評価者ごと、回の 3 組の平均）。
    組ごとに両方の評価がある画像だけで κ を出してから平均する（全画像の感度分析では評価不能が組ごとに違うため）"""
    rows = []
    pairs = {"inter_rater": [(f"O1R{k}", f"O2R{k}") for k in (1, 2, 3)],
             "intra_rater1": list(combinations(["O1R1", "O1R2", "O1R3"], 2)),
             "intra_rater2": list(combinations(["O2R1", "O2R2", "O2R3"], 2))}
    for nm, ps in pairs.items():
        q, l, acc, ns = [], [], [], []
        for a, b in ps:
            m = ms[[a, b]].dropna()
            q.append(kappa(m[a], m[b], "quadratic")); l.append(kappa(m[a], m[b], "linear"))
            acc.append(float((m[a] == m[b]).mean())); ns.append(len(m))
        rows.append(dict(model=nm, n="", seed="", n_images=min(ns), qwk=np.mean(q), lwk=np.mean(l), accuracy=np.mean(acc)))
    return rows


if __name__ == "__main__":
    main()
