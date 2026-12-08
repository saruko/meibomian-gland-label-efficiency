"""
原稿の表 1（データの内訳）と表 3（計算量）の元になる CSV を作る。
- table1_data.csv：分割ごとの画像数、グループ数、上下眼瞼、左右眼、meiboscore（0〜3、なし）、正解マスクの腺面積比（平均、SD）
- table3_compute.csv：モデルごとの学習するパラメータ数、全数の条件の学習時間と最大 GPU メモリ（RTX 5080）、
  1 枚あたりの推論時間（M2〜M4、test、21 条件の平均。infer_time.csv の重複行は除く）
使い方：python p2_tables.py
"""
import json
import numpy as np
import pandas as pd

import p2_config as C
from p2_verify_data import load_meiboscore


def main():
    R = C.RESULTS
    splits = json.load(open(C.processed() / "splits.json"))
    ms, _ = load_meiboscore(C.raw_dir())
    gr = pd.read_csv(R / "gland_ratio.csv")
    ratio = gr[gr["model"] == "gt_mask"].set_index("image")["ratio_gt"]   # test だけ
    rows = []
    for sp in ("train", "val", "test", "all"):
        st = [k for k, v in splits.items() if sp == "all" or v["split"] == sp]
        sc = ms["score"].reindex(st)
        r = dict(split=sp, images=len(st), groups=len({splits[k]["group_id"] for k in st}),
                 upper=sum(splits[k]["lid"] == "upper" for k in st), lower=sum(splits[k]["lid"] == "lower" for k in st),
                 od=sum(splits[k]["eye"] == "OD" for k in st), os=sum(splits[k]["eye"] == "OS" for k in st),
                 rounds_complete=int(ms["rounds_complete"].reindex(st).fillna(False).astype(bool).sum()))
        for s in (0, 1, 2, 3):
            r[f"score{s}"] = int((sc == s).sum())
        r["score_missing"] = int(sc.isna().sum())
        if sp == "test":
            r["gland_ratio_mean"], r["gland_ratio_sd"] = float(ratio.reindex(st).mean()), float(ratio.reindex(st).std(ddof=1))
        rows.append(r)
    pd.DataFrame(rows).to_csv(R / "table1_data.csv", index=False)

    tl = pd.read_csv(R / "train_log.csv", dtype={"n": str})
    it = pd.read_csv(R / "infer_time.csv", dtype={"n": str}).drop_duplicates(["model", "n", "seed", "split"], keep="first")
    it = it[it["split"] == "test"]
    out = []
    for m in ("nnunet", "unet", "sam2", "dino"):
        f = tl[(tl["model"] == m) & (tl["n"] == C.FULL)].iloc[0]
        out.append(dict(model=m, trainable_params=int(f["trainable_params"]), iters=int(f["iters"]),
                        train_minutes_full=float(f["train_minutes"]), device_full=f["device"],
                        peak_gpu_mb_full=f["peak_gpu_mb"],
                        infer_ms=float(it[it["model"] == m]["ms_per_image"].mean()) if m != "nnunet" else float("nan"),
                        infer_runs=int((it["model"] == m).sum())))
    pd.DataFrame(out).to_csv(R / "table3_compute.csv", index=False)
    print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(out).to_string())
    sensitivity(R, splits)


def sensitivity(R, splits):
    """補遺の感度分析の表：主解析、自動の眼瞼、nnU-Net 1,000 エポック、評価不能を含む meiboscore、
    区切り値を部分集合だけで決めた場合。Dice・ICC(2,1)・二次重み付き κ はシード平均（ICC は画像ごとにシードを平均してから）。
    眼瞼用 nnU-Net の test の眼瞼 Dice も出す。出力：results/table_s_sensitivity.csv"""
    from p2_stats import icc21
    le = pd.read_csv(R / "label_efficiency.csv", dtype={"n": str})
    le = le[le["metric"] == "dice"].set_index(["model", "n"])["mean"]
    ib = pd.read_csv(R / "icc_bland_altman.csv", dtype={"n": str}).set_index(["model", "n"])["icc21"]
    ag = pd.read_csv(R / "meiboscore_agreement.csv", dtype={"n": str})
    aa = pd.read_csv(R / "meiboscore_agreement_autolid.csv", dtype={"n": str})
    sc = pd.read_csv(R / "meiboscore_agreement_subset_cuts.csv", dtype={"n": str})
    gra = pd.read_csv(R / "gland_ratio_autolid.csv", dtype={"n": str})
    k = lambda d, sub, m, n: float(d[(d["subset"] == sub) & (d["model"] == m) & (d["n"] == n)]["qwk"].mean())
    out = []
    for m in ("nnunet", "unet", "sam2", "dino"):
        for n in ("10", "25", "50", "100", C.FULL):
            out.append(dict(analysis="main", model=m, n=n, dice=le[(m, n)], icc21=ib[(m, n)], qwk=k(ag, "complete", m, n)))
            out.append(dict(analysis="subset_cuts", model=m, n=n, qwk=k(sc, "complete", m, n),
                            pooled_lid_runs=int(sc[(sc["subset"] == "complete") & (sc["model"] == m) & (sc["n"] == n)]["pooled_lid"].sum())))
            out.append(dict(analysis="all_scores", model=m, n=n, qwk=k(ag, "all", m, n)))
        for n in ("50", C.FULL):
            t = gra[(gra["model"] == f"{m}_autolid") & (gra["n"] == n)].groupby("image").agg(p=("ratio_pred", "mean"), g=("ratio_gt", "first"))
            out.append(dict(analysis="autolid", model=m, n=n, dice=le[(f"{m}_autolid", n)], icc21=float(icc21(t["p"].to_numpy(), t["g"].to_numpy())),
                            qwk=k(aa, "complete", f"{m}_autolid", n)))
    q = lambda sub, m: float(ag[(ag["subset"] == sub) & (ag["model"] == m)]["qwk"].mean())
    out.append(dict(analysis="nnunet_1000ep", model="nnunet", n=C.FULL, dice=le[("nnunet_e1000", C.FULL)],
                    icc21=ib[("nnunet_e1000", C.FULL)], qwk=q("complete", "nnunet_e1000")))
    for ref in ("gt_mask", "inter_rater", "intra_rater1", "intra_rater2"):
        out.append(dict(analysis="reference_all_scores", model=ref, qwk=q("all", ref)))
    # 眼瞼用 nnU-Net の眼瞼 Dice（test）
    raw = C.raw_dir()
    ey, pe = C.find_files(raw / "Eyelid Lebels"), C.find_files(C.data_root() / "preds" / "eyelid")
    test = sorted(s for s, v in splits.items() if v["split"] == "test")
    dl = []
    for st in test:
        g, p = C.load_mask(ey[st]), C.load_mask(pe[st])
        dl.append(2 * (g & p).sum() / (g.sum() + p.sum()))
    dl = np.array(dl)
    out.append(dict(analysis="eyelid_dice", model="eyelid_nnunet", dice=float(dl.mean()), dice_min=float(dl.min()), dice_p5=float(np.percentile(dl, 5))))
    pd.DataFrame(out).to_csv(R / "table_s_sensitivity.csv", index=False)
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    main()
