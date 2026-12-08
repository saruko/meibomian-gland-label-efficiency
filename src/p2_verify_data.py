"""
手順 2：データの確認（analysis_plan.md 2.1、8 章）。
枚数、大きさ、ファイル名の解析、マスクの値、meiboscore の表との突き合わせ → results/data_inventory.csv
確認項目を満たさなければ最後に止める（inventory は書き出す）。

使い方：python p2_verify_data.py [生データのフォルダ]（既定 PLAN2_DATA/raw/Expore MGD1k Dataset）
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import p2_config as C

EXPECT_SCORE = {0: 180, 1: 612, 2: 168, 3: 40}


def load_meiboscore(raw):
    """CSV（見出しなし：ファイル名、正解）と xlsx（6 回）を読む。両者が行ごとに一致することを確かめる。
    表の中で同じファイル名が 2 行ある画像（DMI_OS_LOWER_REFLECTED_IR_14933989：正解 1 と 2）は、
    2 つの画像（末尾 _001 の有無）のどちらの行か決められないので、両方とも meiboscore なしとする。
    返り値：stem で引ける表（score、rounds_complete、6 回）、あいまいな stem のリスト"""
    gm = Path(raw) / "Graded Meiboscore"
    csv = pd.read_csv(gm / "Images with Meiboscore.csv", header=None, names=["name", "score"])
    xl = pd.read_excel(gm / "6 Round Meiboscore by MGD Experts.xlsx")
    need = ["No", "name"] + C.ROUNDS + ["Ground Truth"]
    if list(xl.columns) != need:
        raise ValueError(f"xlsx の列が想定と違う: {list(xl.columns)}")
    if len(csv) != len(xl) or not (csv["name"].to_numpy() == xl["name"].to_numpy()).all()             or not (csv["score"].to_numpy() == xl["Ground Truth"].to_numpy()).all():
        raise ValueError("csv と xlsx の画像名か正解が行ごとに一致しない")
    xl["stem"] = xl["name"].map(lambda s: Path(s).stem)
    dup = sorted(xl.loc[xl["stem"].duplicated(), "stem"].unique())
    ambiguous = []
    for st in dup:
        ambiguous += [st, st + "_001"]
        print(f"注意：meiboscore の表で {st} が {int((xl['stem'] == st).sum())} 行ある → {st} と {st}_001 は meiboscore なしとする")
    xl = xl[~xl["stem"].isin(dup)].rename(columns={"Ground Truth": "score"})
    xl["rounds_complete"] = xl[C.ROUNDS].notna().all(axis=1)
    return xl[["stem", "score", "rounds_complete"] + C.ROUNDS].set_index("stem"), ambiguous


def mask_info(path):
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    mid = int(((a > 0) & (a < 255)).sum())
    return a.shape[1], a.shape[0], mid, int((a > 127).sum())


def main(raw):
    raw = Path(raw)
    gl = C.find_files(raw / "Meibomian Gland Labels")
    ey = C.find_files(raw / "Eyelid Lebels")
    img_dir = raw / "Original Images"
    im = C.find_files(img_dir) if img_dir.is_dir() else {}
    ms, ambiguous = load_meiboscore(raw)
    raw_scores = pd.read_csv(Path(raw) / "Graded Meiboscore" / "Images with Meiboscore.csv", header=None)[1]
    stems = sorted(set(gl) | set(ey) | set(im) | set(ms.index) | set(ambiguous))
    rows = []
    for st in stems:
        src = gl.get(st) or ey.get(st) or im.get(st)
        info = C.parse_name(src.name if src else st + ".png")
        r = dict(info, has_image=st in im, has_gland=st in gl, has_eyelid=st in ey, has_score=st in ms.index)
        if st in im:
            a = np.asarray(Image.open(im[st]))
            r.update(img_w=a.shape[1], img_h=a.shape[0], img_channels=1 if a.ndim == 2 else a.shape[2],
                     img_rgb_equal=bool(a.ndim == 2 or (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]))))
        if st in gl:
            r["gland_w"], r["gland_h"], r["gland_mid_values"], r["gland_px"] = mask_info(gl[st])
        if st in ey:
            r["eyelid_w"], r["eyelid_h"], r["eyelid_mid_values"], r["eyelid_px"] = mask_info(ey[st])
        if st in ms.index:
            r["meiboscore"] = int(ms.loc[st, "score"])
            r["rounds_complete"] = bool(ms.loc[st, "rounds_complete"])
        rows.append(r)
    df = pd.DataFrame(rows)
    C.RESULTS.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS / "data_inventory.csv", index=False)

    # 8 章 手順 2 の確認
    fail = []
    if len(df) != 1000:
        fail.append(f"画像名が {len(df)} 種類（1000 のはず）")
    for col, nm in (("has_image", "原画像"), ("has_gland", "腺マスク"), ("has_eyelid", "眼瞼マスク")):
        if not df[col].all():
            fail.append(f"{nm}: {int(df[col].sum())} 件（1000 件のはず）")
    if set(df.loc[~df["has_score"], "stem"]) != set(ambiguous):
        fail.append(f"meiboscore のない画像が想定と違う: {sorted(set(df.loc[~df['has_score'], 'stem']))}")
    for p in ("img", "gland", "eyelid"):
        if f"{p}_w" in df and not ((df[f"{p}_w"] == C.IMG_W) & (df[f"{p}_h"] == C.IMG_H)).all():
            fail.append(f"{p}: 1280×640 でないものがある")
    if "img_rgb_equal" in df and not df["img_rgb_equal"].all():
        fail.append("原画像に R=G=B でないものがある")
    nl = df["lid"].value_counts().to_dict()
    if nl != {"lower": 533, "upper": 467}:
        fail.append(f"上下眼瞼の枚数が 467／533 でない: {nl}")
    # 計画の「339 種類」は ..._14933989_001 の末尾 001 を別の番号と数えた値。本コードは 14933989 と同じグループにするので 338
    if df["group_id"].nunique() != 338:
        fail.append(f"グループ ID が 338 種類でない: {df['group_id'].nunique()}")
    sc = raw_scores.value_counts().to_dict()          # 表の 1,000 行で数える（2.1 の数字と同じ数え方）
    if sc != EXPECT_SCORE:
        fail.append(f"meiboscore の分布（csv の 1,000 行）が 2.1 と違う: {sc}")
    print(f"{len(df)} 件 → {C.RESULTS / 'data_inventory.csv'}")
    print(f"6 回すべて評価あり: {int(df['rounds_complete'].fillna(False).sum())} 件（計画では 941、あいまいな 2 枚を除く）")
    if fail:
        raise SystemExit("確認を満たさない:\n  " + "\n  ".join(fail))
    print("確認：すべて満たす")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.raw_dir())
