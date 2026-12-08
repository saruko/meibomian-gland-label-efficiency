"""
手順 6（手元の分、7.4）：M2〜M4 を 21 条件で学習し、test を予測する。反復数は p2_config.ITERS（パイロットで決定）。
計画の固定後にだけ動く（analysis_plan.md の冒頭に「状態：**固定**」がなければ止まる）。
済んだ組（test の予測が全枚数そろっているもの）は飛ばすので、止めても再開できる。

使い方：python p2_main.py --models unet sam2 dino [--conds n10_s0 n10_s1 ...]
"""
import argparse
import json
import subprocess
import sys

import p2_config as C


def frozen():
    head = (C.PLAN2 / "analysis_plan.md").read_text(encoding="utf-8").splitlines()[:5]
    return any("状態：**固定**" in l for l in head)


def done(model, n, s, n_test):
    d = C.preds_root("test") / model / C.cond_name(n, s)
    return d.is_dir() and len(list(d.glob("*.png"))) == n_test


def sh(args):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=C.PLAN2 / "src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=["unet", "sam2", "dino"])
    ap.add_argument("--conds", nargs="*", help="例：n10_s0 nfull_s0。省略すると 21 条件すべて")
    a = ap.parse_args()
    if not frozen():
        raise SystemExit("analysis_plan.md が固定されていない（test を予測しないため止める）")
    C.git_commit()
    splits = json.load(open(C.processed() / "splits.json"))
    n_test = sum(v["split"] == "test" for v in splits.values())
    conds = [c for c in C.CONDS if a.conds is None or C.cond_name(*c) in a.conds]
    for model in a.models:
        for n, s in conds:
            if done(model, n, s, n_test):
                print(f"済み: {model} {C.cond_name(n, s)}")
                continue
            sh(["p2_train.py", "--model", model, "--n", n, "--seed", s, "--iters", C.ITERS[model]])
            sh(["p2_predict.py", "--split", "test", "--model", model, "--n", n, "--seed", s])


if __name__ == "__main__":
    main()
