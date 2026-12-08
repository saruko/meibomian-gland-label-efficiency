"""
2.4 の分割と抽出。
- グループ ID をシード 20261004 で並べ替え、test 20%／val 10%／train 70%。
- train を上下眼瞼に分け、シード 20261004 + s でそれぞれ並べ替えて交互に並べ、先頭 N 枚を N 枚の条件とする。
出力：processed/splits.json、processed/subsets.json
"""
import json
import numpy as np

import p2_config as C


def make_split(fnames):
    """ファイル名のリスト → {stem: dict(split, group_id, lid, eye)}"""
    info = [C.parse_name(f) for f in fnames]
    groups = np.array(sorted({d["group_id"] for d in info}))
    perm = np.random.default_rng(C.SEED).permutation(len(groups))
    n_test = round(C.SPLIT_FRAC[0] * len(groups))
    n_val = round(C.SPLIT_FRAC[1] * len(groups))
    which = {}
    for i, gi in enumerate(perm):
        which[int(groups[gi])] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return {d["stem"]: dict(split=which[d["group_id"]], group_id=d["group_id"], lid=d["lid"], eye=d["eye"])
            for d in sorted(info, key=lambda d: d["stem"])}


def ordered_train(splits, s):
    """シード SEED + s で上下眼瞼をそれぞれ並べ替え、上・下を交互に並べた train の列"""
    rng = np.random.default_rng(C.SEED + s)
    lists = []
    for lid in ("upper", "lower"):
        names = sorted(k for k, v in splits.items() if v["split"] == "train" and v["lid"] == lid)
        lists.append([names[i] for i in rng.permutation(len(names))])
    up, lo = lists
    out = []
    for i in range(max(len(up), len(lo))):
        out += up[i:i + 1] + lo[i:i + 1]
    return out


def make_subsets(splits):
    sub = {str(n): {str(s): ordered_train(splits, s)[:n] for s in range(5)} for n in C.NS}
    sub[C.FULL] = {"0": sorted(k for k, v in splits.items() if v["split"] == "train")}
    return sub


def main():
    gl = C.find_files(C.raw_dir() / "Meibomian Gland Labels")
    splits = make_split([p.name for p in gl.values()])
    subsets = make_subsets(splits)
    out = C.processed()
    out.mkdir(parents=True, exist_ok=True)
    json.dump(splits, open(out / "splits.json", "w"), indent=1)
    json.dump(subsets, open(out / "subsets.json", "w"), indent=1)
    for sp in ("train", "val", "test"):
        v = [d for d in splits.values() if d["split"] == sp]
        print(f"{sp}: {len(v)} 枚, {len({d['group_id'] for d in v})} グループ")


if __name__ == "__main__":
    main()
