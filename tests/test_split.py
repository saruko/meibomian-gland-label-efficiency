"""テスト 1、2：分割と抽出（ディスク上の腺マスクのファイル名を使う）"""
import pytest

import p2_config as C
import p2_split as S

LABELS = C.PLAN2 / "Meibomian Gland Labels"


@pytest.fixture(scope="module")
def names():
    if not LABELS.is_dir():
        pytest.skip(f"{LABELS} がない")
    return [p.name for p in C.find_files(LABELS).values()]


@pytest.fixture(scope="module")
def splits(names):
    return S.make_split(names)


def test_groups_disjoint(splits):
    g = {sp: {v["group_id"] for v in splits.values() if v["split"] == sp} for sp in ("train", "val", "test")}
    assert not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"])
    # 338 グループ（_001 の付く 1 枚は元の番号と同じグループ）。計画の 68／34／237 は 339 として数えた値
    assert (len(g["test"]), len(g["val"]), len(g["train"])) == (68, 34, 236)
    assert splits["DMI_OS_LOWER_REFLECTED_IR_14933989_001"]["group_id"] == splits["DMI_OS_LOWER_REFLECTED_IR_14933989"]["group_id"]
    assert len(splits) == 1000


def test_split_independent_of_order(names, splits):
    assert S.make_split(names[::-1]) == splits


def test_subsets_nested_and_balanced(splits):
    sub = S.make_subsets(splits)
    train = {k for k, v in splits.items() if v["split"] == "train"}
    assert set(sub[C.FULL]["0"]) == train and list(sub[C.FULL]) == ["0"]
    for s in map(str, range(5)):
        prev = set()
        for n in C.NS:
            cur = sub[str(n)][s]
            assert len(cur) == n == len(set(cur)) and set(cur) <= train
            assert prev <= set(cur)
            prev = set(cur)
            up = sum(splits[k]["lid"] == "upper" for k in cur)
            assert abs(up - (n - up)) <= 1
    assert sub["10"]["0"] != sub["10"]["1"]
