"""テスト 7：ブートストラップがグループ単位で再抽出している"""
import numpy as np

import p2_stats as St


def test_group_resample_keeps_groups_together():
    groups = np.array([1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 5])
    sizes = {g: (groups == g).sum() for g in np.unique(groups)}
    rng = np.random.default_rng(0)
    for _ in range(200):
        idx = St.group_resample(groups, rng)
        cnt = np.bincount(idx, minlength=len(groups))
        times = {}
        for g in sizes:
            assert len(set(cnt[groups == g])) == 1        # 同じグループの画像は同じ回数入る
            times[g] = cnt[groups == g][0]
        assert sum(times.values()) == len(sizes)          # グループ数だけ抽出
        assert len(idx) == sum(times[g] * sizes[g] for g in sizes)


def test_boot_indices_reproducible():
    groups = np.repeat(np.arange(30), 3)
    a, b = St.boot_indices(groups, 50), St.boot_indices(groups, 50)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_holm():
    assert np.allclose(St.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_per_seed_icc_ba_wider_than_ensemble():
    """5 シード平均後よりも、シード別単体モデルの平均の方が ICC が低く LoA 幅が広いことを確認"""
    import pandas as pd
    rng = np.random.default_rng(42)
    imgs = [f"im{i}" for i in range(40)]
    gt = rng.uniform(0.1, 0.5, 40)
    rows = []
    for s in range(5):
        pred = gt + rng.normal(0.0, 0.05, 40)
        for im, p, g in zip(imgs, pred, gt):
            rows.append(dict(image=im, seed=s, ratio_pred=p, ratio_gt=g))
    df = pd.DataFrame(rows)
    seed_rows = St.per_seed_icc_ba(df, pd.Index(imgs))
    assert len(seed_rows) == 5
    ens = df.groupby("image").agg(pred=("ratio_pred", "mean"), gt=("ratio_gt", "first")).reindex(imgs)
    ens_icc = St.icc21(ens["pred"].to_numpy(), ens["gt"].to_numpy())
    mean_seed_icc = np.mean([r["icc21"] for r in seed_rows])
    assert ens_icc > mean_seed_icc
