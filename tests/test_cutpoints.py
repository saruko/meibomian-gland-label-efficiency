"""テスト 6：区切り値の探索が人工データで既知の区切り値を復元する"""
import numpy as np
import pytest

import p2_clinical as K


def test_recover_known_cutpoints():
    rng = np.random.default_rng(0)
    r = rng.uniform(0.0, 0.6, 2000)
    true = (0.155, 0.27, 0.42)
    y = K.score(r, true)
    assert set(y) == {0, 1, 2, 3}
    cuts, k = K.find_cutpoints(r, y)
    assert k == pytest.approx(1.0)
    assert np.allclose(cuts, true, atol=0.005 + 1e-9)


def test_closed_form_matches_kappa():
    rng = np.random.default_rng(1)
    r = rng.uniform(0, 0.5, 300)
    y = np.clip(K.score(r, (0.1, 0.2, 0.3)) + rng.integers(-1, 2, 300), 0, 3)
    cuts, k = K.find_cutpoints(r, y)
    assert k == pytest.approx(K.kappa(K.score(r, cuts), y, "quadratic"))
    for c in [(0.1, 0.2, 0.3), (0.05, 0.25, 0.4)]:      # 探索の最大は任意の組以上
        assert k >= K.kappa(K.score(r, c), y, "quadratic") - 1e-12


def test_kappa_by_hand():
    assert K.kappa([0, 1, 2, 3], [0, 1, 2, 3], "quadratic") == pytest.approx(1.0)
    sk = pytest.importorskip("sklearn.metrics", reason="scikit-learn が未導入")
    a, b = [0, 1, 1, 2, 3, 3, 0, 2], [0, 2, 1, 2, 3, 1, 1, 2]
    for w in ("quadratic", "linear"):
        assert K.kappa(a, b, w) == pytest.approx(sk.cohen_kappa_score(a, b, weights=w, labels=[0, 1, 2, 3]))


def test_autolid_keeps_gt_lid_for_ratio_gt():
    """--autolid でも ratio_gt の分母は常に正解眼瞼（gt_lid）を使うことを検証"""
    gt_lid = np.zeros((10, 10), dtype=bool)
    gt_lid[:5, :] = True        # 50 px
    pred_lid = np.zeros((10, 10), dtype=bool)
    pred_lid[:10, :] = True     # 100 px（過大予測）
    gland = np.zeros((10, 10), dtype=bool)
    gland[:5, :5] = True        # 25 px
    rp, rg = K.compute_pair_ratios(gland, gland, pred_lid, gt_lid)
    assert rg == pytest.approx(25 / 50)
    assert rp == pytest.approx(25 / 100)


def test_fit_subset_cutpoints_with_fallback():
    import pandas as pd
    stems = [f"img{i}" for i in range(12)]
    # upper は 4 クラスそろうが、lower は単一クラスしかない設定 → lower で上下統合フォールバックが動く
    splits = {s: {"lid": "upper" if i < 8 else "lower"} for i, s in enumerate(stems)}
    ratios = {s: (i % 4) * 0.15 + 0.05 for i, s in enumerate(stems)}
    scores = [3 - (i % 4) if i < 8 else 2 for i in range(12)]
    ms = pd.DataFrame({"score": scores}, index=stems)
    cuts, pooled = K.fit_subset_cutpoints(stems, splits, ratios, ms)
    assert pooled is True
    assert set(cuts.keys()) == {"upper", "lower"}
    assert len(cuts["upper"]) == 3 and len(cuts["lower"]) == 3
