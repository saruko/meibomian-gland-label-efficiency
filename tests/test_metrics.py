"""テスト 4：指標（手計算できる例、空マスクの扱い 5.1）"""
import numpy as np
import pytest

import p2_metrics as Mx


def m(*cells, shape=(4, 4)):
    a = np.zeros(shape, bool)
    for c in cells:
        a[c] = True
    return a


def test_dice_iou_by_hand():
    p = m((0, 0), (0, 1), (0, 2))
    g = m((0, 1), (0, 2), (0, 3), (1, 3))
    assert Mx.dice(p, g) == pytest.approx(2 * 2 / 7)
    assert Mx.iou(p, g) == pytest.approx(2 / 5)
    assert Mx.precision(p, g) == pytest.approx(2 / 3)
    assert Mx.recall(p, g) == pytest.approx(2 / 4)


def test_empty_rules():
    e, g = m(), m((1, 1))
    assert Mx.dice(e, e) == 1 and Mx.iou(e, e) == 1
    assert Mx.dice(e, g) == 0 and Mx.dice(g, e) == 0 and Mx.iou(e, g) == 0
    assert np.isnan(Mx.precision(e, g)) and np.isnan(Mx.recall(g, e))
    assert Mx.recall(e, g) == 0 and Mx.precision(g, e) == 0
    assert Mx.hd95(e, g) == 1431 and Mx.hd95(g, e) == 1431
    assert Mx.cldice(e, g) == 0 and Mx.cldice(g, e) == 0


def test_cldice_identical():
    pytest.importorskip("skimage", reason="scikit-image が未導入")
    g = np.zeros((20, 20), bool)
    g[5:8, 2:18] = True
    assert Mx.cldice(g, g) == pytest.approx(1.0)


def test_hd95_by_hand():
    pytest.importorskip("monai", reason="monai が未導入")
    a = np.zeros((20, 20), bool); a[5, 5] = True
    b = np.zeros((20, 20), bool); b[5, 8] = True
    assert Mx.hd95(a, b) == pytest.approx(3.0)
