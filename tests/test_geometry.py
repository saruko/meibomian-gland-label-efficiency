"""テスト 3：切り出し → 1024×512 → 逆変換 → 貼り戻しで、正解マスクの Dice が 0.99 以上に戻る（ディスク上の正解マスク）"""
import numpy as np
import pytest

import p2_config as C
import p2_metrics as Mx
import p2_prepare as P

GL, EY = C.PLAN2 / "Meibomian Gland Labels", C.PLAN2 / "Eyelid Lebels"


@pytest.mark.parametrize("size", [(C.LB_W, C.LB_H), C.LB_DINOV2])
def test_roundtrip(size):
    if not (GL.is_dir() and EY.is_dir()):
        pytest.skip("正解マスクのフォルダがない")
    gl, ey = C.find_files(GL), C.find_files(EY)
    stems = sorted(gl)[::50]           # 20 枚
    assert {C.parse_name(gl[s].name)["lid"] for s in stems} == {"upper", "lower"}
    for st in stems:
        g, lid = C.load_mask(gl[st]), C.load_mask(ey[st])
        y0, y1, x0, x1 = box = P.crop_box(lid)
        inside = np.zeros(g.shape, bool)
        inside[y0:y1, x0:x1] = True
        lb, valid = P.letterbox(g[y0:y1, x0:x1].astype(np.float32), size)
        assert lb.shape == (size[1], size[0])
        assert lb[valid[0]:].sum() == 0 and lb[:, valid[1]:].sum() == 0     # 余白は 0
        back = P.binarize(P.paste(P.unletterbox(lb, valid, (y1 - y0, x1 - x0)), box))
        assert Mx.dice(back, g & inside) >= 0.99, st


def test_crop_box_margin():
    m = np.zeros((640, 1280), bool)
    m[100:200, 5:900] = True
    assert P.crop_box(m) == (84, 216, 0, 916)
    with pytest.raises(ValueError):
        P.crop_box(np.zeros((4, 4), bool))
