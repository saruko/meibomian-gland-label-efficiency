"""
plan2 の共通設定（analysis_plan.md 2〜6 章）：パス、シード、定数、ファイル名の解析、画像の読み込み。
データは環境変数 PLAN2_DATA の下に置く（2.3）。未設定なら止める。
"""
import os
import re
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image

PLAN2 = Path(__file__).resolve().parents[1]
RESULTS = PLAN2 / "results"
FIGURES = PLAN2 / "figures"

SEED = 20261004                 # 分割とブートストラップ（2.4、6.1）。サブセットと学習は SEED + s
NS = [10, 25, 50, 100]
FULL = "full"                   # 全数の条件（s = 0 のみ）
CONDS = [(n, s) for n in NS for s in range(5)] + [(FULL, 0)]   # 21 条件
SPLIT_FRAC = (0.2, 0.1)         # test、val（グループ単位）
MARGIN_PX = 16                  # 眼瞼の外接矩形の余白（3.1）
LB_W, LB_H = 1024, 512          # letterbox（横×縦）
LB_DINOV2 = (1022, 504)         # DINOv2 の場合（3.5）
IMG_W, IMG_H = 1280, 640
DIAG = 1431                     # HD95 の空マスク時の値
EQ_MARGIN = 0.02                # 同等の幅（6.1）
N_BOOT = 2000
CUT_STEP = 0.005                # 区切り値の刻み（5.2）
M4_BACKBONE = "dinov2"          # 2026-10-15 決定（3.5、パイロットの記録）
ITERS = {"unet": 3000, "sam2": 3000, "dino": 6000}   # 3.6。パイロット（4 章）で決定、results/pilot_choice.csv
NNUNET_IDS = {c: 501 + i for i, c in enumerate(CONDS)}   # 501〜521
NNUNET_EYELID_ID = 530
ROUNDS = ["O1R1", "O1R2", "O1R3", "O2R1", "O2R2", "O2R3"]

# 末尾に _001 の付くファイルが 1 つある（DMI_OS_LOWER_REFLECTED_IR_14933989_001.png）。グループ ID はその前の番号
NAME_RE = re.compile(r"^DMI_(OD|OS)_(UPPER|LOWER)_REFLECTED_IR_(\d+)(?:_\d+)?\.(jpg|JPG|png)$")


def data_root():
    v = os.environ.get("PLAN2_DATA")
    if not v:
        raise RuntimeError("環境変数 PLAN2_DATA が未設定です（例：/path/to/plan2_data）。analysis_plan.md 2.3 を参照。")
    p = Path(v)
    if not p.is_dir():
        raise FileNotFoundError(f"PLAN2_DATA={p} が存在しません")
    return p


def raw_dir():
    return data_root() / "raw" / "Expore MGD1k Dataset"


def processed():
    return data_root() / "processed"


def preds_root(split):
    """予測マスクの置き場。test は preds/、val（パイロット）は preds_val/"""
    return data_root() / ("preds" if split == "test" else f"preds_{split}")


def parse_name(fname):
    """ファイル名 → dict(stem, eye, lid, group_id)。グループ ID は末尾の番号（2.2）"""
    m = NAME_RE.match(fname)
    if not m:
        raise ValueError(f"想定外のファイル名: {fname}")
    return dict(stem=Path(fname).stem, eye=m.group(1), lid=m.group(2).lower(), group_id=int(m.group(3)))


def find_files(folder):
    """フォルダ内の画像を {stem: Path} で返す。同じ stem が 2 つあれば止める"""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"フォルダがありません: {folder}")
    out = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in (".jpg", ".png"):
            if p.stem in out:
                raise ValueError(f"stem が重複: {p.name} と {out[p.stem].name}")
            out[p.stem] = p
    return out


def load_gray(path):
    """8 bit グレースケールで読む。3 チャンネルなら R=G=B を確認して 1 チャンネルにする"""
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3]
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
            raise ValueError(f"R=G=B でない: {path}")
        a = a[..., 0]
    if a.dtype != np.uint8:
        raise ValueError(f"8 bit でない: {path} ({a.dtype})")
    return a


def load_mask(path):
    """マスクを >127 で二値化（2.1）"""
    return load_gray(path) > 127


def save_mask(path, m):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m.astype(np.uint8) * 255).save(path)


def cond_name(n, s):
    return f"n{n}_s{s}"


def parse_n(v):
    return FULL if v == FULL else int(v)


def git_commit():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PLAN2, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git のコミットが取れません（train_log.csv に必要）: {r.stderr.strip()}")
    return r.stdout.strip()
