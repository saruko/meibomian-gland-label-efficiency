"""
3.1 の入力の準備と 3.3 の nnU-Net 形式への書き出し。
- 眼瞼マスク（>127）の外接矩形を 16 画素広げて切り出す（主解析は正解の眼瞼マスク）。
- 1024×512 への letterbox（左上に置き、余白は 0）と逆変換は関数として持ち、学習・推論時に使う
  （M4 が DINOv2 の場合は 1022×504 になるため、変換後の画像は保存しない）。
出力：processed/crops/{img,gland,eyelid}/、processed/crops/boxes.json、nnunet/raw/Dataset5xx_*/、nnunet/inputs/

使い方：
  python p2_prepare.py            切り出し（全画像）＋ nnU-Net 501〜521、530
  python p2_prepare.py --autolid  6.4 の感度分析：preds/eyelid/ の自動眼瞼マスクで test を切り出す
"""
import argparse
import json
import numpy as np
from PIL import Image

import p2_config as C


def crop_box(lid, margin=C.MARGIN_PX):
    """眼瞼マスクの外接矩形を margin 画素広げ、画像の範囲で切る → (y0, y1, x0, x1)（y1、x1 は含まない）"""
    ys, xs = np.nonzero(lid)
    if len(ys) == 0:
        raise ValueError("眼瞼マスクが空")
    h, w = lid.shape
    return (max(int(ys.min()) - margin, 0), min(int(ys.max()) + 1 + margin, h),
            max(int(xs.min()) - margin, 0), min(int(xs.max()) + 1 + margin, w))


def _resize(a, size_wh):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, dtype=np.float32)).resize(size_wh, Image.BILINEAR))


def letterbox(a, size=(C.LB_W, C.LB_H)):
    """縦横比を保って size（横×縦）に収め、左上に置いて余白を 0 で埋める（双線形）。返り値：(配列 float32, (縦, 横) の有効範囲)"""
    W, H = size
    h, w = a.shape[:2]
    sc = min(W / w, H / h)
    wn, hn = min(round(w * sc), W), min(round(h * sc), H)
    out = np.zeros((H, W), np.float32)
    out[:hn, :wn] = _resize(a, (wn, hn))
    return out, (hn, wn)


def unletterbox(p, valid, shape):
    """letterbox 上の確率 → 有効範囲を切り出し、切り出しの大きさ shape（縦, 横）に双線形で戻す"""
    hn, wn = valid
    return _resize(p[:hn, :wn], (shape[1], shape[0]))


def paste(p, box, shape=(C.IMG_H, C.IMG_W)):
    """切り出し上の確率を全画像に貼り戻す。外は 0（背景）"""
    y0, y1, x0, x1 = box
    if p.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"大きさが box と合わない: {p.shape} vs {box}")
    out = np.zeros(shape, np.float32)
    out[y0:y1, x0:x1] = p
    return out


def binarize(p):
    return p >= 0.5


def make_crops(stems, lid_files, out):
    """stems の画像・腺マスク・眼瞼マスクを lid_files の眼瞼マスクで切り出して out に保存"""
    raw = C.raw_dir()
    im = C.find_files(raw / "Original Images")
    gl = C.find_files(raw / "Meibomian Gland Labels")
    ey = C.find_files(raw / "Eyelid Lebels")
    boxes = {}
    for st in stems:
        for d, nm in ((im, "原画像"), (gl, "腺マスク"), (ey, "眼瞼マスク"), (lid_files, "切り出し用の眼瞼マスク")):
            if st not in d:
                raise FileNotFoundError(f"{nm}がない: {st}")
        img = C.load_gray(im[st])
        if img.shape != (C.IMG_H, C.IMG_W):
            raise ValueError(f"大きさが 1280×640 でない: {st} {img.shape}")
        b = crop_box(C.load_mask(lid_files[st]))
        y0, y1, x0, x1 = b
        boxes[st] = list(b)
        for sub, a in (("img", img), ("gland", C.load_mask(gl[st])), ("eyelid", C.load_mask(ey[st]))):
            (out / sub).mkdir(parents=True, exist_ok=True)
            c = a[y0:y1, x0:x1]
            Image.fromarray(c if sub == "img" else c.astype(np.uint8) * 255).save(out / sub / f"{st}.png")
    json.dump(boxes, open(out / "boxes.json", "w"), indent=1)


def load_crop(crops, st):
    """切り出し画像（uint8）、腺マスク（bool）、box を返す"""
    boxes = json.load(open(crops / "boxes.json"))
    if st not in boxes:
        raise KeyError(f"{crops} に {st} の切り出しがない（p2_prepare.py を先に実行）")
    return C.load_gray(crops / "img" / f"{st}.png"), C.load_mask(crops / "gland" / f"{st}.png"), tuple(boxes[st])


def nnunet_dataset(did, name, cases, img_fn, lab_fn):
    d = C.data_root() / "nnunet" / "raw" / f"Dataset{did}_{name}"
    (d / "imagesTr").mkdir(parents=True, exist_ok=True)
    (d / "labelsTr").mkdir(parents=True, exist_ok=True)
    for st in cases:
        Image.fromarray(img_fn(st)).save(d / "imagesTr" / f"{st}_0000.png")
        Image.fromarray(lab_fn(st).astype(np.uint8)).save(d / "labelsTr" / f"{st}.png")   # 画素値 0／1
    json.dump({"channel_names": {"0": "IR"}, "labels": {"background": 0, "gland" if did != C.NNUNET_EYELID_ID else "eyelid": 1},
               "numTraining": len(cases), "file_ending": ".png"}, open(d / "dataset.json", "w"), indent=1)


def nnunet_inputs(tag, stems, img_fn):
    d = C.data_root() / "nnunet" / "inputs" / tag
    d.mkdir(parents=True, exist_ok=True)
    for st in stems:
        Image.fromarray(img_fn(st)).save(d / f"{st}_0000.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autolid", action="store_true")
    a = ap.parse_args()
    P = C.processed()
    splits = json.load(open(P / "splits.json"))
    by = {sp: sorted(k for k, v in splits.items() if v["split"] == sp) for sp in ("train", "val", "test")}
    if a.autolid:
        lid = C.find_files(C.data_root() / "preds" / "eyelid")
        make_crops(by["test"], lid, P / "crops_autolid")
        nnunet_inputs("crops_autolid_test", by["test"], lambda st: C.load_gray(P / "crops_autolid" / "img" / f"{st}.png"))
        return
    make_crops(sorted(splits), C.find_files(C.raw_dir() / "Eyelid Lebels"), P / "crops")
    crop_img = lambda st: C.load_gray(P / "crops" / "img" / f"{st}.png")
    crop_lab = lambda st: C.load_mask(P / "crops" / "gland" / f"{st}.png")
    subsets = json.load(open(P / "subsets.json"))
    for (n, s), did in C.NNUNET_IDS.items():
        nnunet_dataset(did, f"MGD1K_{C.cond_name(n, s)}", subsets[str(n)][str(s)], crop_img, crop_lab)
    for sp in ("val", "test"):
        nnunet_inputs(f"crops_{sp}", by[sp], crop_img)
    # 6.4：眼瞼用 nnU-Net（ID 530、切り出しなしの全画像）
    raw = C.raw_dir()
    im, ey = C.find_files(raw / "Original Images"), C.find_files(raw / "Eyelid Lebels")
    nnunet_dataset(C.NNUNET_EYELID_ID, "MGD1K_eyelid", by["train"], lambda st: C.load_gray(im[st]), lambda st: C.load_mask(ey[st]))
    nnunet_inputs("full_test", by["test"], lambda st: C.load_gray(im[st]))


if __name__ == "__main__":
    main()
