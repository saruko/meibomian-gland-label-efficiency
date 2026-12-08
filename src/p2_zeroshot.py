"""
3.7：学習なしの Z1（SAM ViT-B）、Z2（MedSAM ViT-B）、Z3（SAM2.1 Base+）。指示は M3 と同じ枠 1 つ（有効範囲全体）。
出力：preds/{z1,z2,z3}/（val は preds_val/）{画像名}.png

使い方：python p2_zeroshot.py --split {val,test}
"""
import argparse
import json
import torch
import torch.nn.functional as F

import p2_config as C
import p2_prepare as P
import p2_models as M
import p2_train as T

ZS = {"z1": "facebook/sam-vit-base", "z2": "wanglab/medsam-vit-base", "z3": M.SAM2_ID}   # z2 の ID は着手時に確認（3.2）


class ZeroShot(torch.nn.Module):
    """SAM2LoRA と同じ入力（1024×1024 の左上に letterbox、枠 1 つ）で、学習なしのモデルを動かす"""

    def __init__(self, model_id):
        super().__init__()
        from transformers import SamModel, Sam2Model
        self.m = (Sam2Model if model_id == M.SAM2_ID else SamModel).from_pretrained(model_id).eval()
        self.side = 1024
        self.size = (1024, 512)
        self.mean, self.std = M.image_stats(model_id)

    def forward(self, x, boxes):
        out = self.m(pixel_values=x, input_boxes=boxes[:, None, :], multimask_output=False)
        return F.interpolate(out.pred_masks[:, 0].float(), size=(self.side, self.side), mode="bilinear", align_corners=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が使えない")
    # T.canvas と T.run は SAM2LoRA を前提に 1024×1024 の配置と枠を作るので、ここでは同じ形を手で作る
    splits = json.load(open(C.processed() / "splits.json"))
    stems = sorted(k for k, v in splits.items() if v["split"] == a.split)
    for z, mid in ZS.items():
        net = ZeroShot(mid).to("cuda")
        out = C.preds_root(a.split) / z
        for st in stems:
            img, _, box = P.load_crop(C.processed() / "crops", st)
            lb, (hn, wn) = P.letterbox(img, net.size)
            x = torch.zeros(1024, 1024)
            x[:lb.shape[0], :lb.shape[1]] = torch.from_numpy(lb)
            xin = T.normalize(x.numpy(), net)[None].cuda()
            boxes = torch.tensor([[0.0, 0.0, float(wn), float(hn)]], device="cuda")
            with torch.no_grad():
                prob = torch.sigmoid(net(xin, boxes))[0, 0].cpu().numpy()
            C.save_mask(out / f"{st}.png", P.binarize(P.paste(P.unletterbox(prob, (hn, wn), img.shape), box)))
        print(f"{z}: {len(stems)} 枚 → {out}")
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
