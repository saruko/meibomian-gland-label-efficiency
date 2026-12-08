"""
3.2〜3.5：M2（U-Net）、M3（SAM2.1 Hiera-Base+ ＋ LoRA）、M4（DINOv3／DINOv2 ＋ LoRA ＋デコーダ）の構築。
LoRA は r=8、alpha=16、dropout 0.05、bias なし。入れた直後（B=0）の出力が元と一致することを構築時に確認する。
各モデルは forward(x) → ロジット（B,1,H,W）を返す。x は正規化済みの 3 チャンネル画像。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SAM2_ID = "facebook/sam2.1-hiera-base-plus"
DINO_IDS = {"dinov3": "facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov2": "facebook/dinov2-with-registers-base"}
# 層の名前は transformers 5.18 のクラス定義で確認した（tests/test_models.py が小さな設定で再確認する）
SAM2_LORA_RE = r".*vision_encoder\.backbone\.blocks\.\d+\.attn\.(qkv|proj)"
DINO_LORA_RE = r".*layer\.\d+\.attention\.(q_proj|k_proj|v_proj|o_proj)"
DINO_LAYERS = (3, 6, 9, 12)


def lora_config(target_re):
    from peft import LoraConfig
    return LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", target_modules=target_re)


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def add_lora(model, target_re, n_expected, probe):
    """model に LoRA を入れる。一致した層の数と、入れた直後の出力が元と一致することを確かめる"""
    import re
    from peft import inject_adapter_in_model
    hits = [n for n, _ in model.named_modules() if re.fullmatch(target_re, n)]
    if len(hits) != n_expected:
        raise RuntimeError(f"LoRA の対象が {len(hits)} 層（想定 {n_expected}）。named_modules() を確認すること: {hits[:4]}")
    model.eval()
    with torch.no_grad():
        before = probe(model)
    for p in model.parameters():
        p.requires_grad_(False)
    model = inject_adapter_in_model(lora_config(target_re), model)
    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    if n_lora != n_expected:
        raise RuntimeError(f"LoRA が {n_lora} 層に入った（想定 {n_expected}）")
    with torch.no_grad():
        after = probe(model)
    if not torch.allclose(before, after, atol=1e-5, rtol=1e-4):
        raise RuntimeError(f"LoRA を入れた直後の出力が元と違う（最大差 {(before - after).abs().max():.3g}）")
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
    return model


def image_stats(model_id):
    """事前学習の平均・標準偏差（3.6）を画像処理の設定から読む"""
    from transformers import AutoImageProcessor
    ip = AutoImageProcessor.from_pretrained(model_id)
    return list(ip.image_mean), list(ip.image_std)


# ---------- M2 ----------
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
        self.mean, self.std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet
        self.size = (1024, 512)

    def forward(self, x):
        return self.net(x)


# ---------- M3 ----------
class SAM2LoRA(nn.Module):
    """入力は 1024×1024（letterbox 1024×512 を左上に置く）。指示は有効範囲の枠 1 つ。出力は 1024×1024 に拡大したロジット"""

    def __init__(self, base=None):
        super().__init__()
        from transformers import Sam2Model
        m = base if base is not None else Sam2Model.from_pretrained(SAM2_ID)
        n_blocks = sum(1 for n, _ in m.named_modules() if n.endswith("attn.qkv"))
        side = m.config.prompt_encoder_config.image_size   # 1024
        g = torch.Generator().manual_seed(0)
        x0 = torch.randn(1, 3, side, side, generator=g)
        b0 = torch.tensor([[0.0, 0.0, side - 1.0, side / 2 - 1.0]])
        self.m = add_lora(m, SAM2_LORA_RE, 2 * n_blocks, lambda mm: self._run(mm, x0, b0))
        for p in self.m.mask_decoder.parameters():     # マスクデコーダは全層、プロンプトエンコーダは固定
            p.requires_grad_(True)
        self.side = side
        self.mean, self.std = (None, None) if base is not None else image_stats(SAM2_ID)
        self.size = (1024, 512)

    @staticmethod
    def _run(m, x, boxes):
        out = m(pixel_values=x, input_boxes=boxes[:, None, :], multimask_output=False)
        return out.pred_masks[:, 0]                    # (B,1,256,256) 低解像度のロジット

    def forward(self, x, boxes):
        lo = self._run(self.m, x, boxes)
        return F.interpolate(lo.float(), size=(self.side, self.side), mode="bilinear", align_corners=False)


# ---------- M4 ----------
def conv_gn(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                         nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


class DinoSeg(nn.Module):
    """第 3、6、9、12 ブロックのパッチ特徴 → 1×1 で 256ch ×4 を結合 → 3×3 で 256 → (2 倍・3×3・GN・GELU)×4 → 1×1 で 1ch"""

    def __init__(self, backbone="dinov3", base=None):
        super().__init__()
        from transformers import AutoModel
        bb = base if base is not None else AutoModel.from_pretrained(DINO_IDS[backbone])
        cfg = bb.config
        if cfg.num_hidden_layers < max(DINO_LAYERS) and base is None:
            raise RuntimeError(f"ブロック数が {cfg.num_hidden_layers}")
        self.layers = [min(l, cfg.num_hidden_layers) for l in DINO_LAYERS]
        self.patch = cfg.patch_size
        self.n_prefix = 1 + cfg.num_register_tokens
        self.size = (1024, 512) if backbone == "dinov3" else (1022, 504)
        if self.size[0] % self.patch or self.size[1] % self.patch:
            raise RuntimeError(f"入力 {self.size} がパッチ {self.patch} の倍数でない")
        g = torch.Generator().manual_seed(0)
        x0 = torch.randn(1, 3, 4 * self.patch, 8 * self.patch, generator=g)
        self.bb = add_lora(bb, DINO_LORA_RE, 4 * cfg.num_hidden_layers, lambda m: self._feats(m, x0)[-1])
        d = cfg.hidden_size
        self.lat = nn.ModuleList(nn.Conv2d(d, 256, 1) for _ in DINO_LAYERS)
        self.fuse = nn.Conv2d(4 * 256, 256, 3, padding=1)
        ch = [256, 256, 128, 64, 32]
        self.up = nn.Sequential(*[conv_gn(ch[i], ch[i + 1]) for i in range(4)])
        self.head = nn.Conv2d(32, 1, 1)
        self.mean, self.std = (None, None) if base is not None else image_stats(DINO_IDS[backbone])

    def _feats(self, m, x):
        hs = m(pixel_values=x, output_hidden_states=True).hidden_states   # hs[0] は埋め込み
        h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
        out = []
        for l in self.layers:
            t = hs[l][:, self.n_prefix:]
            if t.shape[1] != h * w:
                raise RuntimeError(f"パッチ数 {t.shape[1]} が {h}×{w} と合わない（CLS／レジスタの数を確認）")
            out.append(t.transpose(1, 2).reshape(x.shape[0], -1, h, w))
        return out

    def forward(self, x):
        f = torch.cat([c(t) for c, t in zip(self.lat, self._feats(self.bb, x))], 1)
        y = self.head(self.up(self.fuse(f)))
        return F.interpolate(y.float(), size=x.shape[2:], mode="bilinear", align_corners=False)


def build(name):
    if name == "unet":
        return UNet()
    if name == "sam2":
        return SAM2LoRA()
    if name == "dino":
        import p2_config as C
        return DinoSeg(C.M4_BACKBONE)
    raise ValueError(name)
