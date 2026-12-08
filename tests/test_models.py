"""テスト 5：LoRA を入れた直後の M3・M4 の出力が元と一致し、本体の元の重みに勾配が流れない。
重みはダウンロードしない。transformers のクラスを小さな設定・乱数の重みで作り、層の名前と LoRA の挙動だけを確認する
（実際の重みでの一致の確認は、構築時に p2_models.add_lora が毎回行う）。"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft", reason="peft が未導入")
transformers = pytest.importorskip("transformers", reason="transformers が未導入")

import p2_models as M


def _check_grads(net, out):
    out.float().sum().backward()
    for n, p in net.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, n
    assert any(p.grad is not None for n, p in net.named_parameters() if "lora_B" in n)


def test_sam2_lora():
    if not hasattr(transformers, "Sam2Model"):
        pytest.skip("transformers に Sam2Model がない")
    torch.manual_seed(0)
    base = transformers.Sam2Model(transformers.Sam2Config()).eval()
    n_blocks = sum(1 for n, _ in base.named_modules() if n.endswith("attn.qkv"))
    net = M.SAM2LoRA(base)                 # 構築時に「B=0 で出力が一致」を確認する（違えば RuntimeError）
    names = [n for n, _ in net.named_modules() if n.endswith("lora_A")]
    assert len(names) == 2 * n_blocks and all("vision_encoder" in n for n in names)
    tr = [n for n, p in net.named_parameters() if p.requires_grad]
    assert all("lora_" in n or ".mask_decoder." in n for n in tr)
    assert not any("prompt_encoder" in n for n in tr)
    x = torch.randn(1, 3, net.side, net.side)
    out = net(x, torch.tensor([[0.0, 0.0, 1024.0, 512.0]]))
    assert out.shape == (1, 1, net.side, net.side)
    _check_grads(net, out)


def test_add_lora_rejects_wrong_targets():
    base = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(RuntimeError):
        M.add_lora(base, M.SAM2_LORA_RE, 2, lambda m: m(torch.ones(1, 4)))


@pytest.mark.parametrize("kind", ["dinov3", "dinov2"])
def test_dino_lora(kind):
    small = dict(num_hidden_layers=12, hidden_size=64, num_attention_heads=2, intermediate_size=128)
    if kind == "dinov3":
        if not hasattr(transformers, "DINOv3ViTModel"):
            pytest.skip("transformers に DINOv3ViTModel がない")
        base = transformers.DINOv3ViTModel(transformers.DINOv3ViTConfig(num_register_tokens=4, **small))
    else:
        base = transformers.Dinov2WithRegistersModel(transformers.Dinov2WithRegistersConfig(image_size=56, patch_size=14, **small))
    torch.manual_seed(0)
    net = M.DinoSeg(kind, base)
    assert sum(1 for n, _ in net.named_modules() if n.endswith("lora_A")) == 4 * 12
    assert all("lora_" in n for n, p in net.named_parameters() if p.requires_grad and n.startswith("bb."))
    x = torch.randn(1, 3, 4 * net.patch, 8 * net.patch)
    out = net(x)
    assert out.shape == (1, 1, *x.shape[2:])
    _check_grads(net, out)
