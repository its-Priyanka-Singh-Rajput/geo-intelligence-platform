import torch

from src.geoint.model import SmallUNet


def test_unet_output_shape_matches_input_spatial_size():
    model = SmallUNet(in_channels=6, base=8)
    x = torch.randn(2, 6, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)


def test_unet_handles_odd_batch_of_one():
    model = SmallUNet(in_channels=6, base=8)
    x = torch.randn(1, 6, 32, 32)
    out = model(x)
    assert out.shape == (1, 1, 32, 32)


def test_unet_output_is_finite():
    model = SmallUNet(in_channels=6, base=8)
    x = torch.randn(1, 6, 32, 32)
    out = model(x)
    assert torch.isfinite(out).all()


def test_unet_gradients_flow_to_first_layer():
    model = SmallUNet(in_channels=6, base=8)
    x = torch.randn(1, 6, 32, 32, requires_grad=False)
    target = torch.randint(0, 2, (1, 1, 32, 32)).float()
    out = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target)
    loss.backward()
    first_conv = model.enc1[0]
    assert first_conv.weight.grad is not None
    assert torch.isfinite(first_conv.weight.grad).all()
    assert first_conv.weight.grad.abs().sum().item() > 0
