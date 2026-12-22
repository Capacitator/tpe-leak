import pytest

torch = pytest.importorskip("torch")

from tpeleak.models import SmallCNN, TinyUNet  # noqa: E402


def test_classifier_shape_and_size():
    model = SmallCNN(62).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 3, 64, 64)).shape == (2, 62)
    # README says ~80k
    assert 75_000 < sum(p.numel() for p in model.parameters()) < 85_000


def test_inverter_output_is_image_sized():
    model = TinyUNet().eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 3, 64, 64)
