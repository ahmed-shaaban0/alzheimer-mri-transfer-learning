import numpy as np
import pytest
import torch
import torch.nn as nn
from torchvision import models

from src.gradcam import GradCAM, get_target_layer


@pytest.mark.parametrize("build", [models.resnet50, models.densenet121])
def test_heatmap_shape_and_range(build):
    m = build(weights=None, num_classes=4).eval()
    cam = GradCAM(m, get_target_layer(m))
    heat, pred, conf = cam(torch.randn(2, 3, 96, 96))
    cam.remove()
    assert heat.shape == (2, 96, 96)
    assert heat.min() >= 0 and heat.max() <= 1 + 1e-6
    assert pred.shape == conf.shape == (2,)


def test_heatmap_points_at_the_evidence():
    """A hand-made network whose class score is the mean of one channel: the map must follow the bright square."""
    conv = nn.Conv2d(1, 1, 1, bias=False)
    nn.init.ones_(conv.weight)
    net = nn.Sequential(conv, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1, 2, bias=False))
    net[3].weight.data = torch.tensor([[1.0], [-1.0]])
    x = torch.zeros(1, 1, 16, 16)
    x[..., 2:6, 9:13] = 1
    heat, pred, _ = GradCAM(net, conv)(x)
    assert pred[0] == 0
    np.testing.assert_allclose(heat[0], x[0, 0].numpy(), atol=1e-5)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        get_target_layer(nn.Linear(2, 2))
