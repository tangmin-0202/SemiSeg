import torch

from model.Unet import Unet


def test_plain_unet_forward_returns_nine_class_logits():
    model = Unet(in_channels=1, num_classes=9, n_filters=4, normalization="batchnorm")
    images = torch.randn(2, 1, 32, 32)
    logits = model(images)
    assert logits.shape == (2, 9, 32, 32)
