"""Grad-CAM with forward and backward hooks, for ResNet, DenseNet and GoogLeNet."""

import torch
import torch.nn.functional as F
from torchvision import models


def get_target_layer(model):
    if isinstance(model, models.ResNet):
        return model.layer4[-1]
    if isinstance(model, models.DenseNet):
        return model.features.denseblock4
    if isinstance(model, models.GoogLeNet):
        return model.inception5b
    raise ValueError("Unsupported model for Grad-CAM")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations, self.gradients = None, None
        self.handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx=None):
        x = x.clone().to(next(self.model.parameters()).device).requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(dim=1)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        class_idx = torch.as_tensor(class_idx, device=x.device).view(-1)

        logits.gather(1, class_idx.view(-1, 1)).sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        c_min = cam.amin(dim=(1, 2), keepdim=True)
        c_max = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - c_min) / (c_max - c_min + 1e-8)

        conf = probs.gather(1, class_idx.view(-1, 1)).squeeze(1)
        self.model.zero_grad(set_to_none=True)
        return cam.cpu().numpy(), class_idx.cpu().numpy(), conf.detach().cpu().numpy()

    def remove(self):
        for h in self.handles:
            h.remove()
