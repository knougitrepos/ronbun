"""Inference bindings for the pinned FaceX-Zoo 106-point PFLD checkpoint.

The serialized model already contains its layers and parameters. These bindings
implement its forward methods without importing FaceX-Zoo's Python packages.
The forward equations follow its Apache-2.0 mobilev3_pfld.py.
"""

import hashlib
from io import BytesIO
from pathlib import Path
import pickle
import warnings
from collections import OrderedDict

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_CHECKPOINT = Path(
    "F:/FaceX-Zoo/face_sdk/models/face_alignment/face_alignment_1.0/face_landmark_pfld.pkl"
)
CHECKPOINT_SHA256 = "5cb8410672e89ab87047114ba2dd4491d0ef82c412d4952d66d7f98e23c578f7"
LANDMARK_INDICES = (104, 105, 54, 84, 90)


class Hswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3.0, inplace=self.inplace) / 6.0


class Hsigmoid(nn.Module):
    def forward(self, x):
        return F.relu6(x + 3.0, inplace=self.inplace) / 6.0


class SEModule(nn.Module):
    def forward(self, x):
        batch, channels = x.shape[:2]
        pooled = self.avg_pool(x).view(batch, channels)
        return x * self.fc(pooled).view(batch, channels, 1, 1)


class MobileBottleneck(nn.Module):
    def forward(self, x):
        projected = self.conv(x)
        return x + projected if self.use_res_connect else projected


class PFLDInference(nn.Module):
    def forward(self, x):
        x = self.conv_bn2(self.conv_bn1(x))
        x = self.block3_2(self.conv3_1(x))
        x = self.block3_4(self.block3_3(x))
        early = self.block3_5(x)
        x = self.conv5_1(self.conv4_1(early))
        x = self.block5_3(self.block5_2(x))
        x = self.conv6_1(self.block5_4(x))
        first = self.avg_pool1(x).flatten(1)
        x = self.conv7(x)
        second = self.avg_pool2(x).flatten(1)
        third = self.conv8(x).flatten(1)
        return early, self.fc(torch.cat((first, second, third), dim=1))


def _legacy_backend():
    # Modern torch layers never consult the serialized THNN backend attribute.
    return None


class _CheckpointUnpickler(pickle.Unpickler):
    # This legacy file also stores persistent module references. Allow only
    # the symbols used by the exact checkpoint pinned below.
    allowed = {(cls.__module__, cls.__name__): cls for cls in (
        OrderedDict, nn.Sequential, nn.Conv2d, nn.BatchNorm2d, nn.ReLU,
        nn.Linear, nn.AvgPool2d, nn.AdaptiveAvgPool2d,
        torch._utils._rebuild_parameter, torch._utils._rebuild_tensor_v2,
    )}
    allowed.update({("models.network_def.mobilev3_pfld", cls.__name__): cls for cls in (
        Hswish, Hsigmoid, SEModule, MobileBottleneck, PFLDInference, nn.Identity,
    )})
    allowed[("torch.nn.backends.thnn", "_get_thnn_function_backend")] = _legacy_backend

    def find_class(self, module, name):
        try:
            return self.allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unexpected PFLD pickle symbol: {module}.{name}") from None


class _CheckpointPickle:
    Unpickler = _CheckpointUnpickler

    @staticmethod
    def load(file, **kwargs):
        return _CheckpointUnpickler(file, **kwargs).load()


def load_pfld(checkpoint: Path, device: str) -> PFLDInference:
    data = checkpoint.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected PFLD checkpoint SHA-256: {checkpoint}")
    with warnings.catch_warnings():
        # Local forward bindings intentionally replace the original class sources.
        warnings.filterwarnings("ignore", category=torch.serialization.SourceChangeWarning)
        model = torch.load(BytesIO(data), map_location="cpu", weights_only=False, pickle_module=_CheckpointPickle)
    if not isinstance(model, PFLDInference):
        raise ValueError("The pinned checkpoint must contain a PFLD inference model")
    return model.eval().to(device)


@torch.inference_mode()
def lfw_five_points(model: PFLDInference, images: list[np.ndarray]) -> np.ndarray:
    if any(image.shape != (250, 250, 3) for image in images):
        raise ValueError("LFW PFLD requires 250×250 BGR images")
    patches = [cv2.resize(image[53:197, 53:197], (112, 112), interpolation=cv2.INTER_LINEAR)
               for image in images]
    batch = torch.from_numpy(np.stack(patches)).to(next(model.parameters()).device)
    _, landmarks = model(batch.permute(0, 3, 1, 2).float().div_(255))
    return landmarks.reshape(len(images), 106, 2)[:, LANDMARK_INDICES].cpu().numpy() * 144.0 + 53.0
