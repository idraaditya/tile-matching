from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass
class EmbedResult:
    vectors: np.ndarray  # (N, D) float32 L2-normalized


class Embedder:
    def __init__(self, model_name: str = "mobilenet_v3_small", device: str = "cpu", batch_size: int = 16):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._backend = None
        self._model = None
        self._transform = None
        self.dim = None
        self._init_backend()

    def _init_backend(self):
        try:
            import torch
            import torchvision.models as models
            from torchvision import transforms

            self._backend = "torch"
            torch.set_num_threads(max(1, min(4, (os_cpu_count() or 2))))
            if self.model_name == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
                m = models.resnet18(weights=weights)
                m.fc = torch.nn.Identity()
                self.dim = 512
            else:
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
                m = models.mobilenet_v3_small(weights=weights)
                m.classifier = torch.nn.Identity()
                self.dim = 576
                self.model_name = "mobilenet_v3_small"
            m.eval()
            m.to(self.device)
            self._model = m
            self._transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self._torch = torch
        except Exception as e:
            # Fallback: color+ORB histogram descriptor (lower quality but no torch dependency)
            self._backend = "cv"
            self.dim = 512
            self._err = str(e)

    def embed_bgr(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        if not images_bgr:
            return np.zeros((0, self.dim or 512), dtype=np.float32)
        if self._backend == "torch":
            return self._embed_torch(images_bgr)
        return self._embed_cv(images_bgr)

    def _embed_torch(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        torch = self._torch
        vecs = []
        with torch.inference_mode():
            for i in range(0, len(images_bgr), self.batch_size):
                batch = images_bgr[i : i + self.batch_size]
                tensors = []
                for img in batch:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    tensors.append(self._transform(rgb))
                x = torch.stack(tensors, dim=0).to(self.device)
                y = self._model(x)
                y = y.detach().cpu().numpy().astype(np.float32)
                y = l2_normalize(y)
                vecs.append(y)
        return np.vstack(vecs)

    def _embed_cv(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        # Simple fallback: HSV histogram + downscaled gray pixels, L2-normalized.
        vecs = []
        for img in images_bgr:
            img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32).flatten() / 255.0
            # downsample gray to 64 dims
            gray_small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA).flatten().astype(np.float32) / 255.0
            v = np.concatenate([hist.astype(np.float32), gray_small]).astype(np.float32)
            vecs.append(v)
        v = np.vstack(vecs)
        # pad/trim to fixed dim
        if v.shape[1] < self.dim:
            v = np.pad(v, ((0, 0), (0, self.dim - v.shape[1])))
        else:
            v = v[:, : self.dim]
        return l2_normalize(v)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def os_cpu_count() -> int | None:
    try:
        import os

        return len(os.sched_getaffinity(0))
    except Exception:
        import os

        return os.cpu_count()
