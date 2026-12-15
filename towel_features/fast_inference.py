"""Fixed-resolution, single-stream CUDA Graph inference for live RGB frames."""

import numpy as np
import torch
from torch.nn import functional as F

from .learning import CHANNELS, Predictor


def _area_weights(source, target):
    # Fraction of each destination pixel covered by a source pixel. PyTorch's
    # adaptive average pool does not match INTER_AREA for non-integer ratios.
    edges = torch.linspace(0, source, target + 1, dtype=torch.float64)[:, None]
    left = torch.arange(source)[None, :]
    span = torch.minimum(edges[1:], left + 1) - torch.maximum(edges[:-1], left)
    return (span.clamp_min_(0) * (target / source)).float()


class _Letterbox:
    def __init__(self, shape, size, device):
        height, width = shape
        self.shape = shape
        scale = size / max(shape)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        self.box = (size - h) // 2, (size - w) // 2, h, w
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
        self.downsample = scale < 1
        if self.downsample:
            self.rows = _area_weights(height, h).to(device)
            self.columns = _area_weights(width, w).T.contiguous().to(device)

    def __call__(self, rgb):
        y, x, h, w = self.box
        image = rgb.permute(2, 0, 1).float()
        if self.downsample:
            image = (self.rows @ image @ self.columns).round_()
        elif self.shape != (h, w):
            image = F.interpolate(image[None], (h, w), mode="bilinear", align_corners=False)[0].round_()
        image = (image / 255 - self.mean) / self.std
        if h != w:
            image = F.pad(image, (x, self.size-w-x, y, self.size-h-y))
        return image[None].to(dtype=torch.float16, memory_format=torch.channels_last)

    def restore(self, logits):
        y, x, h, w = self.box
        prob = logits[:, :, y:y+h, x:x+w].float().sigmoid()
        return F.interpolate(prob, self.shape, mode="bilinear", align_corners=False)[0].contiguous()


class FastPredictor:
    """One graph per fixed (height, width). Use one instance per CUDA stream."""

    @torch.inference_mode()
    def __init__(self, checkpoint_path, shape=(640, 640)):
        self.shape = tuple(shape)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("Expected positive frame height and width")
        if not torch.cuda.is_available():
            raise RuntimeError("FastPredictor requires CUDA")
        self.device = torch.device("cuda", torch.cuda.current_device())
        predictor = Predictor(checkpoint_path, self.device)
        self.size = predictor.size
        self.model = predictor.model.to(dtype=torch.float16, memory_format=torch.channels_last)
        self.transform = _Letterbox(self.shape, self.size, self.device)
        self.input = torch.zeros((*self.shape, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._run()

    def _run(self):
        return self.transform.restore(self.model(self.transform(self.input)))

    def _replay(self, rgb):
        if rgb.shape != self.input.shape or rgb.dtype != torch.uint8:
            raise ValueError(f"Expected {self.shape} uint8 RGB")
        self.input.copy_(rgb)
        self.graph.replay()

    @torch.inference_mode()
    def predict_cuda(self, rgb):
        """CUDA uint8 HWC in, independently owned FP32 probabilities CHW out."""
        if rgb.device != self.device:
            raise ValueError(f"Expected input on {self.device}")
        self._replay(rgb)
        return self.output.clone()

    @torch.inference_mode()
    def predict(self, rgb):
        """CPU RGB array in, original-resolution NumPy channel dict out."""
        self._replay(torch.from_numpy(np.ascontiguousarray(rgb)))
        return dict(zip(CHANNELS, self.output.cpu().numpy()))

    def predict_batch(self, images):
        return [self.predict(rgb) for rgb in images]
