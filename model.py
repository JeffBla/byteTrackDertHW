import torch
from torch import nn, Tensor
import torchvision.transforms.functional as F
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from ultralytics import YOLO


class DETRModel(nn.Module):

    def __init__(self, cfg, writer):
        super(DETRModel, self).__init__()

        self.cfg = cfg
        self.device = cfg.device

        if cfg.ckpt:
            self.processor = AutoImageProcessor.from_pretrained(cfg.ckpt,
                                                                use_fast=True)
            self.model = AutoModelForObjectDetection.from_pretrained(cfg.ckpt)
        else:
            self.processor = AutoImageProcessor.from_pretrained(
                cfg.detector_name, use_fast=True)
            self.model = AutoModelForObjectDetection.from_pretrained(
                cfg.detector_name)

        self.writer = writer

        self.thres = cfg.detector_thres

        self.person_id = self.model.config.label2id["person"]

    def forward(self, x):
        inputs = self.processor(images=x, return_tensors="pt")
        outputs = self.model(**inputs)

        results = self.processor.post_process_object_detection(
            outputs, threshold=self.thres, target_sizes=[list(x.shape[-2:])])

        return results[0]


class YOLOModel(nn.Module):

    def __init__(self, cfg, writer):
        super(YOLOModel, self).__init__()

        self.cfg = cfg
        self.device = cfg.device

        self.model = YOLO(cfg.ckpt)

        self.writer = writer

        self.thres = cfg.detector_thres

    def forward(self, x: Tensor):
        # x: (B, C, H, W)，這裡只處理 B=1 的情況；若有多張可用 list 迭代
        assert x.ndim == 4 and x.shape[0] == 1
        img = x[0].detach().cpu()  # (3, H, W)
        if img.dtype.is_floating_point:
            img = (img * 255).clamp(0, 255).to(torch.uint8)
        img = img.permute(1, 2, 0).numpy()  # -> (H, W, 3) uint8

        results = self.model(img, conf=self.thres)[0]
        return {"boxes": results.boxes.xyxy, "scores": results.boxes.conf}
