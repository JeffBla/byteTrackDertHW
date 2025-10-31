import torch
from torch import nn, Tensor
import torchvision.transforms.functional as F
from transformers import DetrImageProcessor, DetrForObjectDetection


class DETRModel(nn.Module):

    def __init__(self, cfg, writer):
        super(DETRModel, self).__init__()

        self.cfg = cfg
        self.device = cfg.device

        self.processor = DetrImageProcessor.from_pretrained(cfg.detector_name)
        self.model = DetrForObjectDetection.from_pretrained(cfg.detector_name)

        self.processor.to(self.device)
        self.model.to(self.device)

        self.writer = writer

        self.thres = cfg.detector_thres

    def forward(self, x):
        inputs = self.processor(images=x, return_tensors="pt")

        outputs = self.model(**inputs)

        results = self.processor.post_process_object_detection(
            outputs,
            threshold=self.thres,
            target_sizes=[img.size[::-1] for img in x])

        return results
