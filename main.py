import argparse
import cv2
import numpy as np
import torch
from torch import nn, Tensor
from torchmetrics.detection import IntersectionOverUnion as IoU
from torchmetrics.regression import CosineSimilarity

from byteTracking import ByteStyleHungarianTracker

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',
                        type=str,
                        default='cuda:0',
                        help='Device to use for computation')
    parser.add_argument('--detector_name',
                        type=str,
                        default='facebook/detr-resnet-50',
                        help='Pretrained DETR model name')
    parser.add_argument('--detector_thres',
                        type=float,
                        default=0.5,
                        help='Threshold for object detection')
    parser.add_argument('--high_score_thres',
                        type=float,
                        default=0.5,
                        help='Threshold for high confidence detections')
    parser.add_argument('--low_score_thres',
                        type=float,
                        default=0.3,
                        help='Threshold for low confidence detections')
    parser.add_argument('--match_thres',
                        type=float,
                        default=0.5,
                        help='Threshold for matching detections')
    parser.add_argument('--alpha',
                        type=float,
                        default=0.5,
                        help='Weight for IoU in matching cost')
    parser.add_argument('--beta',
                        type=float,
                        default=0.5,
                        help='Weight for cosine similarity in matching cost')
    parser.add_argument('--max_age',
                        type=int,
                        default=5,
                        help='Maximum age for tracks')
    parser.add_argument('--min_hits',
                        type=int,
                        default=3,
                        help='Minimum number of hits for tracks')
    parser.add_argument('--log_dir',
                        type=str,
                        default='logs',
                        help='Directory to save logs')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tracker = ByteStyleHungarianTracker(args, None).to(device)
