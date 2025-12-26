import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import box_iou as IoU
from torchvision.ops import nms
from scipy.optimize import linear_sum_assignment

from model import DETRModel, YOLOModel
from utils import cosine_similarity


class Track:

    def __init__(self, tid, box, score):
        self.id = tid
        self.box = np.array(box, dtype=np.float32)
        self.score = float(score)
        self.hits = 1
        self.age = 0
        self.misses = 0
        self.counted = False

    def update(self, box, score):
        self.box = np.array(box, dtype=np.float32)
        self.score = float(score)
        self.hits += 1
        self.misses = 0

    def mark_missed(self):
        self.misses += 1
        self.age += 1


class ByteStyleHungarianTracker(nn.Module):

    def __init__(self, cfg, writer):
        super(ByteStyleHungarianTracker, self).__init__()

        self.cfg = cfg
        self.device = cfg.device

        if cfg.yolo:
            self.detector = YOLOModel(cfg, writer)
        else:
            self.detector = DETRModel(cfg, writer)

        self.iou_metric = IoU
        self.cosine_metric = cosine_similarity
        self.hungarian_algorithm = linear_sum_assignment
        self.nms = nms

        self.max_age = cfg.max_age
        self.min_hits = cfg.min_hits

        self.writer = writer
        self.writer.add_text('Cfg', str(self.cfg))

        self.high_score_thres = cfg.high_score_thres
        self.low_score_thres = cfg.low_score_thres
        self.match_thres = cfg.match_thres
        self.alpha = cfg.alpha
        self.beta = cfg.beta

        self.tracks = []
        self.next_id = 1
        self.total_count = 0

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.total_count = 0

    def forward(self, images):
        detections = self.detector(images)

        boxes, scores = self.retrieve_person(detections)
        nms_indices = self.nms(boxes, scores, iou_threshold=0.55)
        boxes = boxes[nms_indices].numpy()
        scores = scores[nms_indices].numpy()

        boxes_hi, boxes_lo, scores_hi, scores_lo = self.high_low_score_detections(
            boxes, scores)

        for t in self.tracks:
            t.mark_missed()

        # step 1 associate high score detections to existing tracks
        matches_high, unmatched_tracks, unmatched_detections_high = self.__match_high(
            boxes_hi)
        self.__match_track(matches_high, boxes_hi, scores_hi)

        # step 2 associate low score detections to unmatched tracks
        matches_low, still_unmatched_tracks, unmatched_detections_low = self.__match_low(
            boxes_lo, unmatched_tracks)
        self.__match_track(matches_low, boxes_lo, scores_lo)

        # step 3 create new tracks for unmatched high detections
        for detection_idx in unmatched_detections_high:
            box = boxes_hi[detection_idx]
            score = scores_hi[detection_idx]
            new_track = Track(self.next_id, box, score)
            self.tracks.append(new_track)
            self.next_id += 1

        # Additional step: create new tracks for unmatched low detections
        # for detection_idx in unmatched_detections_low:
        #     box = boxes_lo[detection_idx]
        #     score = scores_lo[detection_idx]
        #     new_track = Track(self.next_id, box, score)
        #     self.tracks.append(new_track)
        #     self.next_id += 1

        # step 4 clear out dead tracks
        alive = []
        for t in self.tracks:
            if t.hits >= self.min_hits and not t.counted:
                self.total_count += 1
                t.counted = True
            if t.misses <= self.max_age:
                alive.append(t)
        self.tracks = alive

        return self.tracks

    def retrieve_person(self, detections):
        persons_mask = detections['labels'] == self.detector.person_id
        boxes = detections['boxes'][persons_mask]
        scores = detections['scores'][persons_mask]
        return boxes, scores

    def high_low_score_detections(self, boxes, scores):
        hi_mask = scores >= self.high_score_thres
        lo_mask = (scores < self.high_score_thres) & (scores
                                                      >= self.low_score_thres)

        boxes_hi = boxes[hi_mask]
        scores_hi = scores[hi_mask]
        boxes_lo = boxes[lo_mask]
        scores_lo = scores[lo_mask]

        return boxes_hi, boxes_lo, scores_hi, scores_lo

    def __match_high(self, boxes):
        if len(self.tracks) == 0 or len(boxes) == 0:
            return [], list(range(len(self.tracks))), list(range(len(boxes)))

        T = np.array([track.box for track in self.tracks])
        D = boxes

        iou = self.iou_metric(torch.tensor(T), torch.tensor(D)).numpy()
        similarity = self.cosine_metric(T, D)
        similarity = (1.0 - similarity) * 0.5

        cost_matrix = self.alpha * (1.0 - iou) + self.beta * similarity

        row_ind, col_ind = self.hungarian_algorithm(cost_matrix)

        matches, unmatched_tracks, unmatched_detections = [], [], []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= self.match_thres:
                matches.append((r, c))
            else:
                unmatched_tracks.append(r)
                unmatched_detections.append(c)

        for t in range(len(boxes)):
            if t not in col_ind:
                unmatched_detections.append(t)

        return matches, unmatched_tracks, unmatched_detections

    def __match_low(self, boxes, unmatched_tracks):
        if len(unmatched_tracks) == 0 or len(boxes) == 0:
            return [], unmatched_tracks, list(range(len(boxes)))

        T = np.array([self.tracks[i].box for i in unmatched_tracks])
        D = boxes

        iou = self.iou_metric(torch.tensor(T), torch.tensor(D)).numpy()
        cost_matrix = self.alpha * (1.0 - iou)
        row_ind, col_ind = self.hungarian_algorithm(cost_matrix)

        matches, still_unmatched_tracks, unmatched_detections = [], [], []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= self.match_thres:
                matches.append((unmatched_tracks[r], c))
            else:
                still_unmatched_tracks.append(unmatched_tracks[r])
                unmatched_detections.append(c)

        return matches, still_unmatched_tracks, unmatched_detections

    def __match_track(self, matches, boxes, scores):
        for track_idx, detection_idx in matches:
            box = boxes[detection_idx]
            score = scores[detection_idx]
            self.tracks[track_idx].update(box, score)
