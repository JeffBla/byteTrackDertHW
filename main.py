import time
import argparse
import cv2
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from utils import draw_boxes, TrajectoryManager, get_color_for_id, make_video_from_images
from byteTrack import ByteStyleHungarianTracker

from torch.utils.data import Dataset


class HFCocoPersonDataset(Dataset):

    def __init__(self, hf_split):
        self.ds = hf_split

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        image = ex["image"]  # PIL.Image 或 numpy，processor 都吃得下
        # 組成 COCO-style annotations（單一類別：0）
        anns = []
        for (bbox, area) in zip(ex["objects"]["bbox"], ex["objects"]["area"]):
            anns.append({
                "bbox": bbox,
                "category_id": 0,
                "iscrowd": 0,
                "area": area
            })
        target = {"image_id": idx, "annotations": anns}
        return image, target


def collate_fn(batch):
    images, targets = list(zip(*batch))
    return list(images), list(targets)


def move_enc_to_device(enc, device):
    if "pixel_values" in enc and isinstance(enc["pixel_values"], torch.Tensor):
        enc["pixel_values"] = enc["pixel_values"].to(device)
    if "pixel_mask" in enc and isinstance(enc["pixel_mask"], torch.Tensor):
        enc["pixel_mask"] = enc["pixel_mask"].to(device)

    if "labels" in enc and isinstance(enc["labels"], (list, tuple)):
        cleaned_labels = []
        for lab in enc["labels"]:
            new_lab = {}
            for k, v in lab.items():
                if isinstance(v, torch.Tensor):
                    # 統一到 CUDA + float32（避免半精度在幾何計算出 NaN）
                    if v.dtype.is_floating_point:
                        v = v.to(device=device, dtype=torch.float32)
                    else:
                        v = v.to(device)
                new_lab[k] = v

            # 3) 針對 boxes 做基本清洗（相對座標 cx,cy,w,h）
            if "boxes" in new_lab:
                b = new_lab["boxes"]

                # 去除非有限值（NaN/Inf）
                finite = torch.isfinite(b).all(dim=1)

                # 夾在 [0,1]（避免 1.00x 或負值）
                b = torch.clamp(b, 0.0, 1.0)

                # 去除退化框（w,h 太小或為 0）
                valid_sz = (b[:, 2] > 1e-6) & (b[:, 3] > 1e-6)

                keep = finite & valid_sz
                if keep.sum() == 0:
                    # 若真的全被剔除，保留為空，讓該影像當作無標註處理
                    b = b[:0]
                    if "class_labels" in new_lab:
                        new_lab["class_labels"] = new_lab["class_labels"][:0]
                    if "area" in new_lab and new_lab["area"].numel() > 0:
                        new_lab["area"] = new_lab["area"][:0]
                else:
                    b = b[keep]
                    if "class_labels" in new_lab:
                        new_lab["class_labels"] = new_lab["class_labels"][keep]
                    if "area" in new_lab and new_lab["area"].numel() > 0:
                        new_lab["area"] = new_lab["area"][keep]

                new_lab["boxes"] = b

            cleaned_labels.append(new_lab)
        enc["labels"] = cleaned_labels
    return enc


def train(args, detector, device, writer):
    ds = load_dataset("detection-datasets/coco")
    person_idx = ds["train"].features["objects"][
        "category"].feature.names.index("person")

    def keep_images_with_person(example):
        return any(c == person_idx for c in example["objects"]["category"])

    def drop_non_person_boxes(example):
        keep = [
            i for i, c in enumerate(example["objects"]["category"])
            if c == person_idx
        ]
        example["objects"]["bbox"] = [
            example["objects"]["bbox"][i] for i in keep
        ]
        example["objects"]["category"] = [0 for _ in keep]  # 轉成單一類別 id=0
        # iscrowd 可補 0；若原資料沒有 crowd 標註就全填 0
        example["objects"]["iscrowd"] = [0 for _ in keep]
        example["objects"]["area"] = [
            example["objects"]["area"][i] for i in keep
        ]
        return example

    ds_person = ds.filter(keep_images_with_person)
    ds_person = ds_person.map(drop_non_person_boxes)

    train_set = HFCocoPersonDataset(ds_person["train"])
    val_set = HFCocoPersonDataset(ds_person["val"])

    train_loader = DataLoader(train_set,
                              batch_size=args.batch_size,
                              shuffle=True,
                              num_workers=args.num_workers,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_set,
                            batch_size=args.batch_size,
                            shuffle=False,
                            num_workers=args.num_workers,
                            collate_fn=collate_fn)

    model = detector.model.to(device)
    processor = detector.processor
    model.train()

    # ====== Optim / AMP ======
    no_decay = ["bias", "LayerNorm.weight"]
    params = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay":
            args.weight_decay
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay":
            0.0
        },
    ]
    optim = AdamW(params, lr=args.learning_rate, betas=(0.9, 0.999))
    scaler = GradScaler(enabled=args.use_amp)

    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        for images, targets in train_loader:
            enc = processor(images=images,
                            annotations=targets,
                            return_tensors="pt")

            move_enc_to_device(enc, device)

            with autocast(device_type="cuda",
                          enabled=args.use_amp and device.type == "cuda"):
                outputs = model(**enc)
                loss = outputs.loss  # 已含匈牙利匹配 + L1/GIoU + cls

            scaler.scale(loss / args.grad_accum).backward()
            if (global_step + 1) % args.grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)

            if global_step % args.log_every == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)

            global_step += 1

        # ====== 驗證（簡易：用 loss）======
        val_loss = evaluate_loss(model,
                                 processor,
                                 val_loader,
                                 device,
                                 use_amp=args.use_amp)
        writer.add_scalar("val/loss", val_loss, epoch)

        # 儲存最好模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = f"{args.log_dir}/person_only_best"
            model.save_pretrained(save_path)
            processor.save_pretrained(save_path)

        print(f"Epoch {epoch+1}/{args.epochs}  "
              f"time {time.time()-t0:.1f}s  "
              f"val_loss {val_loss:.4f}")


def evaluate_loss(model, processor, loader, device, use_amp=True):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for images, targets in loader:
            enc = processor(images=images,
                            annotations=targets,
                            return_tensors="pt")
            move_enc_to_device(enc, device)

            with autocast(device_type="cuda",
                          enabled=args.use_amp and device.type == "cuda"):
                out = model(**enc)
                loss = out.loss
            tot += loss.item()
            n += 1
    model.train()
    return tot / max(n, 1)


def evaluate(args, tracker, video):
    traj = TrajectoryManager(max_len=100, ttl=30)
    tracker.reset()
    with torch.no_grad():
        cap = cv2.VideoCapture(video)
        while cap.isOpened():
            ret, frame = cap.read()
            frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            print(f"{frame_id} frames processed")
            if not ret:
                break
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            output = tracker(img)
            if args.render_rt or args.save_detect_results:
                traj.update(frame_id, output)
            if args.save_detect_results:
                draw_boxes(frame, output)
                traj.draw(frame, get_color_for_id, fade=True)
                cv2.imwrite(f"{args.log_dir}/detection_{frame_id}.jpg", frame)
            if args.render_rt:
                draw_boxes(frame, output)
                traj.draw(frame, get_color_for_id, fade=True)
                cv2.imshow('Frame', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cap.release()
        cv2.destroyAllWindows()
        if args.save_detect_results:
            make_video_from_images(
                args.log_dir,
                output_path=f"{args.log_dir}/detection_output.mp4",
                fps=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',
                        type=int,
                        default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size',
                        type=int,
                        default=4,
                        help='Batch size for training')
    parser.add_argument('--num_workers',
                        type=int,
                        default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--weight_decay',
                        type=float,
                        default=1e-4,
                        help='Weight decay for optimizer')
    parser.add_argument('--grad_accum',
                        type=int,
                        default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--log_every',
                        type=int,
                        default=10,
                        help='Logging interval (in steps)')
    parser.add_argument('--train_test_split',
                        type=float,
                        default=0.8,
                        help='Train-test split ratio')
    parser.add_argument('--learning_rate',
                        type=float,
                        default=1e-4,
                        help='Learning rate for optimizer')
    parser.add_argument('--use_amp',
                        action='store_true',
                        help='Whether to use Automatic Mixed Precision')
    parser.add_argument('--device',
                        type=str,
                        default='cuda',
                        help='Device to use for computation')
    parser.add_argument('--yolo',
                        action='store_true',
                        help='Whether to use YOLO model instead of DETR')
    parser.add_argument('--detector_name',
                        type=str,
                        default='facebook/detr-resnet-50',
                        help='Pretrained DETR model name')
    parser.add_argument('--detector_thres',
                        type=float,
                        default=0.1,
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
    parser.add_argument('--eval',
                        action='store_true',
                        help='Whether to run evaluation after training')
    parser.add_argument('--eval_interval',
                        type=int,
                        default=100,
                        help='Number of epochs between evaluations')
    parser.add_argument('--save_detect_results',
                        action='store_true',
                        help='Whether to save detection results')
    parser.add_argument('--render_rt',
                        action='store_true',
                        help='Whether to render real-time detection results')
    parser.add_argument('--eval_video_path',
                        type=str,
                        default='path_to_evaluation_video.mp4',
                        help='Path to the evaluation video file')
    parser.add_argument('--ckpt',
                        type=str,
                        help='Path to pretrained DETR checkpoint')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    writer = SummaryWriter(log_dir=args.log_dir)
    tracker = ByteStyleHungarianTracker(args, writer)

    if args.eval:
        video_path = args.eval_video_path
        evaluate(args, tracker, video_path)
    else:
        train(args, tracker.detector, device, writer)
