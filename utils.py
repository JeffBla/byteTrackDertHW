import os
import cv2
import numpy as np
from collections import deque, defaultdict

# generate N random but fixed colors
N = 100
colors = np.random.randint(0, 255, size=(N, 3)).tolist()


def get_color_for_id(track_id):
    return tuple(colors[track_id % len(colors)])


track_id_set = set()


def draw_boxes(img, detections_track):
    for track in detections_track:
        x1, y1, x2, y2 = map(int, track.box)
        color = get_color_for_id(track.id)
        cv2.rectangle(img, (x1, y2), (x2, y1), color, 2)
        # cv2.putText(img, f"{track.score:.2f}", (x1, y1 - 10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(img, f"{track.id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        track_id_set.add(track.id)
    cv2.putText(img, f"count: {len(track_id_set)}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)


def make_video_from_images(log_dir, output_path="output.mp4", fps=30):
    images = sorted(
        [img for img in os.listdir(log_dir) if img.endswith(".jpg")],
        key=lambda x: int(x.split('_')[1].split('.')[0]))  # sort by index
    if not images:
        print("No images found!")
        return

    # Get frame size from first image
    first_img = cv2.imread(os.path.join(log_dir, images[0]))
    height, width, _ = first_img.shape

    # Define video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Write frames
    for img_name in images:
        frame = cv2.imread(os.path.join(log_dir, img_name))
        out.write(frame)

    out.release()


def cosine_similarity(a, b):
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.dot(a_norm, b_norm.T)


class TrajectoryManager:

    def __init__(self, max_len=30, ttl=30):
        """
        max_len: 每條軌跡最多保留多少歷史點
        ttl:     若連續 ttl 幀沒看到此 id，就刪除
        """
        self.paths = defaultdict(lambda: deque(maxlen=max_len))
        self.last_seen = {}  # id -> last seen frame index
        self.ttl = ttl

    def update(self, frame_idx, tracks):
        """tracks: iterable of objects with .id and .box=[x1,y1,x2,y2]"""
        seen_ids = set()
        for t in tracks:
            x1, y1, x2, y2 = map(int, t.box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            self.paths[t.id].append((cx, cy))
            self.last_seen[t.id] = frame_idx
            seen_ids.add(t.id)

        # 清理超時的 id
        to_delete = []
        for tid, last in self.last_seen.items():
            if frame_idx - last > self.ttl:
                to_delete.append(tid)
        for tid in to_delete:
            self.paths.pop(tid, None)
            self.last_seen.pop(tid, None)

    def draw(self, img, color_func, fade=True):
        """
        color_func: 接收 track id 回傳 (B,G,R) 的函數
        fade: True 時，越舊越透明；False 時固定線寬顏色
        """
        h, w = img.shape[:2]
        for tid, pts in self.paths.items():
            if len(pts) < 2:
                continue
            base_color = color_func(tid)
            # 逐段畫線（可作漸淡）
            for i in range(1, len(pts)):
                thickness = 2
                if fade:
                    # 舊點更淡/更細：簡單線性映射
                    alpha = i / len(pts)
                    thickness = max(1, int(1 + 3 * alpha))
                p1 = pts[i - 1]
                p2 = pts[i]
                cv2.line(img,
                         p1,
                         p2,
                         base_color,
                         thickness,
                         lineType=cv2.LINE_AA)


if __name__ == "__main__":
    log_directory = "logs"
    make_video_from_images(log_directory, output_path="detection_video.mp4")
