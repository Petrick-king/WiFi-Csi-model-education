"""Video branch for the distillation experiment (2.x, item 2.4).

The dataset stores synchronized 3-s videos (90 frames, 30 fps).  We decode a
small number of frames with OpenCV, train a lightweight frame-CNN teacher and
then distill its predictions into the CSI student.  The camera is used **only
during training**; inference stays CSI-only.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------
def _read_clip(job) -> np.ndarray:
    path, n_frames, size = job
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n_frames
    wanted = set(np.linspace(0, max(total - 1, 0), n_frames).astype(int).tolist())
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(frame[:, :, ::-1])  # BGR -> RGB
        i += 1
    cap.release()
    if not frames:
        frames = [np.zeros((size, size, 3), dtype=np.uint8)]
    while len(frames) < n_frames:
        frames.append(frames[-1])
    return np.stack(frames[:n_frames]).astype(np.uint8)


def extract_frames(
    ids: list[str],
    video_dir: str | Path,
    out_path: str | Path,
    *,
    n_frames: int = 8,
    size: int = 64,
    workers: int = 6,
) -> Path:
    video_dir = Path(video_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint8,
        shape=(len(ids), n_frames, size, size, 3),
    )
    jobs = [(str(video_dir / f"{i}.mp4"), n_frames, size) for i in ids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, frames in enumerate(pool.map(_read_clip, jobs, chunksize=4)):
            arr[k] = frames
            if (k + 1) % 250 == 0:
                print(f"[video] {k + 1}/{len(ids)} clips")
    arr.flush()
    del arr
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(
            {"ids": ids, "n_frames": n_frames, "size": size},
            f,
            ensure_ascii=False,
        )
    return out_path


# ---------------------------------------------------------------------------
# Dataset and teacher model
# ---------------------------------------------------------------------------
class VideoFrames(Dataset):
    def __init__(self, path: str | Path, indices, labels):
        self.arr = np.load(str(path), mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = np.asarray(self.arr[j], dtype=np.float32) / 255.0
        x = np.transpose(x, (0, 3, 1, 2))  # F,C,H,W
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x), torch.tensor(int(self.labels[j]))


class FrameCNN(nn.Module):
    """Shared 2D encoder over 8 frames + temporal average pooling."""

    def __init__(self, num_classes: int = 9):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f, c, h, w = x.shape
        h = self.encoder(x.reshape(b * f, c, h, w)).reshape(b, f, -1)
        return self.head(h.mean(dim=1))
