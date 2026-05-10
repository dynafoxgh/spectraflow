"""Video reading and frame processing thread."""

import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import VIDEO_PREVIEW_MAX_WIDTH, DEFAULT_COLOR_SPACE
from .frame_processor import process_frame


def reader(path: str, out_q: queue.Queue, control_q: queue.Queue,
           stop: threading.Event, pool: ThreadPoolExecutor,
           frame_limit: int, color_space_getter=None) -> None:
    """
    Dedicated thread: reads frames sequentially from the video file and
    submits them to the thread pool for processing.  Maintains strict
    output ordering and applies backpressure when the render queue is full.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}", file=sys.stderr)
        stop.set()
        out_q.put(None)
        return

    frame_n  = 0
    generation = 0
    pending  = []       # ordered list of (Future, preview_frame_bgr, generation, frame_idx)

    try:
        while not stop.is_set():
            # Consume latest seek request, if any
            seek_req = None
            while True:
                try:
                    seek_req = control_q.get_nowait()
                except queue.Empty:
                    break

            if seek_req is not None:
                seek_frame, seek_generation = seek_req
                seek_frame = int(np.clip(seek_frame, 0, max(0, frame_limit - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)
                frame_n = seek_frame
                generation = int(seek_generation)
                pending.clear()

                # Drop queued frames from older generations.
                while True:
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break

            if frame_n >= frame_limit:
                break

            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > VIDEO_PREVIEW_MAX_WIDTH:
                scale = VIDEO_PREVIEW_MAX_WIDTH / float(w)
                preview = cv2.resize(
                    frame,
                    (VIDEO_PREVIEW_MAX_WIDTH, max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                preview = frame

            frame_idx = frame_n
            color_space = DEFAULT_COLOR_SPACE
            if color_space_getter is not None:
                try:
                    color_space = str(color_space_getter())
                except Exception:
                    color_space = DEFAULT_COLOR_SPACE
            pending.append((pool.submit(process_frame, frame, color_space), preview, generation, frame_idx))
            frame_n += 1

            # Flush in-order completed futures into the queue
            while pending and pending[0][0].done():
                fut, preview, gen, idx = pending.pop(0)
                try:
                    out_q.put((gen, idx, fut.result(), preview), timeout=15)
                except Exception as exc:
                    print(f"[WARN] Frame processing error: {exc}", file=sys.stderr)

            # Backpressure — don't read too far ahead of the renderer
            while out_q.full() and not stop.is_set():
                time.sleep(0.005)

    finally:
        cap.release()
        # Drain any in-flight futures before sending the sentinel
        for fut, preview, gen, idx in pending:
            try:
                out_q.put((gen, idx, fut.result(timeout=15), preview))
            except Exception:
                pass
        out_q.put(None)     # end-of-stream sentinel


def probe_video_metadata(video_path: str, max_frames=None):
    """Probe video file for FPS and frame count."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frame_limit = total_frames if max_frames is None else min(max_frames, total_frames)
    return fps, max(1, int(frame_limit))
