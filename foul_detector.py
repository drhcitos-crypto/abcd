"""
AI Basketball Referee v2.0
===========================
新增：
  - PlayerTracker  : IoU 跨帧追踪，稳定球员 ID
  - BallDetector   : YOLO 检测篮球位置
  - 持球状态判断   : 手腕距球 < 阈值 → 持球
  - 进攻/防守区分  : 持球方 = 进攻，未持球方 = 防守
  - 犯规类型细化   : 结合进攻/防守身份区分 Charge vs Block

用法:
    python foul_detector.py --video game.mp4 --output results/
"""

import cv2
import numpy as np
import json
import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from collections import deque

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed.")


# ── 关键点索引 ────────────────────────────────────────────────────
KP = {
    "nose": 0,
    "left_eye": 1,   "right_eye": 2,
    "left_ear": 3,   "right_ear": 4,
    "left_shoulder": 5,  "right_shoulder": 6,
    "left_elbow": 7,     "right_elbow": 8,
    "left_wrist": 9,     "right_wrist": 10,
    "left_hip": 11,      "right_hip": 12,
    "left_knee": 13,     "right_knee": 14,
    "left_ankle": 15,    "right_ankle": 16,
}

PENALTY_MAP = {
    "BlockingFoul":    "2次罚球 或 继续进攻",
    "ChargeFoul":      "进攻犯规，防守方球权",
    "ContactFoul":     "2次罚球 或 继续进攻",
    "HoldingFoul":     "2次罚球 或 继续进攻",
    "PushFoul":        "2次罚球 或 继续进攻",
    "HandCheckFoul":   "2次罚球 或 继续进攻",
    "Unsportsmanlike": "2次罚球 + 球权",
    "Technical":       "1次罚球",
    "Travel":          "攻方失去球权",
    "DoubleDribble":   "攻方失去球权",
}

CONTACT_VIOLATION_TYPES = {
    "BlockingFoul", "ChargeFoul", "ContactFoul",
    "HoldingFoul", "PushFoul", "HandCheckFoul",
    "Unsportsmanlike", "Technical",
}
MOVEMENT_VIOLATION_TYPES = {"Travel", "DoubleDribble"}


# ── 数据结构 ──────────────────────────────────────────────────────

@dataclass
class PlayerPose:
    track_id:  int           # 跨帧稳定 ID（追踪器分配）
    keypoints: np.ndarray    # (17, 3): x, y, conf
    bbox:      tuple         # (x1, y1, x2, y2)
    has_ball:  bool = False  # 是否持球
    is_offense: bool = False # 是否进攻方

    @property
    def height(self):
        return max(1.0, float(self.bbox[3] - self.bbox[1]))

    @property
    def center(self):
        return ((self.bbox[0]+self.bbox[2])/2, (self.bbox[1]+self.bbox[3])/2)

    def kp(self, name):
        idx = KP.get(name)
        if idx is None:
            return None
        pt = self.keypoints[idx]
        return pt if float(pt[2]) > 0.3 else None

    def dist_to(self, name_a, other, name_b):
        a = self.kp(name_a)
        b = other.kp(name_b)
        if a is None or b is None:
            return float("inf")
        return float(np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2))

    def wrist_dist_to_point(self, point_xy):
        """手腕到某点的最近距离"""
        best = float("inf")
        for side in ["left", "right"]:
            w = self.kp(f"{side}_wrist")
            if w is not None:
                d = float(np.sqrt((w[0]-point_xy[0])**2 + (w[1]-point_xy[1])**2))
                best = min(best, d)
        return best


@dataclass
class BallState:
    detected:  bool  = False
    center:    tuple = (0.0, 0.0)  # (x, y) 像素坐标
    radius:    float = 0.0
    holder_id: int   = -1          # 持球球员 track_id，-1=无人持球
    confidence: float = 0.0


@dataclass
class ViolationEvent:
    frame_number:   int
    timestamp_sec:  float
    violation_type: str
    severity:       str
    score:          float
    player_ids:     list
    penalty:        str
    detail:         str
    is_candidate:   bool
    ball_involved:  bool = False
    offense_id:     int  = -1
    defense_id:     int  = -1


# ── 球员追踪器（IoU 跨帧匹配） ────────────────────────────────────

class PlayerTracker:
    """
    简单但有效的 IoU 追踪器。
    每帧将检测结果与上帧 track 做 IoU 匹配，
    IoU > 阈值则继承 track_id，否则分配新 ID。
    """
    def __init__(self, iou_threshold=0.35, max_lost=10):
        self.iou_threshold = iou_threshold
        self.max_lost      = max_lost
        self._next_id      = 0
        self._tracks: dict = {}  # track_id → {"bbox", "lost", "history"}

    def update(self, detections: list[tuple]) -> list[int]:
        """
        detections: list of (x1,y1,x2,y2)
        returns:    list of track_ids, same order as detections
        """
        if not detections:
            for tid in list(self._tracks):
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]
            return []

        # 计算 IoU 矩阵
        track_ids   = list(self._tracks.keys())
        track_boxes = [self._tracks[tid]["bbox"] for tid in track_ids]

        assigned    = [-1] * len(detections)
        used_tracks = set()

        if track_boxes:
            iou_mat = np.zeros((len(detections), len(track_boxes)))
            for i, db in enumerate(detections):
                for j, tb in enumerate(track_boxes):
                    iou_mat[i, j] = self._iou(db, tb)

            # 贪心匹配：每次取最大 IoU
            while True:
                if iou_mat.size == 0:
                    break
                idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                di, ti = idx
                if iou_mat[di, ti] < self.iou_threshold:
                    break
                if assigned[di] == -1 and ti not in used_tracks:
                    assigned[di] = track_ids[ti]
                    used_tracks.add(ti)
                iou_mat[di, :] = -1
                iou_mat[:, ti] = -1

        # 分配结果
        result_ids = []
        for i, bbox in enumerate(detections):
            if assigned[i] >= 0:
                tid = assigned[i]
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {"bbox": bbox, "lost": 0,
                                     "history": deque(maxlen=8)}
            self._tracks[tid]["bbox"]  = bbox
            self._tracks[tid]["lost"]  = 0
            cx = (bbox[0]+bbox[2])/2
            cy = (bbox[1]+bbox[3])/2
            self._tracks[tid]["history"].append((cx, cy))
            result_ids.append(tid)

        # 增加未匹配 track 的 lost 计数
        matched_track_set = set(r for r in result_ids if r >= 0)
        for tid in list(self._tracks):
            if tid not in matched_track_set:
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]

        return result_ids

    def get_velocity(self, track_id) -> tuple:
        """返回最近几帧的平均速度向量 (vx, vy)"""
        track = self._tracks.get(track_id)
        if not track or len(track["history"]) < 2:
            return (0.0, 0.0)
        hist = list(track["history"])
        vx = (hist[-1][0] - hist[0][0]) / max(len(hist)-1, 1)
        vy = (hist[-1][1] - hist[0][1]) / max(len(hist)-1, 1)
        return (float(vx), float(vy))

    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        ua = (a[2]-a[0])*(a[3]-a[1])
        ub = (b[2]-b[0])*(b[3]-b[1])
        union = ua + ub - inter
        return float(inter/union) if union > 0 else 0.0


# ── 篮球检测器 ────────────────────────────────────────────────────

class BallDetector:
    """
    用 YOLO 检测篮球。
    如果没有专用篮球模型，回退到颜色检测（HSV橙色范围）。
    """
    BALL_HSV_LOWER = np.array([5,  100, 100])
    BALL_HSV_UPPER = np.array([25, 255, 255])

    def __init__(self, ball_model_path: Optional[str] = None):
        self.model = None
        if ball_model_path and os.path.exists(ball_model_path):
            try:
                self.model = YOLO(ball_model_path)
                print(f"[Ball] 加载篮球模型: {ball_model_path}")
            except Exception as e:
                print(f"[Ball] 模型加载失败: {e}，使用颜色检测回退")
        else:
            print("[Ball] 未提供篮球模型，使用 HSV 颜色检测")

    def detect(self, frame: np.ndarray) -> BallState:
        if self.model:
            return self._detect_yolo(frame)
        return self._detect_hsv(frame)

    def _detect_yolo(self, frame) -> BallState:
        res = self.model(frame, verbose=False, conf=0.4)[0]
        best_conf = 0.0
        best_box  = None
        for box in res.boxes:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box  = box.xyxy[0].tolist()
        if best_box:
            x1,y1,x2,y2 = best_box
            cx = (x1+x2)/2; cy = (y1+y2)/2
            r  = max((x2-x1),(y2-y1))/2
            return BallState(True, (float(cx),float(cy)), float(r), -1, best_conf)
        return BallState()

    def _detect_hsv(self, frame) -> BallState:
        hsv    = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask   = cv2.inRange(hsv, self.BALL_HSV_LOWER, self.BALL_HSV_UPPER)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return BallState()
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < 100:
            return BallState()
        (cx, cy), r = cv2.minEnclosingCircle(c)
        # 圆形度过滤：避免把球场橙色线当球
        perimeter = cv2.arcLength(c, True)
        circularity = 4*np.pi*area / (perimeter**2 + 1e-6)
        if circularity < 0.55:
            return BallState()
        conf = float(min(circularity, 1.0))
        return BallState(True, (float(cx),float(cy)), float(r), -1, conf)


# ── 检测引擎 ──────────────────────────────────────────────────────

class RefereeEngine:
    def __init__(self, foul_threshold=0.4, contact_px=60,
                 ball_hold_px=120):
        self.foul_threshold = foul_threshold
        self.contact_px     = contact_px
        self.ball_hold_px   = ball_hold_px   # 手腕距球多远算持球

        self._ankle_history: dict = {}   # track_id → deque[(la_y, ra_y)]
        self._step_counts:   dict = {}   # track_id → int
        self._pose_history:  dict = {}   # track_id → deque[(cx, cy)]
        self._dribble_hist:  dict = {}   # track_id → deque[ball_y]

    def analyze(self, poses: list, ball: BallState,
                frame_idx: int, timestamp: float) -> list:

        # 1. 标记持球状态
        self._assign_ball(poses, ball)

        # 2. 更新位置历史
        for p in poses:
            if p.track_id not in self._pose_history:
                self._pose_history[p.track_id] = deque(maxlen=8)
            self._pose_history[p.track_id].append(p.center)

        events = []

        # 3. 两两接触犯规
        for i in range(len(poses)):
            for j in range(i+1, len(poses)):
                e = self._contact_foul(poses[i], poses[j],
                                       ball, frame_idx, timestamp)
                if e:
                    events.append(e)

        # 4. 单人走步
        for p in poses:
            e = self._travel(p, ball, frame_idx, timestamp)
            if e:
                events.append(e)

        return events

    # ── 持球分配 ────────────────────────────────────────────────

    def _assign_ball(self, poses: list, ball: BallState):
        """找出最近手腕的球员，标记为持球"""
        if not ball.detected:
            for p in poses:
                p.has_ball    = False
                p.is_offense  = False
            ball.holder_id = -1
            return

        best_dist = float("inf")
        best_pid  = -1
        for p in poses:
            d = p.wrist_dist_to_point(ball.center)
            if d < best_dist:
                best_dist = d
                best_pid  = p.track_id

        for p in poses:
            p.has_ball   = (p.track_id == best_pid and best_dist < self.ball_hold_px)
            p.is_offense = p.has_ball

        ball.holder_id = best_pid if best_dist < self.ball_hold_px else -1

    # ── 接触犯规检测 ────────────────────────────────────────────

    def _contact_foul(self, a: PlayerPose, b: PlayerPose,
                      ball: BallState, frame_idx: int, timestamp: float):
        ref_h = (a.height + b.height) / 2

        # 过滤1：bbox 重叠不足
        iou = self._iou(a.bbox, b.bbox)
        if iou < 0.05:
            return None

        # 过滤2：两人都静止
        if not self._is_moving(a.track_id) and not self._is_moving(b.track_id):
            return None

        # 过滤3：手臂必须主动伸向对方
        arm_ext = self._arm_extended(a, b) or self._arm_extended(b, a)
        if not arm_ext:
            return None

        # 确定进攻/防守方
        if a.has_ball:
            offense, defense = a, b
        elif b.has_ball:
            offense, defense = b, a
        else:
            offense, defense = None, None

        # 检测规则
        checks = [
            ("left_wrist",    "left_shoulder",  1.2, "BlockingFoul"),
            ("right_wrist",   "right_shoulder", 1.2, "BlockingFoul"),
            ("left_wrist",    "right_shoulder", 1.2, "BlockingFoul"),
            ("right_wrist",   "left_shoulder",  1.2, "BlockingFoul"),
            ("left_elbow",    "left_shoulder",  1.0, "ContactFoul"),
            ("right_elbow",   "right_shoulder", 1.0, "ContactFoul"),
            ("left_wrist",    "left_hip",       0.9, "HoldingFoul"),
            ("right_wrist",   "right_hip",      0.9, "HoldingFoul"),
            ("left_wrist",    "right_hip",      0.9, "HoldingFoul"),
            ("right_wrist",   "left_hip",       0.9, "HoldingFoul"),
            ("left_shoulder", "right_shoulder", 0.85,"PushFoul"),
            ("right_shoulder","left_shoulder",  0.85,"PushFoul"),
            ("left_wrist",    "left_elbow",     0.8, "HandCheckFoul"),
            ("right_wrist",   "right_elbow",    0.8, "HandCheckFoul"),
        ]

        best_score = 0.0
        min_dist   = float("inf")
        foul_type  = "ContactFoul"

        for kp_a, kp_b, weight, ftype in checks:
            d    = a.dist_to(kp_a, b, kp_b)
            norm = d / (ref_h * 0.15)
            s    = max(0.0, 1.0 - norm) * weight
            if s > best_score:
                best_score = s
                min_dist   = d
                foul_type  = ftype

        composite = 0.45 * min(iou * 4, 1.0) + 0.55 * min(best_score, 1.0)
        if composite < self.foul_threshold * 0.6:
            return None

        # 用进攻/防守身份细化犯规类型
        # Charge：进攻方身体撞防守方（进攻方运动中）
        # Block：防守方手臂阻挡进攻方
        if offense and defense:
            off_vel = np.sqrt(sum(v**2 for v in self._get_velocity(offense.track_id)))
            def_vel = np.sqrt(sum(v**2 for v in self._get_velocity(defense.track_id)))
            if foul_type == "BlockingFoul":
                # 如果进攻方速度远大于防守方，更可能是 Charge
                if off_vel > def_vel * 1.8 and off_vel > 3.0:
                    foul_type = "ChargeFoul"

        severity = "high" if composite > 0.75 else "medium" if composite > 0.52 else "low"
        ball_str = f" 持球:{ball.holder_id}" if ball.detected else ""
        detail   = (f"IoU {iou:.2f} 距离{min_dist:.0f}px"
                    f"{ball_str} "
                    f"进攻P{offense.track_id if offense else '?'}"
                    f" 防守P{defense.track_id if defense else '?'}")

        return ViolationEvent(
            frame_number   = int(frame_idx),
            timestamp_sec  = float(round(timestamp, 3)),
            violation_type = foul_type,
            severity       = severity,
            score          = float(round(composite, 3)),
            player_ids     = [int(a.track_id), int(b.track_id)],
            penalty        = PENALTY_MAP.get(foul_type, "待裁判确认"),
            detail         = detail,
            is_candidate   = composite >= self.foul_threshold,
            ball_involved  = ball.detected,
            offense_id     = int(offense.track_id) if offense else -1,
            defense_id     = int(defense.track_id) if defense else -1,
        )

    # ── Travel 检测 ─────────────────────────────────────────────

    def _travel(self, p: PlayerPose, ball: BallState,
                frame_idx: int, timestamp: float):
        # 只对持球或刚刚持球的球员检测走步
        if not p.has_ball:
            return None

        la = p.kp("left_ankle")
        ra = p.kp("right_ankle")
        if la is None or ra is None:
            return None

        pid = p.track_id
        if pid not in self._ankle_history:
            self._ankle_history[pid] = deque(maxlen=10)
            self._step_counts[pid]   = 0

        history = self._ankle_history[pid]
        history.append((float(la[1]), float(ra[1])))

        if len(history) < 3:
            return None

        step_thr = p.height * 0.04
        prev_la, prev_ra = list(history)[-2]
        curr_la, curr_ra = list(history)[-1]

        if abs(curr_la-prev_la) > step_thr or abs(curr_ra-prev_ra) > step_thr:
            self._step_counts[pid] += 1
        else:
            h = list(history)
            if (abs(h[-1][0]-h[-3][0]) < step_thr and
                    abs(h[-1][1]-h[-3][1]) < step_thr):
                self._step_counts[pid] = 0

        steps = self._step_counts[pid]
        if steps >= 3:
            self._step_counts[pid] = 0
            score    = float(min(0.5 + steps * 0.05, 0.9))
            severity = "high" if score > 0.75 else "medium"
            return ViolationEvent(
                frame_number   = int(frame_idx),
                timestamp_sec  = float(round(timestamp, 3)),
                violation_type = "Travel",
                severity       = severity,
                score          = round(score, 3),
                player_ids     = [int(pid)],
                penalty        = PENALTY_MAP["Travel"],
                detail         = f"持球走步 连续{steps}步",
                is_candidate   = score >= self.foul_threshold,
                ball_involved  = True,
                offense_id     = int(pid),
                defense_id     = -1,
            )
        return None

    # ── 辅助函数 ────────────────────────────────────────────────

    def _is_moving(self, track_id, thr=1.5):
        hist = self._pose_history.get(track_id)
        if not hist or len(hist) < 3:
            return True
        pos = list(hist)
        total = sum(
            np.sqrt((pos[k][0]-pos[k-1][0])**2 + (pos[k][1]-pos[k-1][1])**2)
            for k in range(1, len(pos))
        )
        return total > thr

    def _get_velocity(self, track_id) -> tuple:
        hist = self._pose_history.get(track_id)
        if not hist or len(hist) < 2:
            return (0.0, 0.0)
        pos = list(hist)
        n   = len(pos) - 1
        return ((pos[-1][0]-pos[0][0])/n, (pos[-1][1]-pos[0][1])/n)

    def _arm_extended(self, attacker: PlayerPose, victim: PlayerPose) -> bool:
        v_sh = victim.kp("left_shoulder")
        if v_sh is None:
            v_sh = victim.kp("right_shoulder")
        if v_sh is None:
            return False
        for side in ["left", "right"]:
            w = attacker.kp(f"{side}_wrist")
            e = attacker.kp(f"{side}_elbow")
            if w is None or e is None:
                continue
            dw = float(np.sqrt((w[0]-v_sh[0])**2 + (w[1]-v_sh[1])**2))
            de = float(np.sqrt((e[0]-v_sh[0])**2 + (e[1]-v_sh[1])**2))
            if dw < de * 0.85:
                return True
        return False

    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0],b[0]); iy1 = max(a[1],b[1])
        ix2 = min(a[2],b[2]); iy2 = min(a[3],b[3])
        inter = max(0,ix2-ix1)*max(0,iy2-iy1)
        ua = (a[2]-a[0])*(a[3]-a[1])
        ub = (b[2]-b[0])*(b[3]-b[1])
        union = ua+ub-inter
        return float(inter/union) if union > 0 else 0.0


# ── 主流水线 ──────────────────────────────────────────────────────

class FoulDetectorPipeline:
    def __init__(self, yolo_model="yolo26s-pose.pt", yolo_conf=0.5,
                 foul_threshold=0.4, contact_px=60.0, fps_sample=5,
                 ball_model=None, ball_hold_px=120):
        if not YOLO_AVAILABLE:
            raise RuntimeError("ultralytics not installed")

        print(f"[Pipeline] 加载姿态模型: {yolo_model}")
        self.pose_model    = YOLO(yolo_model)
        self.yolo_conf     = yolo_conf
        self.fps_sample    = fps_sample

        self.tracker       = PlayerTracker(iou_threshold=0.35, max_lost=10)
        self.ball_detector = BallDetector(ball_model)
        self.engine        = RefereeEngine(foul_threshold, contact_px, ball_hold_px)

        print("[Pipeline] 初始化完成（YOLO Pose + IoU 追踪 + 球检测）")

    def _extract_poses(self, frame: np.ndarray) -> list:
        res = self.pose_model(frame, verbose=False, conf=self.yolo_conf)[0]
        if res.keypoints is None or res.boxes is None:
            return []

        kpts  = res.keypoints.data.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        raw_boxes = []
        raw_kpts  = []
        for kp, box, conf in zip(kpts, boxes, confs):
            if conf >= self.yolo_conf:
                raw_boxes.append(tuple(box.tolist()))
                raw_kpts.append(kp)

        # 追踪器分配稳定 ID
        track_ids = self.tracker.update(raw_boxes)

        poses = []
        for tid, kp, box in zip(track_ids, raw_kpts, raw_boxes):
            poses.append(PlayerPose(track_id=tid, keypoints=kp, bbox=box))
        return poses

    def process_video(self, video_path, output_dir="results", annotate=True):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开: {video_path}")

        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration     = total_frames / fps
        sample_every = max(1, int(fps / self.fps_sample))

        print(f"[Pipeline] {width}x{height} {fps:.1f}fps {duration:.1f}s {total_frames}帧")

        writer   = None
        out_path = None
        if annotate:
            out_path = str(Path(output_dir)/"annotated_output.mp4")
            writer   = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        all_events = []
        frame_idx  = 0
        processed  = 0
        t0         = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()
            if frame_idx % sample_every == 0:
                ts    = frame_idx / fps
                poses = self._extract_poses(frame)
                ball  = self.ball_detector.detect(frame)
                events = self.engine.analyze(poses, ball, frame_idx, ts)
                all_events.extend(events)
                processed += 1

                if annotate:
                    annotated = self._annotate(frame, poses, ball, events)

                if processed % 30 == 0:
                    pct = frame_idx / total_frames * 100
                    print(f"  [{pct:5.1f}%] 帧{frame_idx} "
                          f"事件:{len(all_events)} {time.time()-t0:.0f}s")

            if writer:
                writer.write(annotated)
            frame_idx += 1

        cap.release()
        if writer:
            writer.release()

        segments = self._cluster(all_events)
        result   = {
            "video": {
                "path": video_path, "fps": round(fps, 2),
                "width": width, "height": height,
                "total_frames": total_frames, "duration_sec": round(duration, 2),
            },
            "analysis": {
                "frames_sampled":       int(processed),
                "total_contact_events": int(len(all_events)),
                "foul_candidates":      int(sum(1 for e in all_events if e.is_candidate)),
            },
            "contact_timestamps": [
                {
                    "frame_number":    int(e.frame_number),
                    "timestamp_sec":   float(e.timestamp_sec),
                    "contact_type":    str(e.violation_type),
                    "severity":        str(e.severity),
                    "contact_score":   float(e.score),
                    "players":         [int(p) for p in e.player_ids],
                    "penalty":         str(e.penalty),
                    "detail":          str(e.detail),
                    "is_foul_candidate": bool(e.is_candidate),
                    "ball_involved":   bool(e.ball_involved),
                    "offense_player":  int(e.offense_id),
                    "defense_player":  int(e.defense_id),
                }
                for e in all_events
            ],
            "foul_segments": segments,
            "output_video":  out_path,
        }

        json_path = str(Path(output_dir)/"foul_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"\n[Pipeline] 完成  事件:{len(all_events)}"
              f"  候选:{result['analysis']['foul_candidates']}")
        return result

    def _annotate(self, frame, poses, ball: BallState, events) -> np.ndarray:
        out = frame.copy()

        # 画篮球
        if ball.detected:
            cx, cy = int(ball.center[0]), int(ball.center[1])
            r = max(5, int(ball.radius))
            cv2.circle(out, (cx, cy), r, (0, 140, 255), 2)
            if ball.holder_id >= 0:
                cv2.putText(out, f"Ball→P{ball.holder_id}",
                            (cx+r+4, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 140, 255), 1)

        # 画球员
        for p in poses:
            x1,y1,x2,y2 = [int(v) for v in p.bbox]
            color = (0, 200, 80) if p.has_ball else (180, 180, 180)
            cv2.rectangle(out, (x1,y1),(x2,y2), color, 2 if p.has_ball else 1)
            label = f"P{p.track_id}"
            if p.has_ball:
                label += " [BALL]"
            elif p.is_offense:
                label += " [OFF]"
            cv2.putText(out, label, (x1, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            for idx in KP.values():
                kp = p.keypoints[idx]
                if float(kp[2]) > 0.3:
                    cv2.circle(out, (int(kp[0]),int(kp[1])), 3, (0,255,100), -1)

        # 画违规提示
        for e in events:
            if not e.is_candidate:
                continue
            col = (0,0,220) if e.severity=="high" else (0,140,255)
            cv2.putText(out, f"{e.violation_type} {e.score:.2f} | {e.penalty}",
                        (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            if e.severity == "high":
                cv2.rectangle(out, (4,4),
                              (frame.shape[1]-4, frame.shape[0]-4), col, 3)
        return out

    def _cluster(self, events, gap=0.5):
        deduped = {}
        for e in events:
            if not e.is_candidate:
                continue
            key = (e.frame_number, tuple(sorted(e.player_ids)))
            if key not in deduped or e.score > deduped[key].score:
                deduped[key] = e
        cands = sorted(deduped.values(), key=lambda e: e.timestamp_sec)
        if not cands:
            return []

        contact_c  = [e for e in cands if e.violation_type in CONTACT_VIOLATION_TYPES]
        movement_c = [e for e in cands if e.violation_type in MOVEMENT_VIOLATION_TYPES]

        segs = []
        for group_cands in [contact_c, movement_c]:
            if not group_cands:
                continue
            group = [group_cands[0]]
            for e in group_cands[1:]:
                if e.timestamp_sec - group[-1].timestamp_sec <= gap:
                    group.append(e)
                else:
                    segs.append(self._seg(group))
                    group = [e]
            segs.append(self._seg(group))

        segs.sort(key=lambda s: s["start_sec"])
        return segs

    @staticmethod
    def _seg(g):
        peak = max(e.score for e in g)
        sc   = {"high":0,"medium":0,"low":0}
        for e in g: sc[e.severity] += 1
        dom  = max(sc, key=sc.get)
        types = list({e.violation_type for e in g})
        off_ids = list({e.offense_id for e in g if e.offense_id >= 0})
        def_ids = list({e.defense_id for e in g if e.defense_id >= 0})
        return {
            "start_sec":     float(round(max(0, g[0].timestamp_sec-0.5), 2)),
            "end_sec":       float(round(g[-1].timestamp_sec+0.5, 2)),
            "duration_sec":  float(round(g[-1].timestamp_sec-g[0].timestamp_sec+1, 2)),
            "peak_score":    float(round(peak, 3)),
            "severity":      str(dom),
            "contact_types": [str(t) for t in types],
            "event_count":   int(len(g)),
            "foul_likely":   bool(peak >= 0.6),
            "penalty":       str(PENALTY_MAP.get(types[0], "待裁判确认")),
            "offense_players": [int(x) for x in off_ids],
            "defense_players": [int(x) for x in def_ids],
        }


# ── CLI ───────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="AI Basketball Referee v2.0")
    p.add_argument("--video",           required=True)
    p.add_argument("--output",          default="results")
    p.add_argument("--model",           default="yolo26s-pose.pt")
    p.add_argument("--ball-model",      default=None, help="篮球检测模型路径（可选）")
    p.add_argument("--yolo-conf",       type=float, default=0.5)
    p.add_argument("--foul-threshold",  type=float, default=0.4)
    p.add_argument("--contact-px",      type=float, default=60.0)
    p.add_argument("--ball-hold-px",    type=float, default=120.0)
    p.add_argument("--fps-sample",      type=int,   default=5)
    p.add_argument("--no-annotate",     action="store_true")
    args = p.parse_args()

    pipeline = FoulDetectorPipeline(
        yolo_model    = args.model,
        yolo_conf     = args.yolo_conf,
        foul_threshold= args.foul_threshold,
        contact_px    = args.contact_px,
        fps_sample    = args.fps_sample,
        ball_model    = args.ball_model,
        ball_hold_px  = args.ball_hold_px,
    )
    result = pipeline.process_video(args.video, args.output, not args.no_annotate)

    print("\n" + "="*55)
    print("检测结果")
    print("="*55)
    for i, seg in enumerate(result["foul_segments"], 1):
        flag = "⚠" if seg["foul_likely"] else " "
        off  = seg.get("offense_players", [])
        defe = seg.get("defense_players", [])
        print(f"{flag} #{i}: {seg['start_sec']}s-{seg['end_sec']}s "
              f"| {seg['contact_types']} "
              f"| 进攻P{off} 防守P{defe} "
              f"| {seg['penalty']}")

if __name__ == "__main__":
    main()
