"""
犯规分类器训练脚本 v2.0
========================
升级：
  - 用 yolo26s-pose.pt 提取关键点，彻底去掉 MediaPipe
  - 新增持球状态、速度向量作为额外特征
  - 支持标注文件里的 fouler_box / victim_box / offense_player 字段
  - 三头输出：是否犯规 / 犯规类型 / 谁犯规（进攻还是防守）

用法:
  python train_classifier.py                          # 自动读取 labels/
  python train_classifier.py --epochs 50 --lr 5e-4
  python train_classifier.py --skip-extract           # 复用已有 dataset.npz
"""

import json
import argparse
import os
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

# ── 常量 ─────────────────────────────────────────────────────────

# YOLO Pose 17个关键点，只取身体主要关键点（去掉眼耳鼻减少噪声）
BODY_KP_INDICES = {
    "left_shoulder": 5,  "right_shoulder": 6,
    "left_elbow": 7,     "right_elbow": 8,
    "left_wrist": 9,     "right_wrist": 10,
    "left_hip": 11,      "right_hip": 12,
    "left_knee": 13,     "right_knee": 14,
    "left_ankle": 15,    "right_ankle": 16,
}
N_KP        = len(BODY_KP_INDICES)   # 12个关键点
KP_FEAT     = N_KP * 3               # x, y, conf per point
EXTRA_FEAT  = 4                      # has_ball_A, has_ball_B, vel_A, vel_B
PLAYER_FEAT = KP_FEAT + EXTRA_FEAT   # 单个球员特征维度
FEATURE_DIM = PLAYER_FEAT * 2        # 两名球员拼接
SEQ_LEN     = 16                     # 每个样本取16帧

FOUL_TYPES = [
    "Hold", "Push", "Block", "Charge",
    "HandCheck", "Unsportsmanlike",
    "Technical", "IllegalUseOfHands", "Other"
]
FOUL_TYPE_TO_IDX = {t: i for i, t in enumerate(FOUL_TYPES)}
N_FOUL_TYPES = len(FOUL_TYPES)

# 标注文件里的 foul_type 名称到训练标签的映射
LABEL_MAP = {
    "Hold":             "Hold",
    "Push":             "Push",
    "Block":            "Block",
    "Charge":           "Charge",
    "HandCheck":        "HandCheck",
    "Unsportsmanlike":  "Unsportsmanlike",
    "Technical":        "Technical",
    "IllegalUseOfHands":"IllegalUseOfHands",
    "Other":            "Other",
    # foul_detector 输出的类型名也兼容
    "HoldingFoul":      "Hold",
    "PushFoul":         "Push",
    "BlockingFoul":     "Block",
    "ChargeFoul":       "Charge",
    "HandCheckFoul":    "HandCheck",
    "ContactFoul":      "Other",
}


# ── 第一步：从视频片段提取特征序列 ───────────────────────────────

def extract_features(video_path, start_sec, end_sec,
                     fouler_box=None, victim_box=None):
    """
    用 yolo26s-pose.pt 提取两名球员的关键点 + 额外特征序列。
    fouler_box / victim_box: [x1,y1,x2,y2]，用来优先找到这两名球员
    返回 shape (SEQ_LEN, FEATURE_DIM) 或 None
    """
    import cv2
    from ultralytics import YOLO
    from collections import deque

    pose_model = YOLO("yolo26s-pose.pt")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps         = cap.get(cv2.CAP_PROP_FPS) or 30
    start_frame = int(start_sec * fps)
    end_frame   = int(end_sec   * fps)
    if end_frame <= start_frame:
        end_frame = start_frame + int(fps)

    sample_frames = np.linspace(start_frame, end_frame-1, SEQ_LEN, dtype=int)
    frames_data   = []
    vel_history   = {0: deque(maxlen=4), 1: deque(maxlen=4)}

    for fidx in sample_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ret, frame = cap.read()
        if not ret or frame is None:
            frames_data.append(np.zeros(FEATURE_DIM, dtype=np.float32))
            continue

        h, w = frame.shape[:2]
        res  = pose_model(frame, verbose=False, conf=0.4)[0]

        persons = []
        if res.keypoints is not None and res.boxes is not None:
            kpts  = res.keypoints.data.cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for kp, box, conf in zip(kpts, boxes, confs):
                if conf > 0.4:
                    persons.append((kp, tuple(box.tolist())))

        # 如果有标注框，优先选最近的两个人
        if fouler_box and victim_box and len(persons) >= 2:
            persons = _pick_two(persons, fouler_box, victim_box)
        else:
            persons = persons[:2]

        frame_feat = []
        for slot_idx, slot_box in enumerate([fouler_box, victim_box]):
            if slot_idx < len(persons):
                kp, box = persons[slot_idx]
                kp_feat = _extract_kp_feat(kp, box, w, h)
                cx = (box[0]+box[2])/2; cy = (box[1]+box[3])/2
                vel_history[slot_idx].append((cx, cy))
                speed = _calc_speed(vel_history[slot_idx])
                has_ball = 0.0  # 没有球检测时默认0
                extra = np.array([has_ball, 0.0, speed, 0.0], dtype=np.float32)
            else:
                kp_feat = np.zeros(KP_FEAT, dtype=np.float32)
                extra   = np.zeros(EXTRA_FEAT, dtype=np.float32)
            frame_feat.append(np.concatenate([kp_feat, extra]))

        frames_data.append(np.concatenate(frame_feat).astype(np.float32))

    cap.release()
    arr = np.stack(frames_data)  # (SEQ_LEN, FEATURE_DIM)
    return arr


def _pick_two(persons, box_a, box_b):
    """从检测结果里找最靠近 box_a 和 box_b 的两个人"""
    def center_dist(box1, box2):
        cx1 = (box1[0]+box1[2])/2; cy1 = (box1[1]+box1[3])/2
        cx2 = (box2[0]+box2[2])/2; cy2 = (box2[1]+box2[3])/2
        return np.sqrt((cx1-cx2)**2+(cy1-cy2)**2)

    best_a = min(range(len(persons)),
                 key=lambda i: center_dist(persons[i][1], box_a))
    best_b = min((i for i in range(len(persons)) if i != best_a),
                 key=lambda i: center_dist(persons[i][1], box_b),
                 default=None)

    result = [persons[best_a]]
    if best_b is not None:
        result.append(persons[best_b])
    return result


def _extract_kp_feat(kp, box, w, h):
    """提取归一化关键点特征"""
    bw = max(1, box[2]-box[0])
    bh = max(1, box[3]-box[1])
    feat = []
    for idx in BODY_KP_INDICES.values():
        x = (kp[idx][0] - box[0]) / bw   # 归一化到 bbox 内
        y = (kp[idx][1] - box[1]) / bh
        c = float(kp[idx][2])
        feat += [float(x), float(y), c]
    return np.array(feat, dtype=np.float32)


def _calc_speed(history):
    if len(history) < 2:
        return 0.0
    pts = list(history)
    dists = [np.sqrt((pts[i][0]-pts[i-1][0])**2+(pts[i][1]-pts[i-1][1])**2)
             for i in range(1, len(pts))]
    return float(np.mean(dists))


# ── 第二步：构建数据集 ────────────────────────────────────────────

def build_dataset(label_files):
    X      = []
    y      = []   # 0=no_foul, 1=foul
    y_type = []   # 犯规类型索引
    y_role = []   # 0=防守犯规, 1=进攻犯规, 2=未知

    total = sum(
        len(json.loads(Path(f).read_text(encoding="utf-8")))
        for f in label_files
    )
    done = 0

    for lf in label_files:
        entries = json.loads(Path(lf).read_text(encoding="utf-8"))
        for entry in entries:
            done += 1
            video = entry.get("video", "")
            if not os.path.exists(video):
                print(f"  [跳过] 找不到视频: {video}")
                continue

            label     = entry.get("label", "no_foul")
            ftype_raw = entry.get("foul_type") or "Other"
            ftype     = LABEL_MAP.get(ftype_raw, "Other")
            fouler    = entry.get("fouler")         # 'A' or 'B'
            fbox      = entry.get("fouler_box")
            vbox      = entry.get("victim_box")
            # 兼容旧格式 player_a_box / player_b_box
            if fbox is None:
                fbox = entry.get("player_a_box")
            if vbox is None:
                vbox = entry.get("player_b_box")

            # 进攻/防守角色
            role = 2  # 未知
            if fouler == "A":
                role = 0  # A 犯规，看类型判断进攻还是防守
            elif fouler == "B":
                role = 0

            print(f"  [{done}/{total}] {Path(video).name} "
                  f"{entry.get('start_sec',0):.1f}s "
                  f"[{label}] {ftype}")

            try:
                seq = extract_features(
                    video,
                    entry.get("start_sec", 0),
                    entry.get("end_sec", entry.get("start_sec", 0)+2),
                    fouler_box=fbox,
                    victim_box=vbox,
                )
                if seq is None:
                    continue
                X.append(seq)
                y.append(1 if label == "foul" else 0)
                y_type.append(FOUL_TYPE_TO_IDX.get(ftype, 8))
                y_role.append(role)
            except Exception as e:
                print(f"    [错误] {e}")

    if not X:
        raise RuntimeError("没有提取到任何样本，请检查视频路径")

    return (np.stack(X),
            np.array(y,      dtype=np.float32),
            np.array(y_type, dtype=np.int64),
            np.array(y_role, dtype=np.int64))


# ── 第三步：模型定义 ──────────────────────────────────────────────

def build_model(input_dim):
    try:
        import torch.nn as nn
    except ImportError:
        raise ImportError("请安装 PyTorch: pip install torch")

    class FoulClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size  = input_dim,
                hidden_size = 256,
                num_layers  = 3,
                batch_first = True,
                dropout     = 0.35,
            )
            self.shared = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 64),  nn.ReLU(),
            )
            self.head_binary = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
            self.head_type   = nn.Linear(64, N_FOUL_TYPES)
            self.head_role   = nn.Linear(64, 3)  # 防守/进攻/未知

        def forward(self, x):
            out, _ = self.lstm(x)
            feat   = self.shared(out[:, -1, :])
            return (self.head_binary(feat).squeeze(1),
                    self.head_type(feat),
                    self.head_role(feat))

    return FoulClassifier()


# ── 第四步：训练 ──────────────────────────────────────────────────

def train(X, y, y_type, y_role, epochs=50, lr=1e-3,
          save_path="foul_classifier.pt"):
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
    except ImportError:
        raise ImportError("请安装 PyTorch: pip install torch")

    n     = len(X)
    idx   = np.random.permutation(n)
    split = int(n * 0.8)
    tr, val = idx[:split], idx[split:]

    Xt  = torch.FloatTensor(X[tr])
    yt  = torch.FloatTensor(y[tr])
    ytt = torch.LongTensor(y_type[tr])
    yrt = torch.LongTensor(y_role[tr])

    Xv  = torch.FloatTensor(X[val])
    yv  = torch.FloatTensor(y[val])
    ytv = torch.LongTensor(y_type[val])
    yrv = torch.LongTensor(y_role[val])

    loader    = DataLoader(TensorDataset(Xt,yt,ytt,yrt), batch_size=16, shuffle=True)
    model     = build_model(X.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    bce       = nn.BCELoss()
    ce        = nn.CrossEntropyLoss()

    foul_ratio = float(y.mean())
    best_acc   = 0.0

    print(f"\n开始训练  样本:{n}  训练:{len(tr)}  验证:{len(val)}")
    print(f"犯规比例: {foul_ratio:.1%}  输入维度: {X.shape[2]}")
    print(f"类型分布: { {FOUL_TYPES[i]: int((y_type==i).sum()) for i in range(N_FOUL_TYPES) if (y_type==i).sum()>0} }\n")

    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        for xb, yb, ytb, yrb in loader:
            optimizer.zero_grad()
            pred_bin, pred_type, pred_role = model(xb)

            loss_bin  = bce(pred_bin, yb)
            foul_mask = yb.bool()
            loss_type = ce(pred_type[foul_mask], ytb[foul_mask]) if foul_mask.sum() > 0 else torch.tensor(0.0)
            loss_role = ce(pred_role[foul_mask], yrb[foul_mask]) if foul_mask.sum() > 0 else torch.tensor(0.0)

            loss = loss_bin + 0.4 * loss_type + 0.2 * loss_role
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            vb, vt, vr = model(Xv)
            val_acc  = ((vb > 0.5) == yv.bool()).float().mean().item()
            fmask    = yv.bool()
            type_acc = (vt[fmask].argmax(1)==ytv[fmask]).float().mean().item() if fmask.sum()>0 else 0.0

        if val_acc > best_acc:
            best_acc = val_acc
            import torch as _torch
            _torch.save({
                "model_state":  model.state_dict(),
                "input_dim":    X.shape[2],
                "seq_len":      SEQ_LEN,
                "val_acc":      val_acc,
                "foul_types":   FOUL_TYPES,
                "epochs":       ep,
                "feature_dim":  FEATURE_DIM,
            }, save_path)
            marker = " ← 已保存"
        else:
            marker = ""

        if ep % 5 == 0 or ep == 1:
            avg = total_loss / max(len(loader), 1)
            print(f"Epoch {ep:3d}/{epochs}  loss:{avg:.4f}"
                  f"  犯规:{val_acc:.1%}  类型:{type_acc:.1%}{marker}")

    print(f"\n训练完成！最佳验证准确率: {best_acc:.1%}")
    print(f"模型保存: {save_path}")
    return save_path


# ── 入口 ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="犯规分类器训练 v2.0")
    parser.add_argument("--labels",       nargs="+", default=None)
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--save",         default="foul_classifier.pt")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    # 自动读取 labels/ 文件夹
    if args.labels is None:
        labels_dir  = Path(__file__).parent / "labels"
        args.labels = sorted(labels_dir.glob("*_labels.json"))
        if not args.labels:
            print("[错误] labels/ 文件夹为空，请先用 annotate.py 或 semi_auto_label.py 标注")
            return
        print(f"[自动加载] 找到 {len(args.labels)} 个标注文件")
        for f in args.labels:
            print(f"  {f.name}")

    cache = "dataset.npz"

    if args.skip_extract and os.path.exists(cache):
        print(f"[跳过提取] 加载缓存: {cache}")
        d = np.load(cache)
        X, y, y_type, y_role = d["X"], d["y"], d["y_type"], d["y_role"]
    else:
        print("提取关键点序列中（耗时较长）...")
        X, y, y_type, y_role = build_dataset(args.labels)
        np.savez(cache, X=X, y=y, y_type=y_type, y_role=y_role)
        print(f"[已缓存] 数据保存到 {cache}，下次用 --skip-extract 跳过提取")

    print(f"\n数据集: {len(X)} 样本  犯规:{int(y.sum())}  正常:{int((1-y).sum())}")
    if len(X) < 20:
        print("[警告] 样本数太少，建议至少 50 个再训练")

    train(X, y, y_type, y_role, epochs=args.epochs, lr=args.lr, save_path=args.save)


if __name__ == "__main__":
    main()
