"""
半自动犯规审核 + 训练闭环
==========================
工作流:
  1. 用检测器自动扫描比赛视频，找出候选接触片段
  2. 逐个回放给人工审核
  3. 审核结果实时保存到 labels/
  4. 可选：审完立即训练分类器

用法:
    python semi_auto_label.py --video game.mp4
    python semi_auto_label.py --video game.mp4 --max-candidates 40 --train-after
    python semi_auto_label.py --video game.mp4 --use-candidate-cache   # 长视频复用上次扫描

审核快捷键:
    y → 是犯规（接着选类型）
    n → 不是犯规（正常接触）
    s → 跳过
    r → 重播片段
    u → 撤销上一条
    q → 退出并保存
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

# 将 backend 加入路径
sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))
from foul_detector import FoulDetectorPipeline

REVIEW_TYPES = {
    "1": "Block",
    "2": "Hold",
    "3": "Push",
    "4": "Charge",
    "5": "HandCheck",
    "6": "Unsportsmanlike",
    "7": "Technical",
    "8": "Travel",
    "9": "IllegalUseOfHands",
    "0": "Other",
}

MODEL_TO_LABEL = {
    "BlockingFoul":    "Block",
    "HoldingFoul":     "Hold",
    "PushFoul":        "Push",
    "ContactFoul":     "HandCheck",
    "Unsportsmanlike": "Unsportsmanlike",
    "Technical":       "Technical",
    "Travel":          "Travel",
}


# ── 工具函数 ──────────────────────────────────────────────────────

def sec_to_str(sec: float) -> str:
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:05.2f}"


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def labels_path(video_path: str) -> Path:
    d = Path(__file__).resolve().parent / "labels"
    d.mkdir(exist_ok=True)
    return d / f"{Path(video_path).stem}_semi_auto_labels.json"


def cache_path(video_path: str) -> Path:
    d = Path(__file__).resolve().parent / "results"
    d.mkdir(exist_ok=True)
    return d / f"{Path(video_path).stem}_candidate_cache.json"


def make_entry(candidate: Dict, label: str, foul_type: Optional[str]) -> dict:
    return {
        "video":      candidate["video"],
        "label":      label,
        "foul_type":  foul_type,
        "fouler":     None,
        "fouler_box": None,
        "victim_box": None,
        "start_sec":  candidate["start_sec"],
        "end_sec":    candidate["end_sec"],
        "duration":   candidate["duration"],
        "note":       f"semi_auto model:{candidate['model_type']} score:{candidate['model_score']:.2f}",
    }


def dedupe(candidates: List[Dict], min_gap: float) -> List[Dict]:
    ordered = sorted(candidates, key=lambda c: (-c["model_score"], c["start_sec"]))
    selected: List[Dict] = []
    for c in ordered:
        if not any(abs(c["start_sec"] - s["start_sec"]) < min_gap for s in selected):
            selected.append(c)
    selected.sort(key=lambda c: c["start_sec"])
    return selected


# ── 第一步：扫描视频，提取候选片段 ───────────────────────────────

def mine_candidates(args) -> List[Dict]:
    cp = cache_path(args.video)
    if args.use_candidate_cache and cp.exists():
        cached = load_json(cp, [])
        if cached:
            print(f"[缓存] 从上次扫描加载 {len(cached)} 个候选片段")
            return cached[: args.max_candidates] if args.max_candidates > 0 else cached

    print(f"[扫描] 开始扫描视频: {args.video}")
    print("      这可能需要几分钟，扫描完结果会缓存，下次直接复用")

    pipeline = FoulDetectorPipeline(
        yolo_model     = args.model,
        yolo_conf      = args.yolo_conf,
        contact_px     = args.contact_px,
        foul_threshold = args.foul_threshold,
        fps_sample     = args.fps_sample,
    )
    result = pipeline.process_video(args.video, output_dir=args.temp_output, annotate=False)

    candidates = []
    duration   = result["video"]["duration_sec"]
    for i, seg in enumerate(result["foul_segments"], 1):
        start = round(max(0.0, seg["start_sec"] - args.pad_before), 2)
        end   = round(min(duration, seg["end_sec"] + args.pad_after), 2)
        candidates.append({
            "candidate_id": i,
            "video":        str(Path(args.video).resolve()),
            "start_sec":    start,
            "end_sec":      end,
            "duration":     round(end - start, 2),
            "model_type":   seg["contact_types"][0] if seg["contact_types"] else "Other",
            "model_score":  seg["peak_score"],
            "penalty":      seg.get("penalty", ""),
        })

    candidates = dedupe(candidates, min_gap=args.min_candidate_gap)
    save_json(cp, candidates)
    print(f"[扫描] 找到 {len(candidates)} 个候选片段，已缓存到 {cp}")
    return candidates[: args.max_candidates] if args.max_candidates > 0 else candidates


# ── 第二步：回放片段 ──────────────────────────────────────────────

def replay_clip(video_path: str, candidate: Dict, speed: float = 1.0) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        return

    fps         = max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0)
    start_frame = max(0, int(candidate["start_sec"] * fps))
    end_frame   = max(start_frame + 1, int(candidate["end_sec"] * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    win = "片段回放"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    delay = max(1, int(1000 / (fps * max(speed, 0.1))))
    for fidx in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok:
            break
        # 顶部信息栏
        header = (
            f"#{candidate['candidate_id']}  "
            f"{sec_to_str(candidate['start_sec'])}-{sec_to_str(candidate['end_sec'])}  "
            f"模型: {candidate['model_type']}  评分: {candidate['model_score']:.2f}  "
            f"罚则: {candidate.get('penalty','')}"
        )
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(frame, header, (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        # 底部提示
        footer = "ESC 停止回放 | 终端输入: y/n/s/r/u/q"
        cv2.rectangle(frame, (0, frame.shape[0]-36), (frame.shape[1], frame.shape[0]), (0,0,0), -1)
        cv2.putText(frame, footer, (10, frame.shape[0]-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow(win, frame)
        if cv2.waitKey(delay) & 0xFF == 27:
            break

    cap.release()


# ── 第三步：人工审核 ──────────────────────────────────────────────

def ask_label(candidate: Dict, stats: Dict) -> dict:
    print("\n" + "─" * 70)
    print(
        f"  片段 #{candidate['candidate_id']}  |  "
        f"{sec_to_str(candidate['start_sec'])} → {sec_to_str(candidate['end_sec'])}  |  "
        f"模型判断: {candidate['model_type']}  评分: {candidate['model_score']:.2f}"
    )
    print(
        f"  进度: 已审 {stats['reviewed']}  已保存 {stats['saved']}  "
        f"犯规 {stats['foul']}  正常 {stats['no_foul']}  跳过 {stats['skipped']}"
    )
    print("  y 犯规  |  n 正常接触  |  r 重播  |  u 撤销上一条  |  s 跳过  |  q 退出")

    while True:
        choice = input("  选择 [y/n/r/u/s/q]: ").strip().lower()
        if choice in {"y", "n", "r", "u", "s", "q"}:
            return _handle_choice(choice, candidate)


def _handle_choice(choice: str, candidate: Dict) -> dict:
    if choice == "q":
        return {"action": "quit"}
    if choice == "s":
        return {"action": "skip"}
    if choice == "r":
        return {"action": "replay"}
    if choice == "u":
        return {"action": "undo"}
    if choice == "n":
        return {"action": "save", "entry": make_entry(candidate, "no_foul", None)}

    # choice == "y" → 选犯规类型
    suggested = MODEL_TO_LABEL.get(candidate["model_type"], "Other")
    print(f"\n  选择犯规类型（模型建议: {suggested}）:")
    for k, v in REVIEW_TYPES.items():
        print(f"    {k} → {v}")
    while True:
        t = input("  输入编号 [0-9]: ").strip()
        if t in REVIEW_TYPES:
            return {"action": "save", "entry": make_entry(candidate, "foul", REVIEW_TYPES[t])}


# ── 第四步：审核主循环 ────────────────────────────────────────────

def review(args, candidates: List[Dict]) -> Tuple[Path, Dict]:
    out_path = labels_path(args.video)
    labels   = load_json(out_path, [])
    history: List[Tuple[Tuple, dict]] = []
    reviewed_spans = {(item["start_sec"], item["end_sec"]) for item in labels}

    stats = {
        "reviewed": 0,
        "saved":    len(labels),
        "foul":     sum(1 for x in labels if x["label"] == "foul"),
        "no_foul":  sum(1 for x in labels if x["label"] == "no_foul"),
        "skipped":  0,
    }

    print(f"\n[审核] 已有 {len(labels)} 条标注  |  本次候选 {len(candidates)} 个")
    print("       视频回放窗口会自动弹出，审核在终端进行\n")

    for candidate in candidates:
        span = (candidate["start_sec"], candidate["end_sec"])
        if span in reviewed_spans:
            continue

        while True:
            replay_clip(args.video, candidate, speed=args.playback_speed)
            decision = ask_label(candidate, stats)
            action   = decision["action"]

            if action == "quit":
                save_json(out_path, labels)
                cv2.destroyAllWindows()
                print(f"\n[退出] 已保存 {len(labels)} 条到 {out_path}")
                return out_path, stats

            if action == "replay":
                continue

            if action == "undo":
                if not history:
                    print("  [提示] 没有可撤销的记录")
                    continue
                last_span, last_entry = history.pop()
                labels.pop()
                reviewed_spans.discard(last_span)
                save_json(out_path, labels)
                stats["saved"]  -= 1
                if last_entry["label"] == "foul":
                    stats["foul"] -= 1
                else:
                    stats["no_foul"] -= 1
                print(f"  [撤销] {last_entry['label']} {last_entry['foul_type']} "
                      f"{sec_to_str(last_entry['start_sec'])}-{sec_to_str(last_entry['end_sec'])}")
                continue

            stats["reviewed"] += 1

            if action == "skip":
                stats["skipped"] += 1
                print("  [跳过]")
                break

            if action == "save":
                entry = decision["entry"]
                labels.append(entry)
                history.append((span, entry))
                reviewed_spans.add(span)
                save_json(out_path, labels)
                stats["saved"] += 1
                if entry["label"] == "foul":
                    stats["foul"] += 1
                    print(f"  [✓ 犯规] {entry['foul_type']}  "
                          f"{sec_to_str(candidate['start_sec'])}-{sec_to_str(candidate['end_sec'])}")
                else:
                    stats["no_foul"] += 1
                    print(f"  [✓ 正常]  "
                          f"{sec_to_str(candidate['start_sec'])}-{sec_to_str(candidate['end_sec'])}")
                break

    cv2.destroyAllWindows()
    save_json(out_path, labels)
    print(f"\n[完成] 审核结束，共 {len(labels)} 条标注保存到 {out_path}")
    return out_path, stats


# ── 第五步：审完即训练 ────────────────────────────────────────────

def train(args, label_path: Path) -> int:
    print("\n[训练] 开始训练分类器...")
    cmd = [
        sys.executable, "train_classifier.py",
        "--labels", str(label_path),
        "--epochs", str(args.epochs),
        "--lr",     str(args.lr),
        "--save",   args.save_model,
    ]
    if args.skip_extract:
        cmd.append("--skip-extract")
    return subprocess.run(cmd, check=False,
                          cwd=str(Path(__file__).resolve().parent)).returncode


# ── CLI ───────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="半自动犯规审核 + 训练闭环")
    p.add_argument("--video",              required=True,   help="完整比赛视频路径")
    p.add_argument("--model",              default="yolo26s-pose.pt", help="YOLO模型")
    p.add_argument("--temp-output",        default="results/_semi_auto")
    p.add_argument("--foul-threshold",     type=float, default=0.40)
    p.add_argument("--contact-px",         type=float, default=60.0)
    p.add_argument("--fps-sample",         type=int,   default=4)
    p.add_argument("--yolo-conf",          type=float, default=0.45)
    p.add_argument("--pad-before",         type=float, default=1.0,  help="片段开头前延伸秒数")
    p.add_argument("--pad-after",          type=float, default=1.0,  help="片段结尾后延伸秒数")
    p.add_argument("--max-candidates",     type=int,   default=30,   help="每次最多审核片段数")
    p.add_argument("--min-candidate-gap",  type=float, default=0.8,  help="候选片段最小间隔秒数")
    p.add_argument("--playback-speed",     type=float, default=1.0,  help="回放速度倍率")
    p.add_argument("--use-candidate-cache",action="store_true", help="复用上次扫描结果（长视频推荐）")
    p.add_argument("--train-after",        action="store_true", help="审核完后立即训练")
    p.add_argument("--epochs",             type=int,   default=15)
    p.add_argument("--lr",                 type=float, default=1e-3)
    p.add_argument("--save-model",         default="foul_classifier.pt")
    p.add_argument("--skip-extract",       action="store_true", help="训练时复用已有dataset.npz")
    args = p.parse_args()

    # 检查视频时长提示
    import cv2 as _cv2
    _cap = _cv2.VideoCapture(args.video)
    _fps = _cap.get(_cv2.CAP_PROP_FPS) or 30
    _frames = int(_cap.get(_cv2.CAP_PROP_FRAME_COUNT))
    _cap.release()
    duration_h = _frames / _fps / 3600
    if duration_h >= 0.5:
        print(f"\n[提示] 视频时长约 {duration_h:.1f} 小时")
        print("       首次扫描会比较慢，建议加 --use-candidate-cache 下次直接复用")
        print(f"       本次最多审核 {args.max_candidates} 个片段（可用 --max-candidates 调整）\n")

    candidates = mine_candidates(args)
    if not candidates:
        print("[提示] 没有找到候选片段，尝试降低 --foul-threshold")
        return

    label_path, stats = review(args, candidates)

    print(f"\n[汇总] 保存:{stats['saved']}  犯规:{stats['foul']}  "
          f"正常:{stats['no_foul']}  跳过:{stats['skipped']}")

    if args.train_after:
        if stats["saved"] < 10:
            print("[警告] 样本数少于10，训练效果会很差，建议先积累更多标注")
        rc = train(args, label_path)
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
