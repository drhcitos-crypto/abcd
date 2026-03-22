"""
犯规片段标注工具
用法: python annotate.py --video game.mp4
操作:
  空格      → 播放/暂停
  F         → 标记犯规开始（依次框选球员A、B，选犯规方，选类型）
  G         → 标记犯规结束（保存）
  N         → 标记正常接触（前后各1秒）
  ← →       → 快退/快进5秒
  Q         → 退出并保存
"""

import cv2
import json
import argparse
import os
from pathlib import Path

FOUL_TYPES = {
    '1': 'Hold',
    '2': 'Push',
    '3': 'Block',
    '4': 'Charge',
    '5': 'HandCheck',
    '6': 'Unsportsmanlike',
    '7': 'Technical',
    '8': 'IllegalUseOfHands',
    '9': 'Other',
}


# ── 鼠标框选工具 ──────────────────────────────────────────────────
def select_roi_labeled(window, frame, prompt):
    """让用户在画面上框选一个区域，返回 (x1,y1,x2,y2) 或 None"""
    clone = frame.copy()
    # 顶部提示横幅
    cv2.rectangle(clone, (0, 0), (clone.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(clone, prompt, (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
    cv2.putText(clone, "拖动鼠标框选  |  ESC取消",
                (clone.shape[1] - 320, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)
    cv2.imshow(window, clone)

    roi = cv2.selectROI(window, clone, fromCenter=False, showCrosshair=True)
    cv2.setMouseCallback(window, lambda *a: None)  # 重置鼠标回调

    if roi == (0, 0, 0, 0):
        return None
    x, y, rw, rh = roi
    return (int(x), int(y), int(x + rw), int(y + rh))


def annotate(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    fps      = cap.get(cv2.CAP_PROP_FPS) or 30
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps

    # 标注结果保存到 labels/ 文件夹
    labels_dir = Path(__file__).parent / "labels"
    labels_dir.mkdir(exist_ok=True)
    out_path = labels_dir / (Path(video_path).stem + "_labels.json")
    labels = []
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            labels = json.load(f)
        print(f"[已加载] {len(labels)} 条已有标注")

    # 当前犯规标注的临时状态
    foul_start    = None
    foul_type     = None
    foul_player_a = None   # 球员A的框 (x1,y1,x2,y2)
    foul_player_b = None   # 球员B的框
    fouler        = None   # 'A' or 'B'

    playing   = False
    frame_idx = 0

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        print(f"[保存] {len(labels)} 条标注 → {out_path}")

    def sec_to_str(sec):
        m = int(sec // 60)
        s = sec % 60
        return f"{m}:{s:05.2f}"

    def reset_foul_state():
        nonlocal foul_start, foul_type, foul_player_a, foul_player_b, fouler
        foul_start = foul_type = foul_player_a = foul_player_b = fouler = None

    print(f"\n视频: {video_path}")
    print(f"时长: {sec_to_str(duration)}  |  FPS: {fps:.1f}  |  分辨率: {w}x{h}")
    print("\n快捷键:")
    print("  空格   播放/暂停")
    print("  F      标记犯规（框选球员A → 球员B → 选犯规方 → 选类型）")
    print("  G      标记犯规结束并保存")
    print("  N      标记正常接触（前后各1秒）")
    print("  ← →   快退/快进5秒")
    print("  Q      退出并保存\n")

    cv2.namedWindow("标注工具", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("标注工具", min(w, 1280), min(h, 720))

    # 读第一帧确认视频可用
    ret, frame = cap.read()
    if not ret or frame is None:
        print("[错误] 无法读取视频")
        cap.release()
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    last_good_frame = frame.copy()

    while True:
        # ── 读帧 ──
        if playing:
            ret, frame = cap.read()
            if not ret or frame is None:
                playing = False
                frame = last_good_frame.copy()
                cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
            else:
                frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                last_good_frame = frame.copy()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                frame = last_good_frame.copy()
            else:
                last_good_frame = frame.copy()

        current_sec = frame_idx / fps
        overlay = frame.copy()

        # ── 进度条 ──
        bar_w = int((current_sec / duration) * w)
        cv2.rectangle(overlay, (0, h - 6), (w, h), (40, 40, 40), -1)
        cv2.rectangle(overlay, (0, h - 6), (bar_w, h), (249, 115, 22), -1)
        for lb in labels:
            bx1 = int((lb["start_sec"] / duration) * w)
            bx2 = int((lb["end_sec"]   / duration) * w)
            color = (0, 0, 220) if lb["label"] == "foul" else (0, 200, 100)
            cv2.rectangle(overlay, (bx1, h - 6), (max(bx1 + 2, bx2), h), color, -1)

        # ── 顶部状态栏 ──
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        status = "▶" if playing else "⏸"
        time_str = f"{sec_to_str(current_sec)} / {sec_to_str(duration)}"
        cv2.putText(overlay, f"{status} {time_str}",
                    (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 犯规进行中：显示当前步骤
        if foul_start is not None:
            step = ""
            if foul_player_a is None:
                step = "等待按G结束..."
            elif foul_player_b is None:
                step = "已框A，等待按G结束..."
            elif fouler is None:
                step = "已框A+B，等待按G结束..."
            elif foul_type is None:
                step = "已选犯规方，等待按G结束..."
            cv2.putText(overlay,
                        f"[犯规进行中] 开始:{sec_to_str(foul_start)}  {step}",
                        (w // 3, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

        # 已框选的球员框显示在画面上
        if foul_player_a:
            ax1, ay1, ax2, ay2 = foul_player_a
            cv2.rectangle(overlay, (ax1, ay1), (ax2, ay2), (255, 100, 0), 2)
            cv2.putText(overlay, "A", (ax1, ay1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)
        if foul_player_b:
            bx1, by1, bx2, by2 = foul_player_b
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 100, 255), 2)
            cv2.putText(overlay, "B", (bx1, by1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        # 右上角计数
        foul_count   = sum(1 for lb in labels if lb["label"] == "foul")
        normal_count = sum(1 for lb in labels if lb["label"] == "no_foul")
        cv2.putText(overlay, f"犯规:{foul_count} 正常:{normal_count}",
                    (w - 200, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (249, 115, 22), 2)

        cv2.imshow("标注工具", overlay)

        # ── 按键 ──
        wait = 1 if playing else 30
        key  = cv2.waitKey(wait) & 0xFF

        # Q / ESC → 退出
        if key == ord('q') or key == 27:
            save()
            break

        # 空格 → 播放/暂停
        elif key == ord(' '):
            playing = not playing

        # F → 开始犯规标注流程
        elif key == ord('f') or key == ord('F'):
            playing = False
            reset_foul_state()
            foul_start = current_sec
            print(f"\n[犯规标注开始] 时间: {sec_to_str(current_sec)}")

            # Step 1: 框选球员A
            print("Step 1: 请在画面中框选「球员A」（犯规发起方或受害方之一）")
            roi_a = select_roi_labeled("标注工具", last_good_frame,
                                       "Step 1/3  框选球员 A（橙框）")
            if roi_a is None:
                print("  [取消]")
                reset_foul_state()
                continue
            foul_player_a = roi_a
            print(f"  球员A框: {roi_a}")

            # Step 2: 框选球员B
            print("Step 2: 请在画面中框选「球员B」（另一方）")
            # 在当前帧上叠加A的框再让用户框B
            frame_with_a = last_good_frame.copy()
            ax1, ay1, ax2, ay2 = roi_a
            cv2.rectangle(frame_with_a, (ax1, ay1), (ax2, ay2), (255, 100, 0), 2)
            cv2.putText(frame_with_a, "A", (ax1, ay1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)
            roi_b = select_roi_labeled("标注工具", frame_with_a,
                                       "Step 2/3  框选球员 B（蓝框）")
            if roi_b is None:
                print("  [取消]")
                reset_foul_state()
                continue
            foul_player_b = roi_b
            print(f"  球员B框: {roi_b}")

            # Step 3: 选谁犯规
            print("Step 3: 谁是犯规方？按 A 或 B 选择，ESC取消")
            while True:
                k3 = cv2.waitKey(0) & 0xFF
                if k3 in (ord('a'), ord('A')):
                    fouler = 'A'
                    print("  犯规方: 球员A")
                    break
                elif k3 in (ord('b'), ord('B')):
                    fouler = 'B'
                    print("  犯规方: 球员B")
                    break
                elif k3 == 27:
                    print("  [取消]")
                    reset_foul_state()
                    break

            if fouler is None:
                continue

            # Step 4: 选犯规类型
            print("\nStep 4: 选择犯规类型：")
            for k, v in FOUL_TYPES.items():
                print(f"  {k} → {v}")
            print("ESC → 取消")
            while True:
                k4 = cv2.waitKey(0) & 0xFF
                ch = chr(k4) if k4 < 128 else ''
                if ch in FOUL_TYPES:
                    foul_type = FOUL_TYPES[ch]
                    print(f"  犯规类型: {foul_type}")
                    break
                elif k4 == 27:
                    print("  [取消]")
                    reset_foul_state()
                    break

            if foul_type:
                print(f"\n[就绪] 开始:{sec_to_str(foul_start)}  犯规方:{fouler}  类型:{foul_type}")
                print("现在按 G 标记犯规结束时间并保存")

        # G → 犯规结束，保存
        elif key == ord('g') or key == ord('G'):
            if foul_start is None:
                print("[提示] 请先按 F 开始标注")
            elif foul_player_a is None or foul_player_b is None:
                print("[提示] 还没有框选球员，请重新按 F")
            elif fouler is None:
                print("[提示] 还没有选择犯规方，请重新按 F")
            elif foul_type is None:
                print("[提示] 还没有选择犯规类型，请重新按 F")
            else:
                fouler_box   = foul_player_a if fouler == 'A' else foul_player_b
                victim_box   = foul_player_b if fouler == 'A' else foul_player_a
                entry = {
                    "video":       str(Path(video_path).resolve()),
                    "label":       "foul",
                    "foul_type":   foul_type,
                    "fouler":      fouler,
                    "fouler_box":  fouler_box,
                    "victim_box":  victim_box,
                    "start_sec":   round(foul_start, 2),
                    "end_sec":     round(current_sec, 2),
                    "duration":    round(current_sec - foul_start, 2),
                    "note":        "",
                }
                labels.append(entry)
                print(f"[✓ 犯规] {sec_to_str(foul_start)} → {sec_to_str(current_sec)}"
                      f"  犯规方:{fouler}  类型:{foul_type}  ({entry['duration']:.1f}s)")
                reset_foul_state()
                save()

        # N → 正常接触（框选两名球员，从当前时刻往后1秒）
        elif key == ord('n') or key == ord('N'):
            playing = False
            print("\n[正常接触] 框选两名球员，按 ENTER 确认，按 C 取消")
            roi_a = select_roi_labeled("标注工具", last_good_frame,
                                       "正常接触  框选球员 A  |  ENTER确认  C取消")
            if roi_a is None:
                print("  [取消]")
                continue
            frame_with_a = last_good_frame.copy()
            ax1, ay1, ax2, ay2 = roi_a
            cv2.rectangle(frame_with_a, (ax1, ay1), (ax2, ay2), (255, 100, 0), 2)
            cv2.putText(frame_with_a, "A", (ax1, ay1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)
            roi_b = select_roi_labeled("标注工具", frame_with_a,
                                       "正常接触  框选球员 B  |  ENTER确认  C取消")
            if roi_b is None:
                print("  [取消]")
                continue
            start = round(current_sec, 2)
            end   = round(min(duration, current_sec + 1), 2)
            entry = {
                "video":        str(Path(video_path).resolve()),
                "label":        "no_foul",
                "foul_type":    None,
                "fouler":       None,
                "fouler_box":   None,
                "victim_box":   None,
                "player_a_box": roi_a,
                "player_b_box": roi_b,
                "start_sec":    start,
                "end_sec":      end,
                "duration":     round(end - start, 2),
                "note":         "normal_contact",
            }
            labels.append(entry)
            print(f"[✓ 正常] {sec_to_str(start)} → {sec_to_str(end)}")
            save()

        # ← 快退5秒
        elif key == 81 or key == ord('a') and foul_start is None:
            frame_idx = max(0, frame_idx - int(fps * 5))
            playing = False

        # → 快进5秒
        elif key == 83 or key == ord('d') and foul_start is None:
            frame_idx = min(total - 1, frame_idx + int(fps * 5))
            playing = False

    cap.release()
    cv2.destroyAllWindows()
    foul_count   = sum(1 for l in labels if l['label'] == 'foul')
    normal_count = sum(1 for l in labels if l['label'] == 'no_foul')
    print(f"\n完成！标注文件: {out_path}")
    print(f"共 {len(labels)} 条：犯规 {foul_count} 条，正常 {normal_count} 条")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="犯规片段标注工具")
    parser.add_argument("--video", required=True, help="视频路径")
    args = parser.parse_args()
    annotate(args.video)
