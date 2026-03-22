"""
AI Foul Detector v1 - Local Server
启动: python server.py
访问: http://localhost:5000
"""

import os, uuid, threading, traceback, sys
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory

sys.path.insert(0, str(Path(__file__).parent / "backend"))

# ── 路径全部用绝对路径，避免 cwd 不一致问题 ──
BASE_DIR    = Path(__file__).parent.resolve()
FRONTEND    = BASE_DIR / "frontend"
UPLOAD_DIR  = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2GB 上限

tasks = {}


@app.route("/")
def index():
    return send_from_directory(str(FRONTEND), "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "video" not in request.files:
        return jsonify({"error": "没有收到视频文件"}), 400

    f = request.files["video"]

    # 生成安全文件名（不依赖 secure_filename，避免中文变空）
    task_id  = str(uuid.uuid4())[:8]
    ext      = Path(f.filename).suffix or ".mp4"
    filename = f"{task_id}{ext}"
    video_path = UPLOAD_DIR / filename

    try:
        f.save(str(video_path))
    except Exception as e:
        return jsonify({"error": f"保存视频失败: {e}"}), 500

    foul_threshold = float(request.form.get("foulThreshold", 0.4))
    contact_px     = float(request.form.get("contactPx", 60))
    fps_sample     = int(request.form.get("fpsSample", 5))
    yolo_conf      = float(request.form.get("yoloConf", 0.5))

    output_dir = RESULTS_DIR / task_id
    output_dir.mkdir(exist_ok=True)

    tasks[task_id] = {
        "status": "running", "progress": 0,
        "message": "初始化…", "result": None, "error": None,
    }

    threading.Thread(
        target=run_detection,
        args=(task_id, str(video_path), str(output_dir),
              foul_threshold, contact_px, fps_sample, yolo_conf),
        daemon=True,
    ).start()

    return jsonify({"task_id": task_id})


@app.route("/api/status/<task_id>")
def status(task_id):
    task = tasks.get(task_id)
    # health-check 用的 ping 路径直接返回 ok
    if task_id == "ping":
        return jsonify({"ok": True})
    if not task:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(task)


# ── 上传大文件时 Flask 会抛 413，给前端友好提示 ──
@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "视频文件超过 2GB 限制"}), 413


def run_detection(task_id, video_path, output_dir,
                  foul_threshold, contact_px, fps_sample, yolo_conf):
    task = tasks[task_id]

    def update(pct, msg):
        task["progress"] = pct
        task["message"]  = msg
        print(f"[{task_id}] {pct}% {msg}", flush=True)

    try:
        update(5, "加载 YOLO Pose 模型…")
        from foul_detector import FoulDetectorPipeline

        update(15, "初始化检测引擎…")
        pipeline = FoulDetectorPipeline(
            yolo_model     = "yolo26s-pose.pt",
            yolo_conf      = yolo_conf,
            contact_px     = contact_px,
            foul_threshold = foul_threshold,
            fps_sample     = fps_sample,
            ball_model     = None,
            ball_hold_px   = 120.0,
        )

        update(20, "读取视频信息…")
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()

        # 注入进度追踪
        _orig        = pipeline._extract_poses
        done         = [0]
        total_samp   = max(1, total_frames // max(1, int(fps / fps_sample)))

        def tracked(frame):
            res = _orig(frame)
            done[0] += 1
            if done[0] % 15 == 0:
                pct = 25 + int(done[0] / total_samp * 65)
                update(min(pct, 89), f"分析中… {done[0]}/{total_samp} 帧")
            return res

        pipeline._extract_poses = tracked

        update(25, f"开始分析（共 {total_frames} 帧）…")
        result = pipeline.process_video(
            video_path=video_path,
            output_dir=output_dir,
            annotate=False,
        )

        update(95, "整理报告…")
        task["result"] = {
            "video":              result["video"],
            "analysis":           result["analysis"],
            "contact_timestamps": result["contact_timestamps"],
            "foul_segments":      result["foul_segments"],
            "params": {
                "foulThreshold": foul_threshold,
                "contactPx":     contact_px,
                "fpsSample":     fps_sample,
                "yoloConf":      yolo_conf,
            },
        }
        task["status"]   = "done"
        task["progress"] = 100
        task["message"]  = "分析完成"

    except Exception as e:
        task["status"]  = "error"
        task["error"]   = str(e)
        task["message"] = f"错误: {e}"
        print(traceback.format_exc(), flush=True)

    finally:
        try:
            os.remove(video_path)
        except Exception:
            pass


if __name__ == "__main__":
    print("=" * 48)
    print("  AI Foul Detector v1")
    print(f"  前端目录: {FRONTEND}")
    print(f"  上传目录: {UPLOAD_DIR}")
    print("  浏览器打开: http://localhost:5000")
    print("  Ctrl+C 停止")
    print("=" * 48)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
