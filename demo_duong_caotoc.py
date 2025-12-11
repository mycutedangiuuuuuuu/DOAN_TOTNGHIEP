import cv2
import numpy as np
import onnxruntime as ort
import time
import threading
import pygame
import tkinter as tk
from tkinter import scrolledtext, messagebox
from collections import deque
from datetime import datetime
import os
import pickle
import webbrowser
import tempfile
from typing import Optional
from shapely.geometry import Point
from shapely.strtree import STRtree

# ==================== CÀI ĐẶT WEBCAM ====================
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

def open_webcam():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    return cap

# ==================== PIL ====================
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ==================== ĐƯỜNG DẪN ====================
NORMAL_SLEEP_SOUND = r"D:\nhan_dien_4\am_thanh\Cảnh báo buồn ngủ bạ (1).mp3"
HIGHWAY_SLEEP_SOUND = r"D:\nhan_dien_4\am_thanh\Cảnh báo buồn ngủ bạ.mp3"
PHONE_ALERT_SOUND     = r"D:\nhan_dien_4\am_thanh\Cảnh báo bạn đang mấ.mp3"

model_sleep_path = r"D:\nhan_dien_4\metmoi_dungdt\met_moi\runs1\detect\train2\weights\best.onnx"
model_phone_path = r"D:\nhan_dien_4\metmoi_dungdt\dung_dien_thoai\runs\detect\train\weights\best.onnx"

# ==================== ÂM THANH ====================
pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
pygame.mixer.init()

try:
    sound_sleep_normal = pygame.mixer.Sound(NORMAL_SLEEP_SOUND)
    sound_sleep_highway = pygame.mixer.Sound(HIGHWAY_SLEEP_SOUND)
    sound_phone = pygame.mixer.Sound(PHONE_ALERT_SOUND)
    for s in (sound_sleep_normal, sound_sleep_highway, sound_phone):
        s.set_volume(1.0)
except Exception as e:
    print("Lỗi âm thanh...", e)
    sound_sleep_normal = sound_sleep_highway = sound_phone = None

# ==================== BẢN ĐỒ CAO TỐC ====================
try:
    with open("vietnam_roads_caotoc_2025.pkl", "rb") as f:
        ROADS_DATA = pickle.load(f)
    geoms = [r["geom"] for r in ROADS_DATA]
    tree = STRtree(geoms)
    def is_highway(lat, lon):
        point = Point(lon, lat)
        indices = tree.query(point, predicate="dwithin", distance=15 / 111000)
        return any(ROADS_DATA[i].get("type") == "caotoc" for i in indices)
except Exception as e:
    def is_highway(lat, lon): return False

# ==================== BIẾN TOÀN CỤC ====================
current_road_type = "normal"
current_lat = current_lon = None
stop_webcam = False
last_sleep_alert_time = 0.0
last_phone_alert_time = 0.0

# ==================== HÀM HỖ TRỢ ====================
def play_alert(alert_type="sleep"):
    global last_sleep_alert_time, last_phone_alert_time
    now = time.time()
    if alert_type == "phone":
        if now - last_phone_alert_time < 6.0: return
        last_phone_alert_time = now
        sound = sound_phone
    else:
        if now - last_sleep_alert_time < 6.0: return
        last_sleep_alert_time = now
        sound = sound_sleep_highway if current_road_type == "highway" else sound_sleep_normal
    if sound:
        threading.Thread(target=sound.play, daemon=True).start()

def log_insert(text):
    text_output.config(state=tk.NORMAL)
    text_output.insert(tk.END, f"[{datetime.now().strftime('%H:%M:%S')}] {text}\n")
    text_output.see(tk.END)
    text_output.config(state=tk.DISABLED)

def open_map():
    if current_lat is None or current_lon is None:
        messagebox.showwarning("Chưa có tọa độ", "Vui lòng nhập tọa độ trước!")
        return
    html = f"""<!DOCTYPE html>
<html><head><title>VỊ TRÍ HIỆN TẠI</title>
<meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>body{{margin:0;padding:0;}} #map{{width:100vw;height:100vh;}}</style>
</head><body><div id="map"></div><script>
const map = L.map('map').setView([{current_lat}, {current_lon}], 18);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png').addTo(map);
L.marker([{current_lat}, {current_lon}]).addTo(map).bindPopup('VỊ TRÍ HIỆN TẠI').openPopup();
L.circle([{current_lat}, {current_lon}], {{radius: 30, color: "red"}}).addTo(map);
</script></body></html>"""
    with tempfile.NamedTemporaryFile('w', delete=False, suffix='.html', encoding='utf-8') as f:
        f.write(html)
        path = f.name
    webbrowser.open('file://' + path)
    log_insert("Đã mở bản đồ")

def test_coordinates():
    global current_road_type, current_lat, current_lon
    text = entry_coords.get().strip().replace(" ", "").replace("，", ",")
    if not text:
        messagebox.showwarning("Lỗi", "Vui lòng nhập tọa độ!")
        return
    try:
        lat, lon = map(float, text.split(","))
        current_lat, current_lon = lat, lon
        current_road_type = "highway" if is_highway(lat, lon) else "normal"
        status = "CAO TỐC" if current_road_type == "highway" else "ĐƯỜNG THƯỜNG"
        color = "red" if current_road_type == "highway" else "green"
        road_label.config(text=status, fg=color, font=("Segoe UI", 28, "bold"))
        result_label.config(text="→ " + status, fg=color)
        log_insert(f"VỊ TRÍ: {lat:.6f}, {lon:.6f} → {status}")
    except:
        messagebox.showerror("Lỗi", "Sai định dạng tọa độ!")

# ==================== NGƯỠNG CẤU HÌNH (DỄ CHỈNH SỬA) ====================
SLEEP_CONF_THRESHOLDS = {0: 0.5, 1: 0.5, 2: 0.8, 3: 0.7}   # 0: nhắm mắt, 1: ngáp mồm, 2: mở mắt, 3: ngáp
SLEEP_SIZE_THRESHOLDS = {0: 500, 1: 500, 2: 500, 3: 500}  # diện tích tối thiểu (pixel²)

PHONE_CONF_THRESHOLDS = {0: 0.2}     # class 0 là "điện thoại"
PHONE_SIZE_THRESHOLDS = {0: 50}      # diện tích tối thiểu của điện thoại

# ==================== VẼ BOX (ĐÃ TÁCH NGƯỠNG RIÊNG – DỄ CHỈNH) ====================
def draw_single_box(img, sleep_pred, phone_pred, h_ratio, w_ratio):
    candidates = []

    # Xử lý model buồn ngủ / mệt mỏi
    for p in sleep_pred.transpose(0, 2, 1)[0]:
        x, y, w, h = p[:4]
        scores = p[4:]
        cid = int(np.argmax(scores))
        conf = float(scores[cid])

        if conf < SLEEP_CONF_THRESHOLDS.get(cid, 0.5):
            continue
        if (w * h * (w_ratio * h_ratio)) < SLEEP_SIZE_THRESHOLDS.get(cid, 500):  # ước lượng diện tích thực
            continue

        x1 = int((x - w/2) * w_ratio)
        y1 = int((y - h/2) * h_ratio)
        x2 = int((x + w/2) * w_ratio)
        y2 = int((y + h/2) * h_ratio)

        if (x2 - x1) * (y2 - y1) < SLEEP_SIZE_THRESHOLDS.get(cid, 500):
            continue

        label = ["nham_mat", "ngam_mom", "mo_mat", "ngap"][cid]
        color = (0, 0, 255) if cid in [0, 3] else (0, 255, 0) if cid == 2 else (255, 165, 0)
        priority = 10 if cid == 0 else 8 if cid == 3 else 5
        candidates.append((x1, y1, x2, y2, label, color, priority, cid))

    # Xử lý model điện thoại
    for p in phone_pred.transpose(0, 2, 1)[0]:
        x, y, w, h = p[:4]
        scores = p[4:]
        cid = int(np.argmax(scores))
        conf = float(scores[cid])

        if conf < PHONE_CONF_THRESHOLDS.get(cid, 0.5):
            continue

        x1 = int((x - w/2) * w_ratio)
        y1 = int((y - h/2) * h_ratio)
        x2 = int((x + w/2) * w_ratio)
        y2 = int((y + h/2) * h_ratio)

        if (x2 - x1) * (y2 - y1) < PHONE_SIZE_THRESHOLDS.get(cid, 50):
            continue

        candidates.append((x1, y1, x2, y2, "mat_tap_trung", (255, 0, 255), 999, -1))

    # Non-maximum suppression đơn giản (giữ box ưu tiên cao nhất)
    final_boxes = []
    for box in sorted(candidates, key=lambda x: x[6], reverse=True):
        x1, y1, x2, y2 = box[:4]
        if all(x2 < fx1 or x1 > fx2 or y2 < fy1 or y1 > fy2 for fx1, fy1, fx2, fy2, *_ in final_boxes):
            final_boxes.append(box)

    # Vẽ lên ảnh
    detected_cls = []
    has_phone = False
    for x1, y1, x2, y2, label, color, _, cid in final_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, label, (x1, y1 - 15), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)
        if cid != -1:
            detected_cls.append(cid)
        else:
            has_phone = True

    return detected_cls, has_phone

# ==================== CHẠY DETECTION – ĐÚNG 100% YÊU CẦU ====================
def run_detection():
    global stop_webcam
    stop_webcam = False
    cap = open_webcam()
    if not cap.isOpened():
        log_insert("Lỗi !!! Không mở được Webcam")
        return

    sleep_sess = ort.InferenceSession(model_sleep_path, providers=["CPUExecutionProvider"])
    phone_sess = ort.InferenceSession(model_phone_path, providers=["CPUExecutionProvider"])

    valid_yawn_times = deque()      # Ngáp hợp lệ (>2s)
    eye_closed_start = None
    yawn_start = None
    phone_start = None

    log_insert("Webcam đã mở - Bắt đầu giám sát....")

    while not stop_webcam:
        ret, frame = cap.read()
        if not ret: continue

        img = frame.copy()
        resized = cv2.resize(img, (640, 640))
        inp = resized[:, :, ::-1].transpose(2,0,1)[np.newaxis].astype(np.float32)/255.0
        h_ratio = img.shape[0]/640.0
        w_ratio = img.shape[1]/640.0
        now = time.time()

        # Xóa ngáp cũ hơn 60s
        while valid_yawn_times and now - valid_yawn_times[0] > 60:
            valid_yawn_times.popleft()

        sleep_pred = sleep_sess.run(None, {sleep_sess.get_inputs()[0].name: inp})[0]
        phone_pred = phone_sess.run(None, {phone_sess.get_inputs()[0].name: inp})[0]
        sleep_cls, has_phone = draw_single_box(img, sleep_pred, phone_pred, h_ratio, w_ratio)

        # === NHẮM MẮT >2s ===
        eye_timer = 0.0
        if 0 in sleep_cls:
            if eye_closed_start is None:
                eye_closed_start = now
            eye_timer = now - eye_closed_start
            if eye_timer >= 2.0:
                play_alert("sleep")
        else:
            eye_closed_start = None

        # === NGÁP >2s ===
        yawn_timer = 0.0
        if 3 in sleep_cls:
            if yawn_start is None:
                yawn_start = now
            yawn_timer = now - yawn_start
        else:
            if yawn_start is not None:
                duration = now - yawn_start
                if duration >= 2.0:
                    if not valid_yawn_times or now - valid_yawn_times[-1] > 1.0:
                        valid_yawn_times.append(now)
                        # Đủ 3 lần → báo + reset ngay
                        if len(valid_yawn_times) >= 3:
                            play_alert("sleep")
                            valid_yawn_times.clear()
                yawn_start = None

        # === ĐIỆN THOẠI >3s ===
        if has_phone:
            if phone_start is None: phone_start = now
            if now - phone_start >= 3.0:
                play_alert("phone")
        else:
            phone_start = None

        # ==================== HIỂN THỊ TRÊN WEBCAM (ĐÃ BỎ LOẠI ĐƯỜNG) ====================
        overlay = img.copy()
        cv2.rectangle(overlay, (10,10), (img.shape[1]-10, 200), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

        # Số lần ngáp
        count = len(valid_yawn_times)
        cv2.putText(img, f"NGAP: {count}/3", (30, 80), cv2.FONT_HERSHEY_DUPLEX, 2.2, (0,0,255), 6)

        # Đếm ngược 60s
        if valid_yawn_times:
            time_left = int(60 - (now - valid_yawn_times[0]))
            time_left = max(0, time_left)
            cv2.putText(img, f"TIME: {time_left}s", (30, 150), cv2.FONT_HERSHEY_DUPLEX, 2.2, (0,255,255), 6)
        else:
            cv2.putText(img, "TIME: --", (30, 150), cv2.FONT_HERSHEY_DUPLEX, 2.2, (0,200,255), 5)

        # Timer nhắm mắt
        if eye_timer > 0:
            cv2.putText(img, f"NHAM MAT: {eye_timer:.1f}s", (450, 80), cv2.FONT_HERSHEY_DUPLEX, 1.8, (0,0,255), 5)

        # Timer ngáp hiện tại
        if yawn_timer > 0:
            col = (0,255,255) if yawn_timer >= 2 else (0,165,255)
            cv2.putText(img, f"NGAP DANG: {yawn_timer:.1f}s", (450, 150), cv2.FONT_HERSHEY_DUPLEX, 1.8, col, 5)

        # Cảnh báo lớn
        if count >= 3 or eye_timer >= 2.0:
            cv2.putText(img, "BAN DANG RAT MET MOI - NGUY HIEM", (img.shape[1]//2 - 450, img.shape[0]//2 + 30),
                        cv2.FONT_HERSHEY_DUPLEX, 3.5, (0,0,255), 10)

        # Cập nhật giao diện
        yawn_count_var.set(str(count))
        warning_var.set("BAN DANG RAT MET MOI - NGUY HIEM" if count >= 3 or eye_timer >= 2.0 else "BINH THUONG")
        countdown_var.set(f"{time_left}s" if valid_yawn_times else "--")

        if PIL_AVAILABLE:
            display = cv2.resize(img, (800,520))
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            video_label.imgtk = imgtk
            video_label.config(image=imgtk)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    log_insert("Đã tắt WebCam")

# ==================== GIAO DIỆN TKINTER ====================
root = tk.Tk()
root.title("Hệ Thống Giám Sát Tài Xế Thông Minh")
root.geometry("1550x950")
root.configure(bg="#f0f0f0")

yawn_count_var = tk.StringVar(value="0")
countdown_var = tk.StringVar(value="--")
warning_var = tk.StringVar(value="Bình Thường")

tk.Label(root, text="HỆ THỐNG GIÁM SÁT TÀI XẾ THÔNG MINH 2025", font=("Segoe UI", 28, "bold"), fg="white", bg="#1976d2").pack(fill=tk.X, pady=(0,20))

main = tk.Frame(root, bg="#f0f0f0")
main.pack(fill=tk.BOTH, expand=True, padx=30, pady=10)

# Panel trái
left = tk.Frame(main, bg="white", relief=tk.RAISED, bd=3, width=420)
left.pack(side=tk.LEFT, fill=tk.Y, padx=(0,20))
left.pack_propagate(False)

tk.Label(left, text="ĐIỀU KHIỂN", font=("Segoe UI", 18, "bold"), bg="white", fg="#1976d2").pack(pady=20)

btn_style = {"font": ("Segoe UI", 14, "bold"), "width": 32, "height": 2, "relief": "flat"}
tk.Button(left, text="MỞ WEBCAM", bg="#4caf50", fg="white", **btn_style,
          command=lambda: threading.Thread(target=run_detection, daemon=True).start()).pack(pady=10)
tk.Button(left, text="TẮT WEBCAM", bg="#f44336", fg="white", **btn_style,
          command=lambda: globals().__setitem__("stop_webcam", True)).pack(pady=10)

tk.Label(left, text="NHẬP TỌA ĐỘ", font=("Segoe UI", 18, "bold"), bg="white", fg="#d32f2f").pack(pady=(40,15))
entry_coords = tk.Entry(left, font=("Consolas", 16), width=36, justify="center")
entry_coords.pack(pady=5)
entry_coords.insert(0, "20.919757, 106.848262")

tk.Button(left, text="XÁC NHẬN VỊ TRÍ", bg="#e91e63", fg="white", font=("Segoe UI", 14, "bold"), width=32, command=test_coordinates).pack(pady=10)
tk.Button(left, text="MỞ BẢN ĐỒ", bg="#2196f3", fg="white", font=("Segoe UI", 14, "bold"), width=32, command=open_map).pack(pady=10)

result_label = tk.Label(left, text="Chưa test", font=("Segoe UI", 26, "bold"), bg="white", fg="#666")
result_label.pack(pady=10)

tk.Label(left, text="LOẠI ĐƯỜNG", font=("Segoe UI", 16, "bold"), bg="white", fg="#ff5722").pack(pady=(20,5))
road_label = tk.Label(left, text="CHƯA CÓ DỮ LIỆU", font=("Segoe UI", 28, "bold"), bg="white", fg="#666")
road_label.pack(pady=5)

tk.Label(left, text="Số lần ngáp (60s):", font=("Segoe UI", 14), bg="white").pack(pady=(35,0), anchor="w", padx=40)
tk.Label(left, textvariable=yawn_count_var, font=("Segoe UI", 40, "bold"), bg="white", fg="#d32f2f").pack()
tk.Label(left, textvariable=countdown_var, font=("Segoe UI", 32, "bold"), bg="white", fg="#e91e63").pack()
tk.Label(left, textvariable=warning_var, font=("Segoe UI", 18, "bold"), bg="white", fg="#c62828").pack(pady=20)

# Video
video_frame = tk.Frame(main, bg="black")
video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
video_label = tk.Label(video_frame, bg="black")
video_label.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

# Log
log_frame = tk.Frame(main, bg="white", relief=tk.SUNKEN, bd=3)
log_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(20,0))
tk.Label(log_frame, text="NHẬT KÝ", font=("Segoe UI", 16, "bold"), bg="white", fg="#1976d2").pack(pady=15)
text_output = scrolledtext.ScrolledText(log_frame, font=("Consolas", 11), bg="#212121", fg="#00ff00")
text_output.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0,20))

# Khởi động
log_insert("HỆ THỐNG KHỞI ĐỘNG THÀNH CÔNG!")
log_insert("ĐÃ BỎ CHỮ LOẠI ĐƯỜNG TRÊN WEBCAM")
log_insert("CHÚC BẠN LÁI XE AN TOÀN!")

root.mainloop()