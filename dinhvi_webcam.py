import cv2
import numpy as np
import onnxruntime as ort
import time
import threading
import pygame
import tkinter as tk
from tkinter import scrolledtext
from tkinter import ttk
import tkinter.font as tkfont
from collections import deque
# subprocess removed because it is not used
import sys
import os
import requests
import json
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

# ==== ÂM THANH ====
SLEEP_ALERT_SOUND = r"C:\Users\My Duck\Downloads\random-alarm-319318.mp3"
PHONE_ALERT_SOUND = r"C:\Users\My Duck\Downloads\siren-alert-96052.mp3"
# Âm thanh cho 2 trường hợp đường (người dùng có thể gán đường dẫn)
NORMAL_ROAD_ALERT_SOUND = r"D:\nhan_dien_4\am_thanh\Cảnh báo buồn ngủ bạ (1).mp3"
HIGHWAY_ALERT_SOUND = r"D:\nhan_dien_4\am_thanh\Cảnh báo buồn ngủ bạ.mp3"
# ==== CẤU HÌNH ====
IOU_THRESHOLD = 0.3
EYE_CLOSE_COUNTDOWN = 4
PHONE_COUNTDOWN = 3
STARTUP_GRACE_PERIOD = 5  # seconds to ignore immediate alerts after opening webcam

# Hiển thị overlay thông tin lên khung webcam (True/False)
# overlay on frame removed; textual logging only

# ==== MODEL PATH ====
model_sleep_path = r"D:\nhan_dien_4\metmoi_dungdt\met_moi\runs1\detect\train2\weights\best.onnx"
model_phone_path = r"D:\nhan_dien_4\metmoi_dungdt\dung_dien_thoai\runs\detect\train\weights\best.onnx"

# ==== NHÃN & NGƯỠNG ====
sleep_labels = {0: "nham_mat", 1: "ngam_mom", 2: "mo_mat", 3: "ngap"}
SLEEP_CONF_THRESHOLDS = {0: 0.5, 1: 0.5, 2: 0.8, 3: 0.7}
SLEEP_SIZE_THRESHOLDS = {0: 500, 1: 500, 2: 500, 3: 500}
sleepy_patterns = [[0, 0], [0, 1], [3], [0, 0, 3], [0, 0, 1], [2, 2, 3]]
# Precompute pattern strings to speed up matching in the detection loop
PATTERN_STRS = ["".join(str(x) for x in p) for p in sleepy_patterns]

phone_labels = {0: "dung_dien_thoai"}
PHONE_CONF_THRESHOLDS = {0: 0.5}
PHONE_SIZE_THRESHOLDS = {0: 50}

# ==== BIẾN TOÀN CỤC ====
history = deque(maxlen=10)
pygame.mixer.init()
stop_webcam = False
sleep_alert_lock = threading.Lock()
# overlay_info removed: we no longer draw overlay on frames; keep textual logs only
# Track if dinh_vi started so we don't print warnings before webcam is opened
dinh_vi_started = False
dinh_vi_lock = threading.Lock()
# ==== TỐI ƯU HÓA HIỆU NĂNG ====
# Process frequency (reduce model runs to lower CPU)
SLEEP_INFER_EVERY = 2   # run sleep model every N frames
PHONE_INFER_EVERY = 3   # run phone model every N frames
VIDEO_DISPLAY_WIDTH = 480  # width of Tk display image to reduce conversion cost
GUI_UPDATE_INTERVAL = 0.5  # seconds between GUI label updates to avoid GUI thread spam
SHOW_DETECTIONS = False   # show bounding boxes on video? False = disabled (text-only mode)
ORT_INTRA_THREADS = 1
ORT_INTER_THREADS = 1

# ==== HÀM HỖ TRỢ ====
def play_sound(file_path):
    try:
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
    except Exception as e:
        print(f"[Âm thanh lỗi] {e}")

def play_if_exists(file_path, text_widget=None):
    """Play sound in a background thread if the file exists; otherwise fallback to opening the file.
    This helper logs status to `text_widget` if provided. Simpler than nested try/fallback mixes.
    """
    if not file_path:
        if text_widget:
            safe_insert_log(text_widget, "[ÂM THANH] Chưa gán file âm thanh.\n")
        return
    if not os.path.exists(file_path):
        if text_widget:
            safe_insert_log(text_widget, f"[ÂM THANH] File không tồn tại: {file_path}\n")
        else:
            print(f"[ÂM THANH] File không tồn tại: {file_path}")
        return
    # Try to play using pygame; if it fails, fallback to system open
    try:
        threading.Thread(target=play_sound, args=(file_path,), daemon=True).start()
        if text_widget:
            safe_insert_log(text_widget, f"[ÂM THANH] Đang phát: {file_path}\n")
        return
    except Exception as e:
        if text_widget:
            safe_insert_log(text_widget, f"[ÂM THANH] pygame lỗi: {e}. Thử mở bằng ứng dụng mặc định...\n")
        else:
            print(f"[ÂM THANH] pygame lỗi: {e}. Thử mở bằng ứng dụng mặc định...")
    # fallback to default OS open
    try:
        if sys.platform.startswith('win'):
            os.startfile(file_path)
        else:
            import webbrowser
            webbrowser.open(f"file:///{file_path}")
        if text_widget:
            safe_insert_log(text_widget, f"[ÂM THANH] Mở file bằng ứng dụng mặc định: {file_path}\n")
    except Exception as e:
        if text_widget:
            safe_insert_log(text_widget, f"[ÂM THANH LỖI] Không thể mở file: {e}\n")
        else:
            print(f"[ÂM THANH LỖI] Không thể mở file: {e}")

def safe_insert_log(widget, s, tag=None):
    """Safely insert a string into a Tkinter Text widget from any thread."""
    try:
        if widget is None:
            print(s)
            return
        # If it's a Label-like widget, update text via config
        try:
            from tkinter import Text, Label
            is_label = isinstance(widget, Label)
        except Exception:
            is_label = False
        if is_label:
            widget.after(0, lambda: widget.config(text=s))
            return
        # Otherwise treat as Text widget
        if tag:
            widget.after(0, lambda: (widget.insert(tk.END, s, tag), widget.see(tk.END)))
        else:
            widget.after(0, lambda: (widget.insert(tk.END, s), widget.see(tk.END)))
    except Exception:
        try:
            print(s)
        except:
            pass


def log_firebase_event(text_widget, message, place=None, road=None, tag='ALERT'):
    """Utility: log a firebase watcher event in a consistent format.
    Includes optional place/road info if provided."""
    try:
        safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] (Firebase) {message}\n", tag)
        if place:
            try:
                pname = place.get('name') or place.get('props', {}).get('name') if isinstance(place, dict) else str(place)
                pdist = place.get('distance_m') if isinstance(place, dict) else None
                if pdist:
                    safe_insert_log(text_widget, f"   → Nơi nghỉ: {pname} ({pdist} m)\n", tag)
                else:
                    safe_insert_log(text_widget, f"   → Nơi nghỉ: {pname}\n", tag)
            except Exception:
                safe_insert_log(text_widget, f"   → Nơi nghỉ: {place}\n", tag)
        if road:
            safe_insert_log(text_widget, f"   → Loại đường: {road}\n", tag)
    except Exception:
        try:
            print(f"[Firebase] {message}")
        except Exception:
            pass


# safe_insert_log_tagged removed: behavior merged into safe_insert_log(widget, s, tag)


def show_alert_banner_text(msg, duration=8000):
    """Show the global alert banner if available, otherwise log the message as ALERT."""
    global alert_banner
    if alert_banner is None:
        # fallback: print
        try:
            print(msg)
        except Exception:
            pass
        return
    try:
        alert_banner.after(0, lambda: (alert_banner.config(text=msg), alert_banner.pack(fill=tk.X)))
        alert_banner.after(duration, lambda: alert_banner.pack_forget())
    except Exception:
        try:
            print(msg)
        except Exception:
            pass


# hide_alert_banner_text removed — not used. Use `show_alert_banner_text(msg, duration)` to display alerts.

# safe_status_update removed. Use `safe_insert_log(label_widget, s)` to update Label text safely.

def start_dinh_vi_if_needed(text_widget):
    """Start the dinh_vi monitor only once and redirect its prints to text_widget."""
    global dinh_vi_started
    with dinh_vi_lock:
        if dinh_vi_started:
            return
        try:
            # launch dinh_vi monitor thread and set started flag if successful
            t = threading.Thread(target=run_dinh_vi_script, args=(text_widget,), daemon=True)
            t.start()
            dinh_vi_started = True
            try:
                safe_insert_log(text_widget, "[ĐỊNH VỊ] Bắt đầu lắng nghe Firebase (khi mở webcam).\n")
            except Exception:
                print("[ĐỊNH VỊ] Bắt đầu lắng nghe Firebase (khi mở webcam).")
        except Exception as e:
            try:
                safe_insert_log(text_widget, f"[LỖI] Không thể khởi động định vị: {e}\n")
            except Exception:
                print(f"[LỖI] Không thể khởi động định vị: {e}")

def non_max_suppression(boxes, confidences, iou_threshold):
    if not boxes: return []
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.0, iou_threshold)
    return indices.flatten().tolist() if len(indices) > 0 else []

def parse_model_output(predictions, h_ratio, w_ratio, labels, conf_thresh, size_thresh):
    """Parse raw model predictions into a list of detection dicts.
    Each detection dict: {class_id, label, conf, x1,y1,x2,y2}
    """
    detections = []
    preds = predictions.transpose(0, 2, 1)[0]
    for pred in preds:
        x_center, y_center, width, height = pred[:4]
        class_scores = pred[4:]
        class_id = int(np.argmax(class_scores))
        max_conf = float(class_scores[class_id])
        if class_id not in conf_thresh or max_conf < conf_thresh[class_id]:
            continue
        x1 = int((x_center - width / 2) * w_ratio)
        y1 = int((y_center - height / 2) * h_ratio)
        x2 = int((x_center + width / 2) * w_ratio)
        y2 = int((y_center + height / 2) * h_ratio)
        area = (x2 - x1) * (y2 - y1)
        if area < size_thresh.get(class_id, 0):
            continue
        detections.append({
            'class_id': class_id,
            'label': labels.get(class_id, f"Class {class_id}"),
            'conf': max_conf,
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
        })
    # Apply NMS
    boxes = [[d['x1'], d['y1'], d['x2'] - d['x1'], d['y2'] - d['y1']] for d in detections]
    confidences = [d['conf'] for d in detections]
    if boxes:
        indices = non_max_suppression(boxes, confidences, IOU_THRESHOLD)
        detections = [detections[i] for i in indices]
    return detections


def draw_detections(original_img, detections):
    """Draw detection boxes and labels on the image in-place."""
    for d in detections:
        label = d['label']
        x1, y1, x2, y2 = d['x1'], d['y1'], d['x2'], d['y2']
        color = (0, 0, 255) if "dien_thoai" not in label else (255, 0, 0)
        cv2.rectangle(original_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(original_img, f"{label}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def check_sleepy_pattern(history_str):
    """Check if history string ends with any sleepy pattern using precomputed pattern strings."""
    # quick check: match any pattern ending
    for p in PATTERN_STRS:
        if history_str.endswith(p):
            return True
    return False

# ==== CHẠY FILE ĐỊNH VỊ (không âm thanh) ====
def run_dinh_vi_script(text_widget):
    # This function runs the dinh_vi integration directly and uses the provided text_widget
    # to print logs. Previously implemented as a factory returning a closure; now runs directly
    # so threading.Thread(target=run_dinh_vi_script, args=(text_widget,), daemon=True) is clean.
    try:
        import dinh_vi

        # Định nghĩa lại dinh_vi.safe_print để ghi vào widget Tkinter
        def ui_print(*args, **kwargs):
            try:
                s = " ".join(str(a) for a in args)
                if not s.endswith("\n"):
                    s += "\n"
                if "CẢNH BÁO" in s or "CANH BAO" in s or "BUỒN NGỦ" in s:
                    safe_insert_log(text_widget, s, 'ALERT')
                else:
                    safe_insert_log(text_widget, s)
            except Exception as e:
                print("[UI_PRINT_ERROR]", e)

        dinh_vi.safe_print = ui_print
        # start monitoring from dinh_vi (spawns its own background thread inside the module)
        dinh_vi.start_monitoring()

        def _firebase_watcher():
            last_seen = {"lat": None, "lon": None}
            while True:
                try:
                    with dinh_vi.location_lock:
                        loc = dict(dinh_vi.current_location)
                    lat = loc.get("lat")
                    lon = loc.get("lon")
                    addr = loc.get("address")
                    if lat and lon and (lat != last_seen["lat" ] or lon != last_seen["lon"]):
                        last_seen["lat"] = lat
                        last_seen["lon"] = lon
                        try:
                            place = loc.get("matched_place") if loc.get("matched_place") else None
                        except Exception:
                            place = None
                        try:
                            road = dinh_vi.get_road_type(lat, lon)
                        except Exception:
                            road = None
                        # previous overlay storage removed; we only log textual info now
                        try:
                                if road in ("motorway", "trunk", "primary"):
                                    if place:
                                        log_firebase_event(text_widget, "Đang ở cao tốc. Gợi ý dừng:", place=place, road=road)
                                    else:
                                        log_firebase_event(text_widget, "Không tìm thấy trạm nghỉ trong vòng tìm kiếm. Hãy tìm lối ra gần nhất!", road=road)
                                else:
                                    log_firebase_event(text_widget, f"Loại đường: {road or 'không rõ'}. HÃY TẤP VÀO LỀ ĐƯỜNG AN TOÀN NGAY LẬP TỨC!", road=road)
                        except Exception as e:
                            safe_insert_log(text_widget, f"[Watcher LỖI] {e}\n")
                except Exception:
                    pass
                time.sleep(2)

        threading.Thread(target=_firebase_watcher, daemon=True).start()
    except Exception as e:
        try:
            safe_insert_log(text_widget, f"[LỖI định vị] {e}\n")
        except:
            print(f"[LỖI định vị] {e}")


# removed automatic map + route function; maps are manual only

# ==== VÒNG LẶP CHÍNH ====
def run_detection(video_label, text_widget):
    global stop_webcam, history
    stop_webcam = False
    # Time-based sleepy detection variables
    yawn_times = deque()           # timestamps (seconds) of recent yawns
    long_close_events = deque()    # timestamps when long eye closures occurred
    history_str = ""
    LONG_CLOSE_THRESHOLD = 1.5     # seconds for a single long eye-closed event
    TIME_WINDOW = 60               # seconds window to count events
    # Thử mở camera với một số backend/index để tăng khả năng tương thích trên Windows
    def _open_camera_try():
        backends = []
        try:
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        except Exception:
            backends = [0]
        for b in backends:
            for i in range(0, 4):
                try:
                    cap = cv2.VideoCapture(i, b) if b != 0 else cv2.VideoCapture(i)
                    if cap.isOpened():
                        return cap
                    else:
                        try:
                            cap.release()
                        except:
                            pass
                except Exception:
                    pass
        return None

    cap = _open_camera_try()
    if cap is None or not cap.isOpened():
        safe_insert_log(text_widget, "Không thể mở webcam.\n")
        return

    # Create ONNX Inference sessions - wrap in try/except to avoid runtime crash if model files are missing
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = ORT_INTRA_THREADS
        sess_opts.inter_op_num_threads = ORT_INTER_THREADS
        sleep_sess = ort.InferenceSession(model_sleep_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        input_sleep = sleep_sess.get_inputs()[0].name
    except Exception as e:
        safe_insert_log(text_widget, f"[LỖI model sleep] Không thể tải model '{model_sleep_path}': {e}\n")
        # Avoid crashing; skip running detection by returning early
        try:
            cap.release()
        except Exception:
            pass
        return

    try:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = ORT_INTRA_THREADS
        sess_opts.inter_op_num_threads = ORT_INTER_THREADS
        phone_sess = ort.InferenceSession(model_phone_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        input_phone = phone_sess.get_inputs()[0].name
    except Exception as e:
        safe_insert_log(text_widget, f"[LỖI model phone] Không thể tải model '{model_phone_path}': {e}\n")
        # Phone detection is optional; just disable phone model usage by setting phone_sess to None
        phone_sess = None
        input_phone = None

    eye_closed_start = None
    phone_detect_start = None
    sleep_alerted = False
    phone_alerted = False
    time_based_sleep_started = None
    TIME_BASED_CONFIRMATION = 2  # seconds required for time-based rule to confirm

    webcam_started_at = time.time()
    prev_h = prev_w = None
    prev_hratio = prev_wratio = None
    frame_idx = 0
    last_gui_update = 0
    last_phone_status = None
    while not stop_webcam:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        original_img = frame.copy()
        resized = cv2.resize(original_img, (640, 640))
        img_input = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        img_input = np.expand_dims(np.ascontiguousarray(img_input), axis=0)
        h, w = original_img.shape[:2]
        if h != prev_h or w != prev_w:
            prev_h = h; prev_w = w
            prev_hratio = h / 640
            prev_wratio = w / 640
        h_ratio = prev_hratio; w_ratio = prev_wratio
        current_time = time.time()

        # ---- NHẬN DIỆN BUỒN NGỦ (throttled) ----
        sleep_classes = []
        if frame_idx % SLEEP_INFER_EVERY == 0:
            try:
                sleep_out = sleep_sess.run(None, {input_sleep: img_input})[0]
                if SHOW_DETECTIONS:
                    sleep_detections = parse_model_output(sleep_out, h_ratio, w_ratio, sleep_labels, SLEEP_CONF_THRESHOLDS, SLEEP_SIZE_THRESHOLDS)
                    draw_detections(original_img, sleep_detections)
                    sleep_classes = [d['class_id'] for d in sleep_detections]
                else:
                    # If we don't draw, just gather class ids for logic
                    sleep_detections = parse_model_output(sleep_out, h_ratio, w_ratio, sleep_labels, SLEEP_CONF_THRESHOLDS, SLEEP_SIZE_THRESHOLDS)
                    sleep_classes = [d['class_id'] for d in sleep_detections]
            except Exception as e:
                safe_insert_log(text_widget, f"[LỖI model sleep] {e}\n")
            if sleep_classes:
                state = sleep_labels.get(sleep_classes[0], "")
                if SHOW_DETECTIONS:
                    cv2.putText(original_img, f"Trang thai: {state.upper()}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                if state == "ngap":
                    if SHOW_DETECTIONS:
                        cv2.putText(original_img, "NGAP!", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            # Record yawn timestamps (avoid duplicate counts for the same yawn)
            if state == "ngap":
                try:
                    if not yawn_times or (current_time - yawn_times[-1]) > 1.0:
                        yawn_times.append(current_time)
                except Exception:
                    pass
            # Track long eye-closed events: if eye was closed then opened, and it lasted >= LONG_CLOSE_THRESHOLD
            if state == "nham_mat":
                if eye_closed_start is None:
                    eye_closed_start = current_time
            else:
                if eye_closed_start is not None:
                    duration = current_time - eye_closed_start
                    if duration >= LONG_CLOSE_THRESHOLD:
                        try:
                            # avoid double count: only append if last long event was >1s ago
                            if not long_close_events or (current_time - long_close_events[-1]) > 1.0:
                                long_close_events.append(current_time)
                        except Exception:
                            pass
                    eye_closed_start = None
            history.append(sleep_classes[0])
            # append to history_str as a digit char, keep to maxlen
            try:
                history_str += str(sleep_classes[0])
                if len(history_str) > history.maxlen:
                    history_str = history_str[-history.maxlen:]
            except Exception:
                pass

        # prune events older than TIME_WINDOW seconds
        try:
            while yawn_times and (current_time - yawn_times[0]) > TIME_WINDOW:
                yawn_times.popleft()
            while long_close_events and (current_time - long_close_events[0]) > TIME_WINDOW:
                long_close_events.popleft()
        except Exception:
            pass

        # time-based sleepy condition: >=2 yawns in TIME_WINDOW OR >=2 long closures in TIME_WINDOW
        time_based_sleep = (len(yawn_times) >= 2) or (len(long_close_events) >= 2)
        # confirm time-based sleep only if it persists for a short confirmation window
        if time_based_sleep:
            if time_based_sleep_started is None:
                time_based_sleep_started = current_time
        else:
            time_based_sleep_started = None
        significant_time_based_sleep = False
        if time_based_sleep and time_based_sleep_started and (current_time - time_based_sleep_started >= TIME_BASED_CONFIRMATION):
            significant_time_based_sleep = True

        # ---- CẢNH BÁO BUỒN NGỦ (PHÁT ÂM THANH + GỌI ĐỊNH VỊ) ----
        # Don't trigger alert right after webcam opens; require grace period
        # require time-based rules to be 'confirmed' and eye-closed check remains with EYE_CLOSE_COUNTDOWN
        sleep_condition_present = check_sleepy_pattern(history_str) or significant_time_based_sleep or (0 in sleep_classes)
        if (sleep_condition_present and not sleep_alerted
            and (time.time() - webcam_started_at) >= STARTUP_GRACE_PERIOD):
            if SHOW_DETECTIONS:
                cv2.putText(original_img, "CANH BAO: NGU GAT", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            if eye_closed_start is None:
                eye_closed_start = current_time
            else:
                elapsed = current_time - eye_closed_start
                if elapsed >= EYE_CLOSE_COUNTDOWN:
                    with sleep_alert_lock:
                        if not sleep_alerted:
                            sleep_alerted = True
                            # Phát âm thanh phù hợp theo loại đường (nếu xác định). Nếu không có loại đường -> phát default
                            try:
                                import dinh_vi
                                with dinh_vi.location_lock:
                                    curr_loc = dict(dinh_vi.current_location)
                                road = curr_loc.get("road") or dinh_vi.get_road_type(curr_loc.get("lat"), curr_loc.get("lon")) if curr_loc.get("lat") and curr_loc.get("lon") else None
                            except Exception:
                                road = None
                            try:
                                if road in ("motorway", "trunk", "primary"):
                                    threading.Thread(target=lambda: play_if_exists(HIGHWAY_ALERT_SOUND, text_widget), daemon=True).start()
                                else:
                                    threading.Thread(target=lambda: play_if_exists(NORMAL_ROAD_ALERT_SOUND, text_widget), daemon=True).start()
                            except Exception:
                                # fallback default sound
                                threading.Thread(target=play_sound, args=(SLEEP_ALERT_SOUND,), daemon=True).start()
                            # Gọi file định vị (chỉ in văn bản) — chuyển output vào text_widget
                            # Bắt đầu dinh_vi monitoring thông qua run_dinh_vi_script(text_widget)
                            start_dinh_vi_if_needed(text_widget)
                            safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] CẢNH BÁO: Buồn ngủ! Đã phát âm thanh & kích hoạt định vị.\n", 'ALERT')

                            # Cố gắng lấy vị trí hiện tại từ module dinh_vi để hiển thị overlay trên camera
                            try:
                                import dinh_vi
                                with dinh_vi.location_lock:
                                    loc = dict(dinh_vi.current_location)
                                lat = loc.get("lat")
                                lon = loc.get("lon")
                                addr = loc.get("address")
                                place = None
                                road = None
                                if lat and lon:
                                    # Tìm nơi nghỉ gần nhất (hàm trong dinh_vi)
                                    try:
                                        place = loc.get("matched_place") if loc.get("matched_place") else None
                                    except Exception:
                                        place = None
                                    try:
                                        road = dinh_vi.get_road_type(lat, lon)
                                    except Exception:
                                        road = None
                                # overlay_info removed; keep logic to log information only

                                # Nếu không có tọa độ từ dinh_vi, thử fallback nhanh với ipinfo
                                if not lat or not lon:
                                    try:
                                        import requests
                                        r = requests.get('https://ipinfo.io/json', timeout=6)
                                        if r.status_code == 200:
                                            jd = r.json()
                                            loc = jd.get('loc')
                                            if loc:
                                                lat_s, lon_s = loc.split(',')
                                                try:
                                                    lat = float(lat_s); lon = float(lon_s)
                                                except Exception:
                                                    lat = None; lon = None
                                    except Exception:
                                        pass

                                # Nếu là đường cao tốc/quốc lộ, gợi ý dừng và phát âm thanh (text-only). Không mở bản đồ tự động.
                                try:
                                    if road in ("motorway", "trunk", "primary"):
                                        if place:
                                            safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] Đang ở cao tốc. Gợi ý dừng: {place.get('name')} ({place.get('distance_m')} m). HÃY TẤP VÀO LỐI VÀO AN TOÀN.\n", 'ALERT')
                                            play_if_exists(HIGHWAY_ALERT_SOUND, text_widget)
                                        else:
                                            safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] Không tìm thấy trạm nghỉ trong vòng tìm kiếm. Hãy tìm lối ra gần nhất!\n", 'ALERT')
                                            play_if_exists(HIGHWAY_ALERT_SOUND)
                                    else:
                                        # Đường thường / nội đô: nhắc tấp vào lề
                                        safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] Loại đường: {road or 'không rõ'}. HÃY TẤP VÀO LỀ ĐƯỜNG AN TOÀN NGAY LẬP TỨC!\n", 'ALERT')
                                        play_if_exists(NORMAL_ROAD_ALERT_SOUND, text_widget)
                                except Exception:
                                    pass
                            except Exception as e:
                                # Error while fetching dinh_vi location details during sleepy alert
                                try:
                                    safe_insert_log(text_widget, f"[LỖI định vị khi cảnh báo] {e}\n")
                                except Exception:
                                    print(f"[LỖI định vị khi cảnh báo] {e}")
        else:
            if not (check_sleepy_pattern(history_str) or 0 in sleep_classes):
                eye_closed_start = None
                sleep_alerted = False

        # update counter label on GUI via safe_insert_log (Label update), throttle updates
        try:
            nowt = time.time()
            if nowt - last_gui_update >= GUI_UPDATE_INTERVAL:
                safe_insert_log(counter_lbl, f"Ngáp: {len(yawn_times)} | Nhắm dài: {len(long_close_events)}")
                last_gui_update = nowt
        except Exception:
            pass

        # ---- NHẬN DIỆN ĐIỆN THOẠI ----
        phone_classes = []
        # ---- NHẬN DIỆN ĐIỆN THOẠI (throttled) ----
        if phone_sess is not None and input_phone is not None and (frame_idx % PHONE_INFER_EVERY == 0):
                try:
                    phone_out = phone_sess.run(None, {input_phone: img_input})[0]
                    if SHOW_DETECTIONS:
                        phone_detections = parse_model_output(phone_out, h_ratio, w_ratio, phone_labels, PHONE_CONF_THRESHOLDS, PHONE_SIZE_THRESHOLDS)
                        draw_detections(original_img, phone_detections)
                        phone_classes = [d['class_id'] for d in phone_detections]
                    else:
                        phone_detections = parse_model_output(phone_out, h_ratio, w_ratio, phone_labels, PHONE_CONF_THRESHOLDS, PHONE_SIZE_THRESHOLDS)
                        phone_classes = [d['class_id'] for d in phone_detections]
                except Exception as e:
                    safe_insert_log(text_widget, f"[LỖI model điện thoại] {e}\n")
                    phone_classes = []
        phone_detected_now = (0 in phone_classes)
        # update small status label for debugging/visibility (throttle & only change when status changes)
        try:
            nowt = time.time()
            phone_status_text = f"Điện thoại: {'Đang' if phone_detected_now else 'Không'}"
            if nowt - last_gui_update >= GUI_UPDATE_INTERVAL or phone_status_text != last_phone_status:
                safe_insert_log(phone_lbl, phone_status_text)
                last_phone_status = phone_status_text
                last_gui_update = nowt
        except Exception:
            pass
        if phone_detected_now:
            if phone_detect_start is None:
                phone_detect_start = current_time
                # transient log + banner to indicate detection in progress
                safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] Đang phát hiện DÙNG ĐIỆN THOẠI...\n")
                show_alert_banner_text("DÙNG ĐIỆN THOẠI (phát hiện)...", duration=2000)
            else:
                elapsed = current_time - phone_detect_start
                if elapsed >= PHONE_COUNTDOWN and not phone_alerted:
                    phone_alerted = True
                    # try to play configured phone alert, fallback handled by play_if_exists
                    threading.Thread(target=lambda: play_if_exists(PHONE_ALERT_SOUND, text_widget), daemon=True).start()
                    if SHOW_DETECTIONS:
                        cv2.putText(original_img, "CANH BAO: DUNG DIEN THOAI", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
                    safe_insert_log(text_widget, f"[{time.strftime('%H:%M:%S')}] CẢNH BÁO: Dùng điện thoại!\n", 'ALERT')
                    show_alert_banner_text("CẢNH BÁO: DÙNG ĐIỆN THOẠI!", duration=8000)
        else:
            phone_detect_start = None
            phone_alerted = False

        # overlay drawing removed per user's request (text-only alerts)
        # Hiển thị frame lên `video_label` (Tkinter) bằng Pillow nếu có
        try:
            if PIL_AVAILABLE and video_label is not None:
                # Downscale image to video display width to reduce conversion cost
                try:
                    h0, w0 = original_img.shape[:2]
                    out_w = VIDEO_DISPLAY_WIDTH
                    out_h = int(out_w * h0 / w0)
                    small = cv2.resize(original_img, (out_w, out_h))
                    img_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    imgtk = ImageTk.PhotoImage(image=pil_img)
                    # schedule update on main thread; throttle to once every 1/N frames to avoid UI lag
                    if frame_idx % max(1, SLEEP_INFER_EVERY) == 0:
                        video_label.imgtk = imgtk
                        video_label.after(0, lambda: video_label.config(image=video_label.imgtk))
                except Exception:
                    pass
            else:
                # fallback to cv2 window if Pillow not available
                try:
                    # If Pillow isn't available and we're using cv2 window, only refresh occasionally
                    if frame_idx % 2 == 0:
                        cv2.imshow("Camera - Giam sat tai xe", original_img)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except Exception:
                    pass
        except Exception:
            pass

        # increment frame index for throttling decisions
        frame_idx += 1

    cap.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

# ==== DỪNG WEBCAM ====
def stop_camera():
    global stop_webcam
    stop_webcam = True


def open_map_manual(text_widget):
    """Open map manually from GUI button: get current location and nearest place then open map."""
    try:
        import dinh_vi
        with dinh_vi.location_lock:
            loc = dict(dinh_vi.current_location)
        lat = loc.get("lat")
        lon = loc.get("lon")
            # no automatic place lookup; just show a basic map centered on current location
        if lat and lon:
            try:
                import folium, webbrowser
                m = folium.Map(location=[lat, lon], zoom_start=13)
                folium.Marker([lat, lon], popup=f"Vị trí hiện tại ({lat:.6f},{lon:.6f})", icon=folium.Icon(color="red", icon="car", prefix='fa')).add_to(m)
                out_path = os.path.join(os.path.dirname(__file__), "manual_map.html")
                m.save(out_path)
                webbrowser.open_new_tab(f"file:///{out_path}")
                text_widget.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] Mở bản đồ (thủ công).\n")
            except Exception as e:
                text_widget.insert(tk.END, f"[LỖI mở bản đồ] {e}\n")
        else:
            text_widget.insert(tk.END, "Không có tọa độ hiện tại để mở bản đồ.\n")
        text_widget.see(tk.END)
    except Exception as e:
        try:
            text_widget.insert(tk.END, f"[LỖI mở bản đồ] {e}\n")
            text_widget.see(tk.END)
        except:
            print(f"[LỖI mở bản đồ] {e}")


# `fetch_and_show_firebase` test helper removed from GUI

# ==== GIAO DIỆN TKINTER ====
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Giám sát tài xế - AI Việt Nam")
    root.geometry("900x640")

    # Header
    header = tk.Frame(root, bg="#f5f5f5")
    header.pack(fill=tk.X)
    tk.Label(header, text="HỆ THỐNG GIÁM SÁT TÀI XẾ", font=("Arial", 20, "bold"), fg="#d32f2f", bg="#f5f5f5").pack(pady=12)

    # Main content: left controls + right log
    main = tk.Frame(root)
    main.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

    # Left: controls
    left = tk.Frame(main, width=320)
    left.pack(side=tk.LEFT, fill=tk.Y, padx=(0,12))
    left.pack_propagate(False)

    status_lbl = tk.Label(left, text="Trạng thái: Chưa chạy", anchor="w", font=("Arial", 10))
    status_lbl.pack(fill=tk.X, pady=(0,8))

    # Counters for yawns and long-eye closures
    counter_lbl = tk.Label(left, text="Ngáp: 0 | Nhắm dài: 0", anchor="w", font=("Arial", 10))
    counter_lbl.pack(fill=tk.X, pady=(0,8))
    phone_lbl = tk.Label(left, text="Điện thoại: Không", anchor="w", font=("Arial", 10))
    phone_lbl.pack(fill=tk.X, pady=(0,8))

    # Test sound buttons removed to reduce UI clutter and avoid accidental playback

    # Buttons
    tk.Button(left, text="MỞ WEBCAM",
              command=lambda: [status_lbl.config(text="Trạng thái: Webcam mở"), start_dinh_vi_if_needed(text_output), threading.Thread(target=run_detection, args=(video_label, text_output), daemon=True).start()],
              bg="#4caf50", fg="white", width=20, height=2).pack(pady=6)
    tk.Button(left, text="TẮT WEBCAM", command=lambda: [stop_camera(), status_lbl.config(text="Trạng thái: Webcam tắt")],
              bg="#f44336", fg="white", width=20, height=2).pack(pady=6)
    tk.Button(left, text="MỞ BẢN ĐỒ", command=lambda: threading.Thread(target=open_map_manual, args=(text_output,), daemon=True).start(),
              bg="#2196f3", fg="white", width=20, height=2).pack(pady=6)
    # 'KIỂM TRA FIREBASE' button removed to avoid test/debug action in production UI

    # Overlay display disabled and UI control removed per user request


    # Center: video display (placeholder label)
    center = tk.Frame(main, width=480, bg="#000000")
    center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    center.pack_propagate(False)
    video_label = tk.Label(center, bg="#000000")
    video_label.pack(fill=tk.BOTH, expand=True)

    # Right: log area
    right = tk.Frame(main, width=320)
    right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    right.pack_propagate(False)
    text_output = scrolledtext.ScrolledText(right, height=22, font=("Courier", 10))
    text_output.pack(padx=4, pady=2, fill=tk.BOTH, expand=True)
    text_output.insert(tk.END, "Hệ thống sẵn sàng. Nhấn 'MỞ WEBCAM' để bắt đầu.\n")
    text_output.see(tk.END)

    # Thông báo trạng thái hiển thị video (Pillow cần thiết để nhúng vào Tk)
    if PIL_AVAILABLE:
        text_output.insert(tk.END, "[INFO] Embedded video: Pillow detected — video sẽ hiển thị trong giao diện.\n")
    else:
        text_output.insert(tk.END, "[WARN] Embedded video unavailable: hãy cài Pillow để nhúng khung camera. Chạy: `pip install pillow`\n")
    text_output.see(tk.END)

    # Configure a larger, colored 'ALERT' tag for prominent messages
    try:
        alert_font = tkfont.Font(family="Helvetica", size=14, weight="bold")
        text_output.tag_configure('ALERT', foreground='red', font=alert_font)
    except Exception:
        try:
            text_output.tag_configure('ALERT', foreground='red')
        except Exception:
            pass

    # NOTE: dinh_vi monitoring will start when webcam is opened to avoid alerts before webcam is started

    # Cập nhật UI định kỳ: hiển thị vị trí hiện tại từ dinh_vi (nếu có)
    def _periodic_update():
        try:
            import dinh_vi
            with dinh_vi.location_lock:
                loc = dict(dinh_vi.current_location)
            lat = loc.get("lat")
            lon = loc.get("lon")
            addr = loc.get("address")
            if lat is not None and lon is not None:
                try:
                    status_lbl.config(text=f"Vị trí: {lat:.6f}, {lon:.6f}")
                except Exception:
                    status_lbl.config(text=f"Vị trí: {lat}, {lon}")
            else:
                status_lbl.config(text=f"Vị trí: Chưa có")
        except Exception:
            status_lbl.config(text="Vị trí: Không khởi tạo")
        root.after(2000, _periodic_update)

    _periodic_update()
    root.mainloop()