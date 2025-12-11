import threading
import time
import requests
import math
import os
import json
from datetime import datetime

# ---------------------------
# CONFIG FIREBASE
# ---------------------------
FIREBASE_URL = "https://dinh-vi-taixe-default-rtdb.firebaseio.com/gps.json"
HTTP_TIMEOUT = 10
SEARCH_RADIUS_M = 5000
USER_AGENT = "dinh_vi_no_audio/1.0"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

LOCAL_MAP_FEATURES = []

# ====================== TẢI BẢN ĐỒ LOCAL (TÙY CHỌN) ======================
def _load_local_map():
    global LOCAL_MAP_FEATURES
    try:
        base = os.path.dirname(__file__)
        path = os.path.join(base, "map_data.geojson")
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        feats = gj.get("features", [])
        out = []
        for ft in feats:
            geom = ft.get("geometry") or {}
            props = ft.get("properties") or {}
            coords = None
            if geom.get("type") == "Point":
                coords = geom.get("coordinates")
            else:
                c = geom.get("coordinates")
                if isinstance(c, list) and len(c) > 0:
                    while isinstance(c[0], list):
                        c = c[0]
                    coords = c
            if coords and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])
                out.append({"lat": lat, "lon": lon, "props": props})
        LOCAL_MAP_FEATURES = out
        print(f"[ĐỊNH VỊ] Đã tải {len(out)} điểm nghỉ từ map_data.geojson")
    except Exception as e:
        print(f"[ĐỊNH VỊ] Lỗi tải map local: {e}")

_load_local_map()

# ====================== KHOÁ & BIẾN TOÀN CỤC ======================
location_lock = threading.Lock()
current_location = {
    "address": "Chưa có GPS",
    "lat": None,
    "lon": None,
    "date": "",
    "time": "",
    "road": "normal"   # sẽ được dùng ở file chính
}

_stop_event = threading.Event()
last_firebase_data = None

# ====================== CÔNG THỨC KHOẢNG CÁCH ======================
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

# ====================== TÌM ĐIỂM NGHỈ GẦN NHẤT (LOCAL) ======================
def get_nearest_local_feature(lat, lon, max_distance_m=SEARCH_RADIUS_M):
    if not LOCAL_MAP_FEATURES:
        return None
    best = None
    best_d = float("inf")
    for f in LOCAL_MAP_FEATURES:
        d = haversine_m(lat, lon, f["lat"], f["lon"])
        if d < best_d:
            best_d = d
            best = f
    if best and best_d <= max_distance_m:
        out = dict(best)
        out["distance_m"] = int(best_d)
        return out
    return None

# ====================== LẤY DỮ LIỆU TỪ FIREBASE ======================
def fetch_from_firebase():
    try:
        r = session.get(FIREBASE_URL, timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            return r.json()
        else:
            print(f"[Firebase] HTTP {r.status_code}")
            return None
    except Exception as e:
        print(f"[Firebase] Lỗi kết nối: {e}")
        return None

# ====================== CHUYỂN ĐỔI LOẠI ĐƯỜNG (DÙNG TRONG FILE CHÍNH) ======================
def is_highway(lat, lon):
    """Trả về True nếu đang trên cao tốc (motorway/trunk), dùng trong file chính"""
    try:
        query = f'[out:json][timeout:10];way(around:50,{lat},{lon})["highway"~"motorway|trunk"];out center;'
        r = session.post("https://overpass-api.de/api/interpreter", data=query.encode('utf-8'), timeout=10)
        data = r.json().get("elements", [])
        return len(data) > 0
    except:
        return False

# ====================== VÒNG LẶP THEO DÕI FIREBASE ======================
def monitor_firebase():
    global last_firebase_data
    print("[ĐỊNH VỊ] Bắt đầu theo dõi Firebase...")
    while not _stop_event.is_set():
        try:
            data = fetch_from_firebase()
            if data and data != last_firebase_data:
                last_firebase_data = data

                lat = lon = None
                date = time_str = ""

                if isinstance(data, dict):
                    lat = data.get("latitude") or data.get("lat")
                    lon = data.get("longitude") or data.get("lng") or data.get("lon")
                    date = data.get("date", "")
                    time_str = data.get("time", "")

                    # hỗ trợ cấu trúc nested gps/{lat,lng}
                    if (lat is None or lon is None) and "gps" in data:
                        gps = data["gps"]
                        lat = lat or gps.get("latitude") or gps.get("lat")
                        lon = lon or gps.get("longitude") or gps.get("lng") or gps.get("lon")

                if lat is not None and lon is not None:
                    try:
                        latf = float(lat)
                        lonf = float(lon)
                    except:
                        continue

                    addr = f"GPS ESP8266 - {date} {time_str}".strip()

                    # Cập nhật biến toàn cục (dùng ở file chính)
                    with location_lock:
                        current_location.update({
                            "address": addr,
                            "lat": latf,
                            "lon": lonf,
                            "date": date,
                            "time": time_str,
                            "road": "highway" if is_highway(latf, lonf) else "normal"
                        })

                    print(f"[GPS] {latf:.6f}, {lonf:.6f} | {addr}")

                    # Gắn nơi nghỉ gần nhất (nếu có)
                    nf = get_nearest_local_feature(latf, lonf)
                    with location_lock:
                        if nf:
                            current_location["nearest_rest"] = nf
                        else:
                            current_location.pop("nearest_rest", None)

            time.sleep(3)  # kiểm tra mỗi 3 giây
        except Exception as e:
            print(f"[Lỗi monitor] {e}")
            time.sleep(5)

# ====================== KHỞI ĐỘNG ======================
def start_monitoring():
    threading.Thread(target=monitor_firebase, daemon=True).start()
    print("[ĐỊNH VỊ] Đã kết nối Firebase – đang chờ dữ liệu từ ESP8266...")

# ====================== DỪNG ======================
def stop_monitoring():
    _stop_event.set()

# ====================== CHẠY TRỰC TIẾP (TEST) =====================
if __name__ == "__main__":
    start_monitoring()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_monitoring()
        print("\n[ĐỊNH VỊ] Đã dừng.")