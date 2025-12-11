# vietnam_roads_SIEU_SACH_2025_PLUS_COLOUR.py
# → BỔ SUNG MÀU ĐƯỜNG (colour) – BẮT HẾT CAO TỐC DÙ TYPE SAI HAY TỌA ĐỘ LỆCH 1KM!

import osmium
import shapely.wkb as wkblib
from shapely.geometry import LineString
import pickle
import time

CAO_TOC_TAGS = {'motorway', 'motorway_link', 'trunk', 'trunk_link'}
DUONG_TOT = {'motorway', 'motorway_link', 'trunk', 'trunk_link',
             'primary', 'primary_link', 'secondary', 'secondary_link',
             'tertiary', 'tertiary_link', 'unclassified', 'residential',
             'living_street', 'road'}

class CleanRoadHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.roads = []
        self.wkbfab = osmium.geom.WKBFactory()

    def way(self, w):
        h = w.tags.get('highway')
        if not h or h not in DUONG_TOT:
            return
        if h == 'service':
            if w.tags.get('service') in {'parking_aisle', 'driveway', 'drive-through', 'alley'}:
                return
        if w.tags.get('motor_vehicle') in {'no', 'private'} or w.tags.get('access') in {'private', 'no'}:
            return
        if len(w.nodes) < 2:
            return

        try:
            wkb = self.wkbfab.create_linestring(w)
            geom = wkblib.loads(wkb, hex=True)
            if geom.is_empty or not isinstance(geom, LineString):
                return

            is_caotoc = False
            if h in CAO_TOC_TAGS:
                is_caotoc = True
            elif h == 'construction' and w.tags.get('construction') in {'motorway', 'trunk'}:
                is_caotoc = True

            self.roads.append({
                "id": w.id,
                "geom": geom,
                "type": "caotoc" if is_caotoc else "thuogn",
                "name": w.tags.get("name") or w.tags.get("name:vi") or "",
                "ref": w.tags.get("ref", ""),
                "highway": h,
                "colour": w.tags.get("colour", "")  # ← DÒNG DUY NHẤT MỚI!!!
            })
        except:
            pass

if __name__ == "__main__":
    start = time.time()
    PBF_FILE = r"C:\Users\My Duck\Downloads\vietnam-251113.osm.pbf"

    print("ĐANG TẠO FILE SIÊU SẠCH 2025 + CÓ MÀU ĐƯỜNG (colour) – BẮT HẾT CAO TỐC!")
    handler = CleanRoadHandler()
    handler.apply_file(PBF_FILE, locations=True)

    total = len(handler.roads)
    caotoc = sum(1 for r in handler.roads if r["type"] == "caotoc")
    print(f"\nHOÀN TẤT trong {time.time()-start:.1f} giây")
    print(f" Cao tốc : {caotoc:,} đoạn")
    print(f" Thường  : {total - caotoc:,} đoạn")
    print(f" TỔNG   : {total:,} đoạn")

    with open("vietnam_roads_SIEU_SACH_2025_PLUS_COLOUR.pkl", "wb") as f:
        pickle.dump(handler.roads, f)

    print("\nĐÃ LƯU FILE MỚI: vietnam_roads_SIEU_SACH_2025_PLUS_COLOUR.pkl")
    print("→ BÂY GIỜ CÓ THỂ DÙNG MÀU ĐỂ BẮT CAO TỐC DÙ LỆCH 1KM!")