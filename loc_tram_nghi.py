import pickle

# Đổi tên file nếu cần
with open("vietnam_roads_caotoc_2025.pkl", "rb") as f:
    data = pickle.load(f)

# Lấy 100 đoạn đầu tiên có chứa chữ "cao" hoặc "tốc" hoặc "CT"
samples = []
for r in data:
    t = str(r.get("type", ""))
    n = str(r.get("name", "")) + str(r.get("ref", ""))
    if "cao" in t.lower() or "tốc" in t.lower() or "otoc" in t or "CT" in n or "cao tốc" in n.lower():
        samples.append({
            "type": repr(r.get("type")),      # in cả ký tự ẩn như \n, space...
            "name": r.get("name"),
            "ref": r.get("ref"),
            "highway": r.get("highway", "không có")
        })
        if len(samples) >= 20:  # chỉ lấy 20 đoạn là đủ
            break

# Lưu thành file nhỏ để gửi mình
with open("MAU_CHECK_LOI.txt", "w", encoding="utf-8") as f:
    for i, s in enumerate(samples):
        f.write(f"Đoạn {i+1}:\n")
        f.write(f"  type   = {s['type']}\n")
        f.write(f"  name   = {s['name']}\n")
        f.write(f"  ref    = {s['ref']}\n")
        f.write(f"  highway= {s['highway']}\n\n")

print("ĐÃ TẠO FILE: MAU_CHECK_LOI.txt")
print("Gửi mình file này là mình sửa đúng 100% ngay!")