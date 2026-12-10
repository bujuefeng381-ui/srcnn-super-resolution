import os

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def count(d):
    fs = [f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".bmp"))]
    return sorted(fs)


print("数据集目录:", os.path.normpath(ROOT))
print()
for name in ["T91", "Set5", "Set14"]:
    fs = count(os.path.join(ROOT, name))
    sizes = [Image.open(os.path.join(ROOT, name, f)).size for f in fs]
    w = [s[0] for s in sizes]
    h = [s[1] for s in sizes]
    print(f"{name:<6}: {len(fs):>3} 张 | 尺寸 {min(w)}~{max(w)} x {min(h)}~{max(h)}")
print()
for name in ["Set5", "Set14"]:
    base = os.path.join(ROOT, "bench", name)
    for s in [2, 3, 4]:
        hr = [f for f in os.listdir(base) if f.endswith(f"_x{s}_HR.png")]
        lr = [f for f in os.listdir(base) if f.endswith(f"_x{s}_LR.png")]
        print(f"bench/{name} x{s}: HR {len(hr)} 张, LR {len(lr)} 张, 缩放比 {s}")
print()
print("T91 前 10 张:", ", ".join(count(os.path.join(ROOT, 'T91'))[:10]))
