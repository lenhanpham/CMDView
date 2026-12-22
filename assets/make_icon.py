# Tạo icon: phức bát diện; ba trục liên kết tô màu như trục X (đỏ), Y (lục), Z (lam)
import numpy as np
from PIL import Image, ImageDraw
N = 1024

def sphere(img, x, y, r, rgb):
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    dx, dy = (xx - x) / r, (yy - y) / r
    d = np.hypot(dx, dy)
    light = np.hypot(dx + .35, dy + .4)
    col = np.array(rgb) * np.clip(1.25 - .55 * light, .45, 1.2)[..., None]
    gloss = np.clip(1 - light / .42, 0, 1)[..., None] ** 2
    col = np.clip(col + (255 - col) * gloss * .9, 0, 255)
    a = np.clip((1 - d) * r, 0, 1) * 255
    img.alpha_composite(Image.fromarray(np.dstack([col, a]).astype(np.uint8), "RGBA"))

# Nền bo góc, chuyển màu xanh đêm
t = np.linspace(0, 1, N)[:, None, None]
grad = (np.array([38, 58, 96]) * (1 - t) + np.array([10, 16, 32]) * t) * np.ones((N, N, 1))
mask = Image.new("L", (N, N), 0)
ImageDraw.Draw(mask).rounded_rectangle([24, 24, N - 24, N - 24], 220, fill=255)
img = Image.new("RGBA", (N, N))
img.paste(Image.fromarray(grad.astype(np.uint8)), (0, 0), mask)

c = (512, 512)
red, green, blue = (240, 72, 72), (60, 200, 110), (70, 140, 255)
# (vị trí, bán kính, màu, ở phía trước?)
ligands = [((512, 170), 100, green, False), ((842, 440), 96, red, False), ((700, 270), 74, blue, False),
           ((512, 854), 100, green, True), ((182, 584), 96, red, True), ((324, 754), 120, blue, True)]
for front in (False, True):
    for p, r, col, f in ligands:
        if f != front: continue
        d = ImageDraw.Draw(img)
        d.line([c, p], fill=(10, 16, 32, 255), width=66)
        d.line([c, p], fill=col + (255,), width=46)
        if front: sphere(img, *p, r, col)
    if not front:
        for p, r, col, f in ligands:
            if not f: sphere(img, *p, r, col)
        sphere(img, *c, 178, (196, 176, 255))
# Vẽ lại tâm trước các liên kết phía trước
sphere(img, *c, 178, (196, 176, 255))
for p, r, col, f in ligands:
    if f: sphere(img, *p, r, col)

img.resize((256, 256), Image.LANCZOS).save("assets/icon.png")
img.resize((256, 256), Image.LANCZOS).save("assets/icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
open("assets/icon.rgba", "wb").write(img.resize((64, 64), Image.LANCZOS).tobytes())
# Ảnh xem trước ở nhiều kích thước
sheet = Image.new("RGBA", (440, 270), (225, 228, 232, 255))
x = 4
for s in (256, 64, 48, 32, 16):
    sheet.alpha_composite(img.resize((s, s), Image.LANCZOS), (x, 6))
    x += s + 6
sheet.save("/home/claude/icon_sheet.png")
