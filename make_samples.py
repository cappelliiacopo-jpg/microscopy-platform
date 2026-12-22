
import os
import numpy as np, tifffile
from PIL import Image
from skimage import draw

os.makedirs("samples_simple", exist_ok=True)

def make(n=12, size=256, seed=0, radius=10, noise=0.03):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32); centers = []
    while len(centers) < n:
        c = rng.integers(25, size - 25, 2)
        if all(np.hypot(*(c - o)) > 40 for o in centers):
            centers.append(c)
            rr, cc = draw.disk(c, radius, shape=img.shape); img[rr, cc] = 0.8
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1)

def u8(a): return (a * 255).astype("uint8")

a = make()
Image.fromarray(u8(a)).save("samples_simple/01_base_12.png")
tifffile.imwrite("samples_simple/02_16bit_12.tif", (a * 65535).astype("uint16"))
Image.fromarray(u8(np.dstack([a, a * 0.5, a * 0.2]))).save("samples_simple/03_rgb_12.png")
tifffile.imwrite("samples_simple/04_2canali_12.tif", np.stack([u8(a), u8(a * 0.3)]))  

pos = [(30, 30), (30, 100), (30, 170), (30, 230), (100, 30), (100, 100),
       (100, 170), (100, 230), (170, 30), (170, 100), (170, 170), (170, 230)]
planes = []
for k in range(6):
    p = np.zeros((256, 256), np.float32)
    for c in pos[2 * k: 2 * k + 2]:
        rr, cc = draw.disk(c, 10, shape=p.shape); p[rr, cc] = 0.8
    planes.append(u8(p))
tifffile.imwrite("samples_simple/05_stack6_zslice.tif", np.stack(planes))
Image.fromarray(np.zeros((256, 256), "uint8")).save("samples_simple/06_vuota.png")
open("samples_simple/07_non_immagine.png", "w").write("ciao")


t = np.zeros((128, 128), np.float32)
for c in ((40, 40), (40, 58), (90, 90)):
    rr, cc = draw.disk(c, 12, shape=t.shape); t[rr, cc] = 0.9
Image.fromarray(u8(t)).save("samples_simple/08_a_contatto.png")


base = make(seed=3) * 0.45                       
g = np.clip(base + np.linspace(0, 0.5, 256)[None, :], 0, 1)   
Image.fromarray(u8(g)).save("samples_simple/09_gradiente_12.png")
print("samples created in ./samples_simple")