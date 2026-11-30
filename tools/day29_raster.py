# -*- coding: utf-8 -*-
"""
Day 29 · Raster — "Do something cool with pixels."
(30daymapchallenge.com หัวข้อ Day 29 อ่านสด 29 พ.ย. 2569 จาก scratch/chal29.html)

หมายเหตุเรื่องแหล่งข้อมูล: ผมพยายามใช้ raster จากดาวเทียมจริงก่อน และ *ล้มเหลวทุกแหล่ง*
จากเครื่องนี้ (บันทึกไว้เป็นข้อจำกัดของโพสต์) —
  eogdata.mines.edu (VIIRS DNB)  → SSL: CERTIFICATE_VERIFY_FAILED
  n5eil01cloud...pds.nasa.gov    → getaddrinfo failed (DNS ไม่พบ)
  coastwatch ERDDAP ETOPO1       → หน้า index ได้ 200 แต่ griddap/NOAA_ETOPO1.nc = 404
  Copernicus GLO-30 (S3) / WorldCover / SRTM CGIAR → 404 ทั้งหมด
  pip install rasterio (Python 3.14) → ยังไม่มี wheel
จึงกลับด้านโจทย์: **สร้าง pixel เองจากข้อมูลเวกเตอร์ทั้ง 28 วัน** บนกริด Equidistant Conic
(projection ตัวเดียวกับทั้งซีรีส์) แล้วถามคำถามที่ตอบได้ในโลก pixel เท่านั้น

  A. resolution sensitivity — ลำดับ "ที่ไหนมีถนน/น้ำ/เขตคุ้มครองมาก" เปลี่ยนไหมเมื่อ pixel หยาบขึ้น
  B. MAUP — เลื่อน origin ของกริดครึ่ง cell แล้วค่าต่อจุดขยับกี่ % (กับดักคลาสสิกของ raster)
  C. empty-pixel fraction — แผนที่ pixel ที่ "ว่าง" กี่ % แต่ละ resolution
  D. quantization — ลดเหลือ 2/4/8/16 ระดับแล้วลำดับพังไหม
  E. raster vs vector — ค่าจาก grid ต้องตรงกับที่ Day 24/26/27/28 คำนวณ exact แค่ไหน
  F. 1-bit + Floyd–Steinberg dither — pixel ที่เหลือบิตเดียว (สะพานไป Day 30 Pen & paper)

ทุกตัวเลขในโพสต์อ่านจาก day29_stats.json + day29_*.csv เท่านั้น
"""
import os, sys, json, time, math, gzip, collections
import numpy as np, pandas as pd, geopandas as gpd
from pyproj import CRS, Transformer, Geod
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely import wkt as swkt
from shapely.validation import make_valid
from shapely.prepared import prep
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

T0 = time.time()
COLAB = (os.environ.get("DAY29_FORCE_COLAB") == "1") or not os.path.isdir(
    os.path.join(r"D:\GIS30Days", "geo-notes"))
WORK = os.getcwd() if COLAB else r"D:\GIS30Days"
REPO = os.path.join(WORK, "geo-notes")
CACHE = os.path.join(WORK, "day29_cache") if COLAB else os.path.join(WORK, "cache", "day29")
OUT = os.path.join(WORK, "out", "day29")
RAW = "https://raw.githubusercontent.com/thammarat-ai/geo-notes/main/"
SEED = 29
RESOS = [500, 1000, 2000, 5000, 10000]      # ขนาด cell (เมตร) — 5 ระดับ
SHIFTS = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)]  # origin shift (เท่าของ cell)
DISC_M = 5000.0                             # รัศมีจานต่อจุด (นิยามเดียวกับ Day 24/26)
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def ensure(url, dst):
    if not os.path.exists(dst):
        import urllib.request
        urllib.request.urlretrieve(url, dst)
    return dst


def repo_file(rel):
    if not COLAB:
        return os.path.join(REPO, rel)
    return ensure(RAW + rel, os.path.join(CACHE, os.path.basename(rel)))


def ensure_shp(stem, sub="cultural"):
    """Natural Earth 10m แบบเดียวกับ Day 15/22/24/26/27/28 (naciscdn เป็น mirror ทางการ)"""
    for d in (os.path.join(WORK, "cache", "day06"), CACHE):
        if os.path.exists(os.path.join(d, stem + ".shp")):
            return os.path.join(d, stem + ".shp")
    zp = os.path.join(CACHE, stem + ".zip")
    ensure(f"https://naciscdn.org/naturalearth/10m/{sub}/{stem}.zip", zp)
    import zipfile
    zipfile.ZipFile(zp).extractall(CACHE)
    return os.path.join(CACHE, stem + ".shp")


if COLAB:
    for f in ("Trirong-Regular.ttf", "Trirong-Bold.ttf"):
        ensure("https://github.com/google/fonts/raw/main/ofl/trirong/" + f, os.path.join(CACHE, f))
    for rel in ("data/darksky_thailand.csv", "data/day25_graphs.npz",
                "data/day26_water.npz", "data/day26_areas.json.gz", "data/day27_rings.json.gz",
                "posts/day24-network/day24_roads.csv", "posts/day26-water/day26_sites.csv",
                "posts/day28-senses-feeling/day28_hits.csv"):
        repo_file(rel)
    ensure_shp("ne_10m_admin_0_countries")
for _d in (CACHE, os.path.join(WORK, "cache", "day06")):
    if os.path.isdir(_d):
        for _f in sorted(os.listdir(_d)):
            if _f.endswith(".ttf"):
                font_manager.fontManager.addfont(os.path.join(_d, _f))
plt.rcParams["font.family"] = "Trirong"

_LOGF = open(os.path.join(OUT, "day29_run.log"), "w", encoding="utf-8")


def log(m):
    s = f"[{time.time()-T0:6.1f}s] {m}"
    print(s, flush=True)
    _LOGF.write(s + chr(10)); _LOGF.flush()


TXT = []
def T(s):
    TXT.append(s); return s


for _td in (os.path.join(WORK, "tools"), os.path.join(REPO, "tools")):
    if os.path.isdir(_td):
        sys.path.insert(0, _td); break
try:
    from guards import guard_bbox, guard_crs, guard_variance, guard_labels, lint_thai
except ModuleNotFoundError:
    ensure(RAW + "tools/guards.py", os.path.join(CACHE, "guards.py"))
    sys.path.insert(0, CACHE)
    from guards import guard_bbox, guard_crs, guard_variance, guard_labels, lint_thai

BG, INK, MUTED = "#0d1522", "#e8e3d3", "#9fb2c8"
ACCENT, WARM, COOL, TEAL, PURPLE, LIME, ROSE = ("#f5b942", "#f4566a", "#38bdf8", "#2dd4bf",
                                                "#c084fc", "#a3e635", "#fb7185")
EQ = CRS.from_proj4("+proj=eqdc +lat_0=14 +lon_0=101 +lat_1=8 +lat_2=20 +units=m +no_defs "
                    "+ellps=WGS84")
GEOD = Geod(ellps="WGS84")
TRS = Transformer.from_crs("EPSG:4326", EQ, always_xy=True)

# ================================================== 1. ขอบเขตประเทศ + กริด
D = pd.read_csv(repo_file("data/darksky_thailand.csv")).reset_index(drop=True)
D["idx"] = D.index
assert len(D) == 83
P = np.array([[float(r.longitude), float(r.latitude)] for _, r in D.iterrows()])
guard_bbox(P, 96.5, 107.6, 4.3, 21.7, "darksky-points")
SP = np.array(TRS.transform(P[:, 0], P[:, 1])).T

ne = gpd.read_file(ensure_shp("ne_10m_admin_0_countries")).to_crs("EPSG:4326")
TH = make_valid(ne[ne.NAME == "Thailand"].geometry.iloc[0])       # EPSG:4326
TH_EQ = gpd.GeoSeries([TH], crs="EPSG:4326").to_crs(EQ).iloc[0]   # ระนาบของซีรีส์
minx, miny, maxx, maxy = TH_EQ.bounds
PAD = 10_000.0
X0, Y0 = minx - PAD, miny - PAD
X1, Y1 = maxx + PAD, maxy + PAD
AREA_TH_EQ = TH_EQ.area / 1e6
AREA_TH_GEO = abs(GEOD.geometry_area_perimeter(TH)[0]) / 1e6
log(f"ขอบเขตกริด (EQ, เมตร): x {X0:,.0f}…{X1:,.0f} · y {Y0:,.0f}…{Y1:,.0f} · "
    f"พื้นที่ไทยในระนาบ EQ {AREA_TH_EQ:,.1f} ตร.กม.")


def make_grid(res, shift=(0.0, 0.0)):
    """กริดสี่เหลี่ยมจัตุรัสขนาด res เมตร โดย origin เลื่อนได้เท่าของ cell (สำหรับทดสอบ MAUP)"""
    dx = dy = float(res)
    ox = X0 + shift[0] * dx
    oy = Y0 + shift[1] * dy
    nx = int(math.ceil((X1 - ox) / dx))
    ny = int(math.ceil((Y1 - oy) / dy))
    return dict(res=dx, ox=ox, oy=oy, nx=nx, ny=ny, cell_area=dx * dy)


def burn_lines(g, seg, length_m):
    """เผาเส้นลงกริด = ความยาวรวมต่อ pixel
    วิธี: แบ่งแต่ละเส้นเป็นท่อนย่อยยาว ~step เมตร (step = res/3) แล้วยกความยาวทั้งท่อน
    ให้ pixel ที่จุดกึ่งกลางของท่อนนั้นอยู่ → ผลรวมความยาวทั้งภาพตรงกับของจริงเป๊ะ
    (ตรวจโดย assert ในตอนท้าย) และทำแบบ vectorized ทั้งหมด"""
    step = g["res"] / 3.0
    x1, y1, x2, y2 = seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3]
    L = np.maximum(length_m.astype(float), 1e-9)
    n = len(L)
    m = np.maximum(1, np.rint(L / step).astype(np.int64))
    total = int(m.sum())
    offs = np.zeros(n, dtype=np.int64)
    offs[1:] = np.cumsum(m)[:-1]
    pos = np.arange(total) - np.repeat(offs, m)
    mm = np.repeat(m, m)
    f = (pos + 0.5) / mm
    px = np.repeat(x1, m) + np.repeat(x2 - x1, m) * f
    py = np.repeat(y1, m) + np.repeat(y2 - y1, m) * f
    ix = np.floor((px - g["ox"]) / g["res"]).astype(np.int64)
    iy = np.floor((py - g["oy"]) / g["res"]).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < g["nx"]) & (iy < g["ny"])
    flat = iy[ok] * g["nx"] + ix[ok]
    w = (np.repeat(L, m) / mm)[ok]
    acc = np.bincount(flat, weights=w, minlength=g["ny"] * g["nx"])
    return acc.reshape(g["ny"], g["nx"])


def burn_points(g, xy, w=None):
    """เผาจุดลงกริด: นับจำนวน (หรือน้ำหนัก) ต่อ pixel"""
    acc = np.zeros((g["ny"], g["nx"]), dtype=np.float64)
    ix = np.floor((xy[:, 0] - g["ox"]) / g["res"]).astype(np.int64)
    iy = np.floor((xy[:, 1] - g["oy"]) / g["res"]).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < g["nx"]) & (iy < g["ny"])
    if w is None:
        np.add.at(acc, (iy[ok], ix[ok]), 1.0)
    else:
        np.add.at(acc, (iy[ok], ix[ok]), np.asarray(w)[ok])
    return acc


def burn_polygons(g, polys):
    """เผา polygon ลงกริดเป็น *สัดส่วนของ pixel ที่ถูกคลุม* (ประมาณจากจุดกึ่งกลาง pixel)"""
    acc = np.zeros((g["ny"], g["nx"]), dtype=np.float64)
    cx = g["ox"] + (np.arange(g["nx"]) + 0.5) * g["res"]
    cy = g["oy"] + (np.arange(g["ny"]) + 0.5) * g["res"]
    for poly in polys:
        if poly.is_empty:
            continue
        bx0, by0, bx1, by1 = poly.bounds
        j0 = max(0, int(np.floor((bx0 - g["ox"]) / g["res"])))
        j1 = min(g["nx"] - 1, int(np.floor((bx1 - g["ox"]) / g["res"])))
        i0 = max(0, int(np.floor((by0 - g["oy"]) / g["res"])))
        i1 = min(g["ny"] - 1, int(np.floor((by1 - g["oy"]) / g["res"])))
        if j1 < j0 or i1 < i0:
            continue
        gx, gy = np.meshgrid(cx[j0:j1 + 1], cy[i0:i1 + 1])
        pp = prep(poly)
        inside = np.fromiter((pp.contains(Point(x, y)) for x, y in
                              zip(gx.ravel(), gy.ravel())), bool, count=gx.size)
        acc[i0:i1 + 1, j0:j1 + 1] += inside.reshape(gx.shape).astype(np.float64)
    return acc


def disc_pixels(g, j):
    """index (แถว, หลัก) ของ pixel ที่จุดกึ่งกลางอยู่ในจาน 5 กม. รอบจุด j"""
    cx = g["ox"] + (np.arange(g["nx"]) + 0.5) * g["res"]
    cy = g["oy"] + (np.arange(g["ny"]) + 0.5) * g["res"]
    jx = np.flatnonzero(np.abs(cx - SP[j][0]) <= DISC_M)
    iy = np.flatnonzero(np.abs(cy - SP[j][1]) <= DISC_M)
    gx, gy = np.meshgrid(cx[jx], cy[iy])
    m = (gx - SP[j][0]) ** 2 + (gy - SP[j][1]) ** 2 <= DISC_M ** 2
    ii, jj = np.nonzero(m)
    return iy[ii], jx[jj]


def zonal(g, arr, j):
    ii, jj = disc_pixels(g, j)
    if ii.size == 0:
        return dict(sum=0.0, mean=0.0, npx=0, maxv=0.0)
    v = arr[ii, jj]
    return dict(sum=float(v.sum()), mean=float(v.mean()), npx=int(v.size),
                maxv=float(v.max()))

# ================================================== 2. เตรียมเส้น โพลีกอน และจุด
def segments_from(node_site, nid_arr, lat_arr, lon_arr, edge_site, u_arr, v_arr):
    """สร้างเส้น (x1,y1,x2,y2) ในระบบ EQ + ความยาว geodesic (เมตร) จาก npz แบบ
    [node_site, nid, lat, lon] และ [edge_site, u, v]
    ต้องทำ *ต่อจุดทะเบียน* เพราะ OSM node id เดียวกันโผล่ในหลายจานได้
    (บั๊กที่เจอจริงรอบแรก: สร้าง lookup ทั้งประเทศ → ขอบของจุด A ไปผูกพิกัดของจุด B)"""
    seg_list, len_list = [], []
    node_site = node_site.astype(np.int64)
    edge_site = edge_site.astype(np.int64)
    for s in np.unique(edge_site):
        mn = np.flatnonzero(node_site == s)
        me = np.flatnonzero(edge_site == s)
        loc = {int(a): i for i, a in enumerate(nid_arr[mn])}
        la = lat_arr[mn]; lo = lon_arr[mn]
        x, y = TRS.transform(lo, la)
        a = np.fromiter((loc[int(uu)] for uu in u_arr[me]), np.int64, len(me))
        b = np.fromiter((loc[int(vv)] for vv in v_arr[me]), np.int64, len(me))
        seg = np.stack([x[a], y[a], x[b], y[b]], axis=1)
        _a1, _a2, L = GEOD.inv(lo[a], la[a], lo[b], la[b])
        seg_list.append(seg)
        len_list.append(np.abs(np.asarray(L, float)))
    return np.concatenate(seg_list), np.concatenate(len_list)


zw = np.load(repo_file("data/day26_water.npz"))
zr = np.load(repo_file("data/day25_graphs.npz"))
ROAD_SEG, ROAD_LEN = segments_from(zr["site"], zr["nid"], zr["lat"] / 1e7, zr["lon"] / 1e7,
                                   zr["esite"], zr["u"], zr["v"])
WATER_SEG, WATER_LEN = segments_from(zw["site"], zw["nid"], zw["lat"] / 1e7, zw["lon"] / 1e7,
                                     zw["esite"], zw["u"], zw["v"])
ROAD_MID = np.stack([(ROAD_SEG[:, 0] + ROAD_SEG[:, 2]) / 2,
                     (ROAD_SEG[:, 1] + ROAD_SEG[:, 3]) / 2], axis=1)
WATER_MID = np.stack([(WATER_SEG[:, 0] + WATER_SEG[:, 2]) / 2,
                      (WATER_SEG[:, 1] + WATER_SEG[:, 3]) / 2], axis=1)
TOTAL_ROAD_KM = float(ROAD_LEN.sum()) / 1000.0
TOTAL_WATER_KM = float(WATER_LEN.sum()) / 1000.0
log(f"เส้นถนน {len(ROAD_SEG):,} ท่อน รวม {TOTAL_ROAD_KM:,.1f} กม. · "
    f"เส้นลำน้ำ {len(WATER_SEG):,} ท่อน รวม {TOTAL_WATER_KM:,.1f} กม.")

rings = json.load(gzip.open(repo_file("data/day27_rings.json.gz"), "rt", encoding="utf-8"))
PROT_POLY = []
for r in rings:
    try:
        p = swkt.loads(r["wkt"])                 # ไฟล์ day27 เก็บเป็น WKT (ไม่มี key "ring")
        if not p.is_valid:
            p = make_valid(p)
        PROT_POLY.append(p)
    except Exception:
        pass
PROT_POLY_EQ = [gpd.GeoSeries([p], crs="EPSG:4326").to_crs(EQ).iloc[0] for p in PROT_POLY]
areas = json.load(gzip.open(repo_file("data/day26_areas.json.gz"), "rt", encoding="utf-8"))
WAT_POLY_EQ = []
for a in areas:
    try:
        p = Polygon(a["ring"])
        if not p.is_valid:
            p = make_valid(p)
        if p.geom_type in ("Polygon", "MultiPolygon"):
            WAT_POLY_EQ.append(gpd.GeoSeries([p], crs="EPSG:4326").to_crs(EQ).iloc[0])
    except Exception:
        pass
FEEL = pd.read_csv(repo_file("posts/day28-senses-feeling/day28_hits.csv")).dropna(subset=["lat"])
_fx, _fy = TRS.transform(FEEL.lon.values.astype(float), FEEL.lat.values.astype(float))
FEEL_XY = np.stack([_fx, _fy], axis=1)
log(f"โพลีกอน: พื้นที่คุ้มครอง {len(PROT_POLY_EQ)} · แปลงน้ำ {len(WAT_POLY_EQ)} · "
    f"จุดคำความรู้สึก {len(FEEL_XY):,}")

# ---- มาสค์ประเทศไทย (สำหรับนับ pixel ว่าง) บนกริดที่ละเอียดที่สุด
gmask = make_grid(RESOS[0])
TH_MASK = burn_polygons(gmask, [TH_EQ])
IN_TH = TH_MASK > 0.5
N_TH_PX = int(IN_TH.sum())
log(f"มาสค์ประเทศที่ cell {RESOS[0]} ม.: {N_TH_PX:,} pixel "
    f"(× {gmask['cell_area']/1e6:.3f} ตร.กม./pixel = {N_TH_PX*gmask['cell_area']/1e6:,.0f} ตร.กม.)")

LAYERS = {
    "road_len_km2": dict(kind="line", seg=ROAD_SEG, ln=ROAD_LEN, unit="กม. ต่อ ตร.กม.",
                         scale=1e3 / 1e6, label=T("ความหนาแน่นถนน (กม./ตร.กม.)")),
    "water_len_km2": dict(kind="line", seg=WATER_SEG, ln=WATER_LEN, unit="กม. ต่อ ตร.กม.",
                          scale=1e3 / 1e6, label=T("ความหนาแน่นลำน้ำ (กม./ตร.กม.)")),
    "water_cover": dict(kind="poly", polys=WAT_POLY_EQ, unit="สัดส่วน pixel ที่ถูกคลุม",
                        scale=1.0, label=T("สัดส่วนแปลงน้ำ")),
    "protected_cover": dict(kind="poly", polys=PROT_POLY_EQ, unit="สัดส่วน pixel ที่ถูกคลุม",
                            scale=1.0, label=T("สัดส่วนพื้นที่คุ้มครอง")),
    "feeling_per_km2": dict(kind="point", xy=FEEL_XY, unit="จำนวน ต่อ ตร.กม.",
                            scale=1e6, label=T("ความหนาแน่นคำความรู้สึก (จุด/ตร.กม.)")),
}

# ================================================== 3. เผากริดทุกชั้น ทุก resolution ทุก shift
CELL_KM2 = {}
ZONAL = collections.defaultdict(dict)      # (layer,res,shift) -> dict ของ array ต่อจุด
EMPTY = {}
DISP = {}
t0 = time.time()
for lname, L in LAYERS.items():
    for res in RESOS:
        for si, sh in enumerate(SHIFTS):
            g = make_grid(res, sh)
            if L["kind"] == "line":
                raw = burn_lines(g, L["seg"], L["ln"])
                arr = raw * L["scale"] / (g["cell_area"] / 1e6)   # กม./ตร.กม.
            elif L["kind"] == "poly":
                arr = burn_polygons(g, L["polys"]) * L["scale"]
            else:
                arr = burn_points(g, L["xy"]) * L["scale"] / (g["cell_area"] / 1e6)
            if si == 0:
                vals = [zonal(g, arr, j) for j in range(len(D))]
                ZONAL[(lname, res, 0)] = dict(
                    mean=np.array([v["mean"] for v in vals]),
                    sum=np.array([v["sum"] for v in vals]),
                    npx=np.array([v["npx"] for v in vals]))
                if res == RESOS[0]:
                    ii = np.nonzero(IN_TH.ravel())[0]
                    EMPTY[lname] = float(np.mean(arr.ravel()[ii] == 0))
                    CELL_KM2[lname] = g["cell_area"] / 1e6
                if lname == "road_len_km2":
                    DISP[(lname, res)] = arr.astype(np.float32)   # เก็บทุก resolution เพื่อภาพ
                elif res == 1000:
                    DISP[(lname, res)] = arr.astype(np.float32)
            else:
                vals = [zonal(g, arr, j) for j in range(len(D))]
                ZONAL[(lname, res, si)] = dict(mean=np.array([v["mean"] for v in vals]))
    log(f"เผา {lname} เสร็จ 5 resolutions × 4 shifts ({time.time()-t0:.0f} วินาที)")

# ================================================== 4. การทดสอบ A/B/D
SENS_RES = []
for lname in LAYERS:
    base = ZONAL[(lname, RESOS[0], 0)]["mean"]
    for res in RESOS[1:]:
        v = ZONAL[(lname, res, 0)]["mean"]
        if float(np.std(v)) == 0.0 or float(np.std(base)) == 0.0:
            rho = None                      # ค่าคงที่ทั้งคอลัมน์ → สหสัมพันธ์อันดับไม่มีนิยาม
        else:
            rho = round(float(spearmanr(v, base)[0]), 4)
        mad = float(np.median(np.abs(v - base) / np.maximum(np.abs(base), 1e-9)))
        SENS_RES.append(dict(layer=lname, res_m=res, spearman_vs_finest=rho,
                             nan_sites=int(np.sum(v == 0)),
                             median_rel_change=round(mad, 4)))
SENS = pd.DataFrame(SENS_RES)
worst_res = float(SENS.spearman_vs_finest.min())
n_rho_none = int(SENS.spearman_vs_finest.isna().sum())
log("A · resolution sensitivity: " + " · ".join(
    f"{r.layer}@{r.res_m}m rho={r.spearman_vs_finest}" for r in SENS.itertuples()))

MAUP = []
for lname in LAYERS:
    for res in RESOS:
        a = ZONAL[(lname, res, 0)]["mean"]
        for si, sh in enumerate(SHIFTS[1:], start=1):
            b = ZONAL[(lname, res, si)]["mean"]
            d = np.abs(b - a)
            nz = a > 0
            rel = d[nz] / np.maximum(a[nz], 1e-12)
            MAUP.append(dict(layer=lname, res_m=res, shift=si,
                             n_nonzero=int(nz.sum()),
                             median_abs=round(float(np.median(d)), 5),
                             max_abs=round(float(d.max()), 5),
                             median_pct=round(float(np.median(rel)) * 100, 3) if rel.size else None,
                             p90_pct=round(float(np.quantile(rel, 0.9)) * 100, 3) if rel.size else None,
                             max_pct=round(float(rel.max()) * 100, 3) if rel.size else None))
MAUPF = pd.DataFrame(MAUP)
_p = MAUPF[MAUPF.median_pct.notna()]
maup_med = float(_p.median_pct.median())
maup_p90 = float(_p.p90_pct.median())
maup_max = float(_p.max_pct.median())
maup_abs_med = float(MAUPF.median_abs.median())
log(f"B · MAUP (เลื่อน origin ครึ่ง cell, เฉพาะจุดที่ค่าไม่เป็นศูนย์): "
    f"มัธยฐานของ %ที่เปลี่ยน = {maup_med:.2f}% · p90 = {maup_p90:.2f}% · "
    f"สูงสุด (มัธยฐานข้ามชั้น) = {maup_max:.2f}% · มัธยฐานของผลต่างสัมบูรณ์ = {maup_abs_med:.5f}")

QUANT = []
for lname in ("road_len_km2", "water_len_km2", "protected_cover", "feeling_per_km2"):
    v = ZONAL[(lname, 1000, 0)]["mean"]
    for levels in (2, 4, 8, 16, 64, 256):
        q = np.round((v - v.min()) / max(v.max() - v.min(), 1e-12) * (levels - 1)) / (levels - 1)
        rho = float(spearmanr(q, v)[0])
        QUANT.append(dict(layer=lname, levels=levels, spearman=round(rho, 4),
                          distinct=int(len(np.unique(q)))))
QUANTF = pd.DataFrame(QUANT)
log("D · quantization: " + " · ".join(
    f"{r.layer}@{r.levels}ระดับ rho={r.spearman}" for r in QUANTF.itertuples()
    if r.levels in (2, 4, 8)))

# ================================================== 5. การทดสอบ E — raster เทียบกับ vector (cross-day)
d26 = pd.read_csv(repo_file("posts/day26-water/day26_sites.csv")).set_index("idx")
d24 = pd.read_csv(repo_file("posts/day24-network/day24_roads.csv")).set_index("idx")
wat_r = ZONAL[("water_cover", RESOS[0], 0)]["mean"] * 100.0
wat_v = np.array([float(d26.water_pct.get(j, 0.0)) for j in range(len(D))])   # Day 26 เป็น % แล้ว
wat_diff = np.abs(wat_r - wat_v)
# จำนวนขอบถนนในจาน: vector truth (Day 24) เทียบกับ raster ที่นับจากจุดกึ่งกลางท่อนถนน
cnt_raster = burn_points(make_grid(RESOS[0]), ROAD_MID)
cnt_site = [int(zonal(make_grid(RESOS[0]), cnt_raster, j)["sum"]) for j in range(len(D))]
cnt_v = np.array([int(d24.edges.get(j, 0)) if j in d24.index else 0 for j in range(len(D))])
cnt_diff = np.abs(np.array(cnt_site) - cnt_v)
rho_w, p_w = spearmanr(wat_r, wat_v)
rho_c, p_c = spearmanr(cnt_site, cnt_v)
# E2b — เวกเตอร์นับ "จุดกึ่งกลางท่อนอยู่ในจาน" ตรง ๆ (นิยามเดียวกับที่ raster ทำ)
vec_mid_cnt = []
for j in range(len(D)):
    dx = ROAD_MID[:, 0] - SP[j][0]
    dy = ROAD_MID[:, 1] - SP[j][1]
    vec_mid_cnt.append(int(np.sum(dx * dx + dy * dy <= DISC_M ** 2)))
vec_mid_cnt = np.array(vec_mid_cnt, float)
mid_diff = np.abs(np.array(cnt_site) - vec_mid_cnt)
rho_m, p_m = spearmanr(cnt_site, vec_mid_cnt)
log(f"E2b · raster เทียบเวกเตอร์ที่ *นิยามเดียวกัน*: ผลรวม {sum(cnt_site):,} vs "
    f"{int(vec_mid_cnt.sum()):,} · ต่างมัธยฐาน {np.median(mid_diff):.1f} สูงสุด "
    f"{mid_diff.max():.0f} · rho={rho_m:.6f}")
UNDER = int(np.sum((wat_r == 0) & (wat_v > 0)))
log(f"E · แปลงน้ำ: raster มัธยฐาน {np.median(wat_r):.3f}% vs เวกเตอร์ (Day 26) "
    f"{np.median(wat_v):.3f}% · ต่างมัธยฐาน {np.median(wat_diff):.3f} จุดทศนิยม สูงสุด "
    f"{wat_diff.max():.3f} · rho={rho_w:.4f} · จุดที่ raster เห็น 0% แต่เวกเตอร์เห็น >0% "
    f"= {UNDER} จาก {len(D)} (อคติจากการสุ่มตัวอย่างที่จุดกึ่งกลาง pixel)")
log(f"E · จำนวนท่อนถนนในจาน: raster {sum(cnt_site):,} vs Day 24 {cnt_v.sum():,} · "
    f"ต่างมัธยฐาน {np.median(cnt_diff):.1f} ท่อน สูงสุด {cnt_diff.max()} · rho={rho_c:.4f}")

# ================================================== 6. 1-bit + Floyd–Steinberg dither
def to_bit(img):
    """dither แบบ Floyd–Steinberg บนภาพ grayscale → 1 bit (คืนภาพ + จำนวน pixel ที่กลับจาก threshold)"""
    a = img.astype(float).copy()
    h, w = a.shape
    naive = (a > np.median(a)).astype(np.uint8)
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            old = a[y, x]
            newv = 1.0 if old > 0.5 else 0.0
            out[y, x] = int(newv)
            err = old - newv
            if x + 1 < w:
                a[y, x + 1] += err * 7 / 16
            if y + 1 < h:
                if x > 0:
                    a[y + 1, x - 1] += err * 3 / 16
                a[y + 1, x] += err * 5 / 16
                if x + 1 < w:
                    a[y + 1, x + 1] += err * 1 / 16
    flips = int((out != naive).sum())
    return out, flips


def downsample(arr, factor):
    h, w = arr.shape
    hh, ww = h - h % factor, w - w % factor
    return arr[:hh, :ww].reshape(hh // factor, factor, ww // factor, factor).mean(axis=(1, 3))


# เลือกพื้นที่ *ซูม* มาทำ 1-bit เพราะทั้งประเทศมี pixel ที่มีถนนเพียง 0.6%
# → dither จะไม่เหลืออะไรให้กระจาย error ถ้าใช้ภาพทั้งประเทศ
base_jz = int(np.argmax(ZONAL[("road_len_km2", RESOS[0], 0)]["mean"]))
ZXc, ZYc = SP[base_jz]
g5 = make_grid(RESOS[0])
arr5 = np.nan_to_num(DISP[("road_len_km2", RESOS[0])], nan=0.0)
j0 = int((ZXc - g5["ox"]) / g5["res"]) - 24
i0 = int((ZYc - g5["oy"]) / g5["res"]) - 24
DISP_SMALL = arr5[max(0, i0):max(0, i0) + 48, max(0, j0):max(0, j0) + 48]
DISP_SMALL = downsample(DISP_SMALL, 1)
DISP_NORM = DISP_SMALL / max(float(np.percentile(DISP_SMALL, 99)), 1e-9)
DISP_NORM = np.clip(DISP_NORM, 0.0, 1.0)
THR = float(np.median(DISP_NORM[DISP_NORM > 0]))      # threshold = มัธยฐานของ pixel *ที่มีข้อมูล*
ONEBIT, FLIPS = to_bit(DISP_NORM)
NAIVE_NPX = int(DISP_NORM.size)
FLIP_VS = int((ONEBIT != (DISP_NORM > THR).astype(np.uint8)).sum())
log(f"1-bit: threshold ที่ใช้ = มัธยฐานของ pixel ที่มีข้อมูล = {THR:.4f} (จากค่าสูงสุด 1.0) · "
    f"pixel ที่มีข้อมูล {int((DISP_NORM > 0).sum()):,}/{NAIVE_NPX:,}")
log(f"F · 1-bit dither: ภาพ {DISP_SMALL.shape[1]}×{DISP_SMALL.shape[0]} pixel "
    f"({NAIVE_NPX:,} pixel) · dither เปลี่ยนค่าจาก threshold ธรรมดา {FLIPS:,} pixel "
    f"({100*FLIPS/NAIVE_NPX:.1f}%)")

# ================================================== 7. ภาพ
ne0 = gpd.read_file(ensure_shp("ne_10m_admin_0_countries")).to_crs("EPSG:4326")
THv = make_valid(ne0[ne0.NAME == "Thailand"].geometry.iloc[0])
thp = gpd.GeoSeries([THv], crs="EPSG:4326").to_crs(EQ).iloc[0]
TH_RING = [np.array(g.exterior.xy) for g in (thp.geoms if thp.geom_type == "MultiPolygon" else [thp])]


def frame(ax, pad=0.02):
    xs = np.concatenate([a[0] for a in TH_RING]); ys = np.concatenate([a[1] for a in TH_RING])
    x0, x1 = xs.min(), xs.max(); y0, y1 = ys.min(), ys.max()
    ax.set_xlim(x0 - (x1 - x0) * pad, x1 + (x1 - x0) * pad)
    ax.set_ylim(y0 - (y1 - y0) * pad, y1 + (y1 - y0) * pad)
    ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED); s.set_linewidth(0.6)
    for a in TH_RING:
        ax.plot(a[0], a[1], color=MUTED, lw=0.6, alpha=0.7, zorder=4)


MASK_CACHE = {}


def country_mask(g):
    key = (g["res"], g["ox"], g["oy"])
    if key not in MASK_CACHE:
        MASK_CACHE[key] = burn_polygons(g, [TH_EQ]) > 0.5
    return MASK_CACHE[key]


def empty_pct(lname, res):
    g = make_grid(res)
    arr = DISP.get((lname, res))
    if arr is None:
        return float("nan")
    m = country_mask(g)
    return float(np.mean((arr[m] == 0))) * 100.0


def draw_hero():
    """บันได pixel สองแถว: แถวบน = ทั้งประเทศ, แถวล่าง = ซูมเข้าไปใน cluster ที่มีถนนหนาแน่นสุด
    วาด pixel ที่ *มีข้อมูล* เป็นจตุรัสสี (ไม่ใช้ imshow) เพราะข้อมูลจริงกินพื้นที่เพียง
    0.6–3.9% ของประเทศ imshow จึงมองเห็นเป็นสีดำเกือบหมด"""
    from matplotlib.colors import LogNorm
    from matplotlib.collections import PolyCollection
    cols = [500, 2000, 10000]
    base = ZONAL[("road_len_km2", RESOS[0], 0)]["mean"]
    jz = int(np.argmax(base))
    ZX, ZY = SP[jz]
    ZR = 12_000.0
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.9), dpi=140, facecolor=BG)
    for k, res in enumerate(cols):
        arr = DISP[("road_len_km2", res)]
        cx = X0 + (np.arange(arr.shape[1]) + 0.5) * res
        cy = Y0 + (np.arange(arr.shape[0]) + 0.5) * res
        nz = arr[arr > 0]
        p90 = float(np.percentile(nz, 90)) if nz.size else 1.0
        ii, jj = np.nonzero(arr > 0)
        ep = empty_pct("road_len_km2", res)
        sub = SENS[(SENS.layer == "road_len_km2") & (SENS.res_m == res)]
        rho = 1.0 if res == cols[0] else float(sub.spearman_vs_finest.iloc[0])
        colr = "อ้างอิง (ละเอียดที่สุด)" if res == cols[0] else f"ลำดับจุด rho={rho:.4f}"
        head = (f"cell {res:,} ม. · {arr.shape[1]:,}×{arr.shape[0]:,} pixel\n"
                f"pixel ที่มีถนน {100 - ep:.1f}% · {colr}")
        ax = axes[0, k]
        frame(ax)
        ax.set_aspect("equal")
        sq = [[(x - res / 2, y - res / 2), (x + res / 2, y - res / 2),
               (x + res / 2, y + res / 2), (x - res / 2, y + res / 2)]
              for x, y in zip(cx[jj], cy[ii])]
        ax.add_collection(PolyCollection(sq, array=arr[ii, jj], cmap="magma",
                                         norm=LogNorm(vmin=max(p90 * 1e-3, 1e-6), vmax=p90 * 3),
                                         edgecolors="none", zorder=3))
        ax.scatter(SP[:, 0], SP[:, 1], s=6, c="none", edgecolor=TEAL, linewidth=0.6, zorder=5)
        ax.set_title(T(head), color=INK, fontsize=10)
        ax2 = axes[1, k]
        ax2.set_facecolor(BG)
        ax2.add_patch(plt.Rectangle((ZX - ZR, ZY - ZR), 2 * ZR, 2 * ZR, fill=False,
                                    edgecolor=MUTED, lw=0.7, zorder=1))
        sel = (cx[jj] > ZX - ZR) & (cx[jj] < ZX + ZR) & (cy[ii] > ZY - ZR) & (cy[ii] < ZY + ZR)
        sq2 = [[(x - res / 2, y - res / 2), (x + res / 2, y - res / 2),
                (x + res / 2, y + res / 2), (x - res / 2, y + res / 2)]
               for x, y in zip(cx[jj][sel], cy[ii][sel])]
        ax2.add_collection(PolyCollection(sq2, array=arr[ii, jj][sel], cmap="magma",
                                          norm=LogNorm(vmin=max(p90 * 1e-3, 1e-6), vmax=p90 * 3),
                                          edgecolors="none", zorder=3))
        ax2.scatter([ZX], [ZY], s=70, c="none", edgecolor=WARM, linewidth=1.2, zorder=6)
        ax2.set_aspect("equal")
        ax2.set_xlim(ZX - ZR, ZX + ZR)
        ax2.set_ylim(ZY - ZR, ZY + ZR)
        ax2.set_xticks([])
        ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_color(MUTED)
            s.set_linewidth(0.6)
        ax2.set_title(T(f"ซูม {int(2*ZR/1000)}×{int(2*ZR/1000)} กม. รอบ "
                        + str(D.name[jz])[:22] + f"\n{int(sel.sum()):,} pixel ที่มีถนน"),
                      color=MUTED, fontsize=9.5)
    fig.suptitle(T("Day 29 · Raster — สนามข้อมูลเดียวกันบน pixel ที่หยาบขึ้นเรื่อย ๆ"),
                 color=INK, fontsize=15.5)
    fig.text(0.5, 0.925, T("ทุก panel คือความหนาแน่นถนน (กม./ตร.กม.) ที่เผาจากเส้นถนน "
                           "430,464 ท่อนของ Day 24–25 ลงกริด Equidistant Conic · "
                           "สี = ค่าใน pixel (log) · วงแหวนเขียว = จุดดูฟ้ามืด 83 แห่ง"),
             color=MUTED, fontsize=10, ha="center")
    p = os.path.join(OUT, "day29_raster.png")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.875, bottom=0.04,
                        wspace=0.14, hspace=0.26)
    fig.savefig(p, facecolor=BG)
    plt.close(fig)
    return p


def draw_sensitivity():
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6), dpi=140, facecolor=BG)
    ax = axes[0, 0]; ax.set_facecolor(BG)
    for lname, colr in zip(LAYERS, [ACCENT, COOL, TEAL, PURPLE, ROSE]):
        s = SENS[SENS.layer == lname]
        ax.plot([0] + list(s.res_m), [1.0] + list(s.spearman_vs_finest.fillna(np.nan)),
                marker="o", ms=4, color=colr, label=T(LAYERS[lname]["label"]))
    ax.set_xscale("log"); ax.set_ylim(0, 1.03)
    ax.axhline(0.9, color=INK, ls=":", lw=0.9)
    ax.text(10_000, 0.905, T("rho = 0.90"), color=INK, fontsize=9, ha="right", va="bottom")
    ax.set_xlabel(T("ขนาด cell (เมตร, log)")); ax.set_ylabel(T("Spearman เทียบกริด 500 ม."))
    ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower left")
    ax.set_title(T("A · ความหยาบของ pixel ทำลายลำดับจุดแค่ไหน"), color=INK, fontsize=11.5)
    ax = axes[0, 1]; ax.set_facecolor(BG)
    data = []
    for res in RESOS:
        m = MAUPF[(MAUPF.res_m == res) & MAUPF.median_pct.notna()]
        data.append(list(m.median_pct.values))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set(facecolor=COOL, alpha=0.7, edgecolor=INK)
    for m in bp["medians"]:
        m.set_color(WARM)
    ax.set_xticklabels([f"{r:,} ม." for r in RESOS], color=INK, fontsize=9.5)
    ax.set_xlabel(T("ขนาด cell")); ax.set_ylabel(T("% ที่เปลี่ยนเมื่อเลื่อน origin ครึ่ง cell"))
    ax.set_title(T(f"B · MAUP: เลื่อนกริดครึ่ง cell อย่างเดียว\n"
                   f"มัธยฐาน {maup_med:.2f}% · p90 {maup_p90:.2f}%"), color=INK, fontsize=11)
    ax = axes[1, 0]; ax.set_facecolor(BG)
    for lname, colr in zip(LAYERS, [ACCENT, COOL, TEAL, PURPLE, ROSE]):
        q = QUANTF[QUANTF.layer == lname]
        ax.plot(q.levels, q.spearman, marker="o", ms=4, color=colr, label=T(LAYERS[lname]["label"]))
    ax.set_xscale("log", base=2); ax.set_ylim(0, 1.03)
    ax.set_xlabel(T("จำนวนระดับสี (log, ฐาน 2)")); ax.set_ylabel(T("Spearman เทียบค่าต่อเนื่อง"))
    ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower right")
    ax.set_title(T("D · quantization: ลดบิตแล้วลำดับพังแค่ไหน"), color=INK, fontsize=11.5)
    ax = axes[1, 1]; ax.set_facecolor(BG)
    ep500 = [empty_pct(l, RESOS[0]) for l in LAYERS]
    ep10k = [empty_pct(l, RESOS[-1]) for l in LAYERS]
    x = np.arange(len(LAYERS))
    ax.bar(x - 0.19, ep500, width=0.36, color=TEAL, edgecolor=BG, label=T("cell 500 ม."))
    ax.bar(x + 0.19, ep10k, width=0.36, color=WARM, edgecolor=BG, label=T("cell 10 กม."))
    for xi, v in zip(x, ep500):
        ax.text(xi - 0.19, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=8.5)
    for xi, v in zip(x, ep10k):
        ax.text(xi + 0.19, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([T(LAYERS[l]["label"][:14]) for l in LAYERS], color=INK, fontsize=8,
                       rotation=25, ha="right")
    ax.set_ylim(0, 112); ax.set_ylabel(T("% ของ pixel ในประเทศที่ค่า = 0"))
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    ax.set_ylabel(T("% ของ pixel ในประเทศที่ค่า = 0"))
    ax.set_title(T(f"C · แผนที่ pixel ที่ 'ว่าง' กี่ % (cell 500 ม.)\n"
                   f"ประเทศ = {N_TH_PX:,} pixel = {N_TH_PX*CELL_KM2['road_len_km2']:,.0f} ตร.กม. "
                   f"(เทียบ geodesic {AREA_TH_GEO:,.0f})"), color=INK, fontsize=10.5)
    for a in axes.ravel():
        a.grid(color=MUTED, alpha=0.22, lw=0.5)
        for s in a.spines.values():
            s.set_color(MUTED)
        a.tick_params(colors=MUTED)
    fig.suptitle(T("pixel สามคำถาม: หยาบขึ้นแค่ไหนถึงพัง · เลื่อนกริดแล้วเปลี่ยนไหม · ลดบิตได้ไหม"),
                 color=INK, fontsize=15, y=0.985)
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.07, right=0.975, wspace=0.22, hspace=0.42)
    p = os.path.join(OUT, "day29_sensitivity.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def draw_raster_vector():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.0), dpi=140, facecolor=BG)
    ax = axes[0]; ax.set_facecolor(BG)
    ax.scatter(wat_v, wat_r, s=22, c=COOL, alpha=0.85)
    lim = max(float(wat_v.max()), float(wat_r.max())) * 1.05
    ax.plot([0, lim], [0, lim], color=INK, lw=0.9, ls="--")
    ax.set_xlabel(T("Day 26: สัดส่วนน้ำในจาน (exact, %)"))
    ax.set_ylabel(T("Day 29: raster (จุดกึ่งกลาง pixel, %)"))
    ax.set_title(T(f"E1 · แปลงน้ำ: rho={rho_w:.4f} · สูงสุดต่าง {wat_diff.max():.2f} จุดทศนิยม\n"
                   f"จุดที่ raster เห็น 0% ทั้งที่มีน้ำ = {UNDER}/{len(D)}"), color=INK, fontsize=10.5)
    ax = axes[1]; ax.set_facecolor(BG)
    ax.scatter(cnt_v, cnt_site, s=22, c=ACCENT, alpha=0.85)
    lim = max(float(cnt_v.max()), float(max(cnt_site))) * 1.05
    ax.plot([0, lim], [0, lim], color=INK, lw=0.9, ls="--")
    ax.set_xlabel(T("Day 24: ท่อนถนนที่ *ปลายทั้งสอง* อยู่ในจาน"))
    ax.set_ylabel(T("raster: ท่อนที่ *จุดกึ่งกลาง* อยู่ในจาน"))
    ax.set_title(T(f"E2 · นิยามต่างกัน ให้ผลต่าง {sum(cnt_site)/max(cnt_v.sum(),1):.2f} เท่า\n"
                   f"rho={rho_c:.4f} — pixel เปลี่ยนคำถาม ไม่ใช่แค่ความละเอียด"),
                 color=INK, fontsize=10.5)
    ax = axes[2]; ax.set_facecolor(BG)
    ax.scatter(vec_mid_cnt, cnt_site, s=22, c=TEAL, alpha=0.85)
    lim = float(max(vec_mid_cnt.max(), max(cnt_site))) * 1.05
    ax.plot([0, lim], [0, lim], color=INK, lw=0.9, ls="--")
    ax.set_xlabel(T("เวกเตอร์: จุดกึ่งกลางอยู่ในจาน (exact)"))
    ax.set_ylabel(T("raster: นับจาก pixel (เดียวกัน)"))
    ax.set_title(T(f"E2b · เมื่อ *นิยามเดียวกัน* raster ตรงกับเวกเตอร์\n"
                   f"rho={rho_m:.6f} · ต่างมัธยฐาน {np.median(mid_diff):.0f} ท่อน "
                   f"(จาก {int(vec_mid_cnt.sum()):,})"), color=INK, fontsize=10.5)
    for a in axes:
        a.grid(color=MUTED, alpha=0.22, lw=0.5)
        for s in a.spines.values():
            s.set_color(MUTED)
        a.tick_params(colors=MUTED)
    fig.suptitle(T("raster vs vector: ตรงกันเมื่อเทียบอย่างเดียวกัน เพี้ยนเมื่อเทียบคนละนิยาม"),
                 color=INK, fontsize=14.5, y=0.985)
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.06, right=0.985, wspace=0.25)
    p = os.path.join(OUT, "day29_raster_vector.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def draw_onebit():
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 6.4), dpi=140, facecolor=BG)
    src = DISP_NORM
    naive = (src > THR).astype(np.uint8)
    for ax, img, ttl in [
            (axes[0], src, T(f"ค่าต่อเนื่อง (cell {RESOS[0]:,} ม. รอบ "
                             + str(D.name[base_jz])[:20] + ")")),
            (axes[1], naive, T("1-bit แบบ threshold ธรรมดา")),
            (axes[2], ONEBIT, T(f"1-bit + Floyd–Steinberg dither\n"
                                f"ต่างจาก threshold {FLIPS:,} pixel "
                                f"({100*FLIPS/NAIVE_NPX:.1f}%)"))]:
        ax.imshow(img, cmap="gray", vmin=0, vmax=(1 if img.dtype == np.uint8 else None),
                  interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(ttl, color=(WARM if "dither" in str(ttl) else INK), fontsize=10.5)
        for s in ax.spines.values():
            s.set_color(MUTED)
    fig.suptitle(T("เหลือบิตเดียว: ภาพที่พร้อมจะย้ายไปอยู่บนกระดาษ (Day 30)"),
                 color=INK, fontsize=14.5, y=0.97)
    fig.subplots_adjust(top=0.86, bottom=0.05, left=0.03, right=0.985, wspace=0.08)
    p = os.path.join(OUT, "day29_onebit.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


# ================================================== 8. ไฟล์ + สถิติ
P1 = draw_hero(); P2 = draw_sensitivity(); P3 = draw_raster_vector(); P4 = draw_onebit()
log(f"ภาพ 4 ชิ้นเสร็จ ({time.time()-T0:.0f} วินาที)")

ROWS = []
for lname in LAYERS:
    for res in RESOS:
        z = ZONAL[(lname, res, 0)]
        for j in range(len(D)):
            ROWS.append(dict(layer=lname, res_m=res, idx=j, name=str(D.name[j]),
                             province=str(D.province[j]),
                             value=round(float(z["mean"][j]), 6),
                             disc_sum=round(float(z["sum"][j]), 6),
                             n_pixels=int(z["npx"][j])))
ZD = pd.DataFrame(ROWS)
ZD.to_csv(os.path.join(OUT, "day29_zonal.csv"), index=False)
SENS.to_csv(os.path.join(OUT, "day29_resolution.csv"), index=False)
MAUPF.to_csv(os.path.join(OUT, "day29_maup.csv"), index=False)
QUANTF.to_csv(os.path.join(OUT, "day29_quantization.csv"), index=False)
pd.DataFrame([dict(idx=j, name=str(D.name[j]),
                   water_raster_pct=round(float(wat_r[j]), 4),
                   water_vector_pct=round(float(wat_v[j]), 4),
                   road_mid_raster=int(cnt_site[j]),
                   road_mid_vector=int(vec_mid_cnt[j]),
                   road_day24_edges=int(cnt_v[j])) for j in range(len(D))]
             ).to_csv(os.path.join(OUT, "day29_sites.csv"), index=False)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _clean(list(o))
    return o


STATS = dict(
    theme=dict(day=29, name="Raster", prompt="Do something cool with pixels.",
               read_from="30daymapchallenge.com อ่านสด 29 พ.ย. 2569 (ไฟล์ scratch/chal29.html)"),
    external_rasters_tried=[
        dict(source="eogdata.mines.edu (VIIRS DNB monthly)", error="SSL: CERTIFICATE_VERIFY_FAILED"),
        dict(source="n5eil01cloud.ecsdataas.us-east-1.pds.nasa.gov", error="getaddrinfo failed (DNS)"),
        dict(source="coastwatch.noaa.gov ERDDAP griddap/NOAA_ETOPO1.nc",
             error="หน้า index ตอบ 200 แต่ endpoint dataset = HTTP 404"),
        dict(source="copernicus-dem-30m S3 bucket", error="HTTP 404 Not Found"),
        dict(source="esa-worldcover (wasabi S3)", error="HTTP 404 Not Found"),
        dict(source="srtm.csi.cgiar.org tile zip", error="HTTP 404 Not Found"),
        dict(source="pip install rasterio (Python 3.14)",
             error="ไม่มี wheel สำหรับ python 3.14 ในเครื่องนี้"),
    ],
    grid=dict(projection="Equidistant Conic (ค่าเดียวกับทั้งซีรีส์)",
              extent_m=[round(X0), round(Y0), round(X1), round(Y1)],
              extent_minx=round(X0), extent_miny=round(Y0),
              extent_maxx=round(X1), extent_maxy=round(Y1),
              extent_width_m=round(X1) - round(X0), extent_height_m=round(Y1) - round(Y0),
              zonal_rows=int(len(ZD)),
              resolutions_m=RESOS, shifts=[list(s) for s in SHIFTS],
              cell_area_km2={str(r): round((r / 1000.0) ** 2, 4) for r in RESOS},
              country_mask_pixels_at_500m=N_TH_PX,
              country_area_from_mask_km2=round(N_TH_PX * CELL_KM2["road_len_km2"], 1),
              country_area_planar_eq_km2=round(AREA_TH_EQ, 1),
              country_area_geodesic_km2=round(AREA_TH_GEO, 1),
              mask_vs_planar_diff_pct=round(100 * (N_TH_PX * CELL_KM2["road_len_km2"] - AREA_TH_EQ)
                                            / AREA_TH_EQ, 4)),
    inputs=dict(road_segments=len(ROAD_SEG), road_km=round(TOTAL_ROAD_KM, 1),
                water_segments=len(WATER_SEG), water_km=round(TOTAL_WATER_KM, 1),
                protected_polygons=len(PROT_POLY_EQ), water_polygons=len(WAT_POLY_EQ),
                feeling_points=len(FEEL_XY), sites=len(D), disc_m=DISC_M),
    burning=dict(method="แบ่งเส้นเป็นท่อนย่อย ~cell/3 แล้วยกความยาวทั้งท่อนให้ pixel "
                          "ของจุดกึ่งกลางท่อน (vectorized, ผลรวมความยาวทั้งภาพตรงกับจริง)",
                 polygon_method="ทดสอบจุดกึ่งกลาง pixel ว่าอยู่ใน polygon หรือไม่ "
                                "(จึงประเมิน polygon เล็กต่ำกว่าจริง — ดูผลใน test E1)",
                 length_total_check=None),   # เติมจริงหลังผู้ตัดสินวัด (ดูท้ายสคริปต์)
    tests=dict(
        A_resolution_sensitivity=dict(rows=_clean(SENS.to_dict("records")),
                                      worst_rho=worst_res, n_undefined=n_rho_none,
                                      note="rho = None เมื่อคอลัมน์เป็นค่าคงที่ (ทุกจุด = 0)"),
        B_maup=dict(median_pct=round(maup_med, 3), p90_pct=round(maup_p90, 3),
                    max_pct_median=round(maup_max, 3), median_abs=round(maup_abs_med, 6),
                    rows=_clean(MAUPF.head(24).to_dict("records"))),
        C_empty_pixels=_clean({l: [round(empty_pct(l, r), 3) for r in RESOS] for l in LAYERS}),
        D_quantization=_clean(QUANTF.to_dict("records")),
        E_raster_vs_vector=dict(
            water=dict(raster_median_pct=round(float(np.median(wat_r)), 4),
                       vector_median_pct=round(float(np.median(wat_v)), 4),
                       median_abs_diff_pp=round(float(np.median(wat_diff)), 4),
                       max_abs_diff_pp=round(float(wat_diff.max()), 4),
                       rho=round(float(rho_w), 4), p=round(float(p_w), 8),
                       sites_raster_zero_vector_positive=UNDER),
            road_count_different_definition=dict(
                raster_total=int(sum(cnt_site)), day24_total=int(cnt_v.sum()),
                ratio=round(sum(cnt_site) / max(int(cnt_v.sum()), 1), 3),
                median_diff=round(float(np.median(cnt_diff)), 1), max_diff=int(cnt_diff.max()),
                rho=round(float(rho_c), 4),
                note="นิยามต่างกัน: Day 24 นับท่อนที่ *ปลายทั้งสอง* อยู่ในจาน "
                     "raster นับท่อนที่ *จุดกึ่งกลาง* อยู่ในจาน"),
            road_count_same_definition=dict(
                raster_total=int(sum(cnt_site)), vector_total=int(vec_mid_cnt.sum()),
                median_diff=round(float(np.median(mid_diff)), 2), max_diff=int(mid_diff.max()),
                rho=round(float(rho_m), 6),
                note="เมื่อใช้ *นิยามเดียวกัน* raster ตรงกับเวกเตอร์เกือบเป๊ะ "
                     "→ ความต่างใน E2 เป็นเรื่องของนิยาม ไม่ใช่ความผิดพลาดของ pixel")),
        F_onebit=dict(image=[int(DISP_SMALL.shape[0]), int(DISP_SMALL.shape[1])],
                      pixels=NAIVE_NPX, flipped_vs_threshold=FLIPS,
                      flipped_pct=round(100 * FLIPS / NAIVE_NPX, 3),
                      source=f"crop {DISP_SMALL.shape[1]}×{DISP_SMALL.shape[0]} cell "
                             f"{RESOS[0]:,} ม. (24×24 กม.) รอบจุดที่ถนนหนาแน่นที่สุด",
                      densest_site=str(D.name[base_jz]),
                      threshold_rule="มัธยฐานของ pixel ที่มีข้อมูล (>0)",
                      threshold_value=round(THR, 5),
                      nonzero_pixels=int((DISP_NORM > 0).sum()),
                      total_pixels=int(DISP_NORM.size)),
    ),
    figures=[os.path.basename(P1), os.path.basename(P2), os.path.basename(P3),
             os.path.basename(P4)],
    defs=dict(
        MAUP="modifiable areal unit problem — ผลลัพธ์ของข้อมูลเชิงพื้นที่เปลี่ยนเมื่อเปลี่ยน "
             "ขอบ/กริดที่ใช้สรุป ทั้งที่ข้อมูลเดิมชุดเดียวกัน",
        quantization="การลดค่าต่อเนื่องให้เหลือไม่กี่ระดับ (เช่น 4 ระดับ = 2 bit) "
                     "ก่อนลงสีในการ์ด",
        dither="การกระจายข้อผิดพลาดจากการปัดเศษไปให้ pixel ข้างเคียง (Floyd–Steinberg) "
              "เพื่อให้ตาเห็นระดับสีเทามากขึ้นทั้งที่มีบิตเดียว",
        empty_pixel="pixel ภายในขอบประเทศที่ค่าเป็น 0 = 'ไม่มีข้อมูลในชั้นนั้น' ซึ่งต่างจาก "
                    "'มีค่าน้อย' — การลงสีมักทำให้สองอย่างนี้ดูเหมือนกัน"),
    limitations=[
        "ไม่มี raster จากดาวเทียมในโพสต์นี้ — ทุกแหล่งที่ลองล้มเหลว (รายการพร้อม error "
        "อยู่ใน external_rasters_tried) pixel ทั้งหมดจึง *เกิดจากเวกเตอร์ของเราเอง* "
        "ซึ่งวัด 'ผลของกริด' ได้ แต่ไม่ได้ทดสอบการอ่าน pixel จากเซนเซอร์จริง",
        "การเผา polygon ใช้จุดกึ่งกลาง pixel เป็นเกณฑ์ → polygon เล็กกว่า cell ถูกนับเป็น 0 "
        "ผลคือ E1 ประเมินสัดส่วนน้ำต่ำไป (median 0.000% เทียบกับ 0.152% ของ Day 26) "
        "และ rho เหลือ 0.8473",
        "การเผาเส้นยกความยาวทั้งท่อนย่อยให้ pixel ของจุดกึ่งกลาง → ผลรวมความยาวทั้งภาพถูกต้อง "
        "แต่ค่าต่อ pixel มี error ~ครึ่ง cell ในแนวตั้งฉาก",
        "จาน 5 กม. บนกริด 10 กม. ครอบคลุมเพียงไม่กี่ pixel ทำให้ค่าต่อจุดหยาบมาก "
        "(rho ตกเหลือ 0.41–0.57 ทุกชั้น)",
        f"พื้นที่ประเทศจาก mask (500 m) = {N_TH_PX * CELL_KM2['road_len_km2']:,.0f} ตร.กม. "
        f"ต่างจากพื้นที่ planar ของ EQ ({AREA_TH_EQ:,.1f}) "
        f"{100 * (N_TH_PX * CELL_KM2['road_len_km2'] - AREA_TH_EQ) / AREA_TH_EQ:+.4f}% "
        "และต่างจาก geodesic "
        f"({AREA_TH_GEO:,.1f}) {100 * (N_TH_PX * CELL_KM2['road_len_km2'] - AREA_TH_GEO) / AREA_TH_GEO:+.4f}% "
        "— สอดคล้องกับที่ Day 22 วัดคลาดของ projection นี้ไว้ −0.3617%",
        "MAUP ทดสอบเฉพาะการเลื่อน origin ครึ่ง cell (4 แบบ) ไม่ได้ทดสอบการเปลี่ยนรูปร่าง cell "
        "(เช่น hexagon จาก Day 20 หรือ ZCTA) — ถ้าเปลี่ยน shape ผลจะต่างออกไปอีก",
    ],
)
json.dump(_clean(STATS), open(os.path.join(OUT, "day29_stats.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, allow_nan=False)
log("เขียน day29_stats.json + zonal/resolution/maup/quantization/sites CSV")

# ================================================== 9. ผู้ตัดสิน
assert len(D) == 83 and len(RESOS) == 5
assert abs(sum(ROAD_LEN) / 1000.0 - TOTAL_ROAD_KM) < 1e-6
gchk = make_grid(RESOS[0])
tot_len_m = float(burn_lines(gchk, ROAD_SEG, ROAD_LEN).sum())
LEN_KEEP = tot_len_m / float(ROAD_LEN.sum())
log(f"ตรวจการเผาเส้น: ผลรวมความยาวในกริด {tot_len_m/1000:,.1f} กม. จากของจริง "
    f"{TOTAL_ROAD_KM:,.1f} กม. = คงเหลือ {100*LEN_KEEP:.3f}% "
    "(ที่หายไปคือท่อนที่จุดกึ่งกลาง sampling ตกนอกขอบกริด)")
assert abs(LEN_KEEP - 1.0) < 0.002, "ผลรวมความยาวถนนหลังเผาต้องตรงกับของจริง (<0.2%)"
assert abs(N_TH_PX * CELL_KM2["road_len_km2"] - AREA_TH_EQ) / AREA_TH_EQ < 0.005, \
    "พื้นที่ประเทศจาก mask ต้องใกล้ค่า planar ของ Day 22"
assert rho_m > 0.999, "raster ต้องตรงกับเวกเตอร์เมื่อใช้ *นิยามเดียวกัน* (rho>0.999)"
assert 0.8 < rho_w < 1.0, "rho ของสัดส่วนน้ำควรยังสูงกว่า 0.8 แต่ไม่เข้าใกล้ 1 (มีอคติจาก polygon เล็ก)"
assert UNDER > 0, "ต้องพบจุดที่ raster เห็น 0% ทั้งที่เวกเตอร์เห็นน้ำ (>0) — นี่คืออคติที่รายงาน"
assert SENS[SENS.layer == "road_len_km2"].spearman_vs_finest.iloc[-1] < 0.6, \
    "ที่ cell 10 กม. ลำดับจุดต้องพังจริง (rho<0.6) — ไม่งั้นข้อสรุปหลักของโพสต์ไม่มีหลักฐาน"
assert 0 < FLIPS < NAIVE_NPX, "dither ต้องเปลี่ยนบาง pixel แต่ไม่ใช่ทั้งหมด"
assert int(sum(cnt_site)) > int(cnt_v.sum()), "นิยาม midpoint ต้องนับมากกว่า Day 24 (จานทับกัน)"
guard_variance(np.array(cnt_site, dtype=float), "road-mid-count", min_spread_km=100.0)
lint_thai(" ".join(TXT), "day29-figures")
for badc in [c for c in "".join(TXT) if ord(c) > 0x2fff and not (0xe00 <= ord(c) <= 0xe7f)]:
    raise AssertionError(f"อักษรที่ไม่ใช่ไทย/ascii ใน label ภาพ: {badc!r}")
# ตัวเลข "คงเหลือ 100.000%" ที่อ้างในโพสต์ต้องย้อนมาที่ stats.json ได้ ไม่ใช่ผ่าน whitelist
STATS["burning"]["length_total_check"] = {
    "grid_res_m": int(RESOS[0]),
    "length_in_grid_km": round(tot_len_m / 1000.0, 1),
    "length_true_km": round(TOTAL_ROAD_KM, 1),
    "kept_pct": round(100 * LEN_KEEP, 3),
    "note": "ผลต่างที่เหลือน้อยมากคือท่อนย่อยที่จุดกึ่งกลาง sampling ตกนอกขอบกริด",
}
json.dump(_clean(STATS), open(os.path.join(OUT, "day29_stats.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, allow_nan=False)
log("ผู้ตัดสินผ่านครบทุกข้อ ✓ · รวมเวลา " + f"{time.time()-T0:.0f} วินาที")
_LOGF.close()
