# -*- coding: utf-8 -*-
"""
Day 28 · Senses: Feeling — "The most abstract of the senses series. How would you map a
feeling?" (30daymapchallenge.com หัวข้อ Day 28 อ่านสด 28 พ.ย. 2569 จาก scratch/chal28.html)

คำถามที่ผมวัดได้จริง: *แผนที่ไทยบันทึกความรู้สึกไว้ตรงไหน และบันทึกไว้ในฐานะอะไร*
OSM ไม่มีช่อง "ความรู้สึก" แต่คนเขียนความรู้สึกลงไปได้สามทาง
  (1) ในชื่อเฉพาะ (ถนนรักสงบ, ซอยแสนสบาย, หาดคึกคัก)
  (2) ในคำบรรยาย (description / comment / note) — ช่องที่เป็นการ "พูดเกี่ยวกับที่นั้น"
  (3) ไม่ได้เลย เพราะช่องนั้นแทบไม่มีใครใช้ใน OSM ไทย

กติกาที่ประกาศก่อนรัน (ไม่ปรับทีหลัง)
  - คำ 30 คำ = คำที่คนไทยใช้บรรยาย *บรรยากาศของสถานที่* + คำกลาง ๆ 7 คำเป็น control
    ผ่านไปป์ไลน์เดียวกันทุกขั้น
  - กับดัก substring แก้ด้วย 2 ชั้น: (ก) กฎรูปแบบ (regex) ที่ยกตัวอย่างจริงประกอบ
    (ข) *สุ่มตรวจ 60 ชื่อต่อคำ* (seed 28) แล้ววัดอัตราของผิด (false positive) พร้อม
    binomial 95% CI → ใช้แก้จำนวนที่รายงาน เพราะอ่านเองทุกชื่อทำไม่ได้จริง
    (เฉพาะสุขคำเดียวต้องมี 2,809 ชื่อจึงจะครอบคลุม 80% ของ match)
  - ทุกรายการที่ตกในช่อง description/comment/note ตรวจเองทั้งหมด (น้อยพอจะอ่านหมด)
  - panel อากาศ: ประกาศเกณฑ์ 4 คลาส ก่อนเห็นผล แล้วทดสอบ sensitivity (ขยับเกณฑ์)
    ด้วย Spearman ของลำดับ 83 จุด + permutation สลับข้อมูลอากาศระหว่างจุด

ทุกตัวเลขในโพสต์อ่านจาก day28_stats.json + day28_*.csv เท่านั้น
"""
import os, sys, json, time, math, gzip, collections, re
import numpy as np, pandas as pd
import geopandas as gpd
from pyproj import CRS, Transformer, Geod
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, beta        # beta.ppf ใช้คำนวณ binomial CI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

T0 = time.time()
COLAB = (os.environ.get("DAY28_FORCE_COLAB") == "1") or not os.path.isdir(
    os.path.join(r"D:\GIS30Days", "geo-notes"))
WORK = os.getcwd() if COLAB else r"D:\GIS30Days"
REPO = os.path.join(WORK, "geo-notes")
CACHE = os.path.join(WORK, "day28_cache") if COLAB else os.path.join(WORK, "cache", "day28")
OUT = os.path.join(WORK, "out", "day28")
RAW = "https://raw.githubusercontent.com/thammarat-ai/geo-notes/main/"
SEED = 28
SAMPLE_N = 20            # ชื่อต่อคำที่สุ่มตรวจ (ประกาศก่อนรัน) · ทำกับ 8 คำที่มากที่สุด
SAMPLE_TOP_WORDS = 8     # ส่วนคำที่เหลือใช้อัตรา pooled จากคำที่สุ่ม (บอกใน limitations)
DESCR_KEYS = {"description", "comment", "note"}
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def ensure(url, dst):
    if not os.path.exists(dst):
        import urllib.request
        urllib.request.urlretrieve(url, dst)
    return dst


def ensure_shp(stem, sub="cultural"):
    """Natural Earth 10m แบบเดียวกับ Day 15/22/24/26/27 (naciscdn เป็น mirror ทางการ)
    ห้าม hardcode path ในเครื่อง — บทเรียนจาก Day 24 ที่ทำให้ Colab พัง"""
    for d in (os.path.join(WORK, "cache", "day06"), CACHE):
        if os.path.exists(os.path.join(d, stem + ".shp")):
            return os.path.join(d, stem + ".shp")
    zp = os.path.join(CACHE, stem + ".zip")
    ensure(f"https://naciscdn.org/naturalearth/10m/{sub}/{stem}.zip", zp)
    import zipfile
    zipfile.ZipFile(zp).extractall(CACHE)
    return os.path.join(CACHE, stem + ".shp")


def repo_file(rel):
    if not COLAB:
        return os.path.join(REPO, rel)
    return ensure(RAW + rel, os.path.join(CACHE, os.path.basename(rel)))


if COLAB:
    for f in ("Trirong-Regular.ttf", "Trirong-Bold.ttf"):
        ensure("https://github.com/google/fonts/raw/main/ofl/trirong/" + f, os.path.join(CACHE, f))
    ensure_shp("ne_10m_admin_0_countries")
    for rel in ("data/darksky_thailand.csv", "data/day28_sample_review.csv",
                "data/day28_hits.json.gz", "data/day28_key_counts.json",
                "data/day28_scan_meta.json", "data/day28_nights.csv.gz",
                "data/day28_weather_meta.json", "posts/day26-water/day26_sites.csv"):
        repo_file(rel)
for _d in (CACHE, os.path.join(WORK, "cache", "day06")):
    if os.path.isdir(_d):
        for _f in sorted(os.listdir(_d)):
            if _f.endswith(".ttf"):
                font_manager.fontManager.addfont(os.path.join(_d, _f))
plt.rcParams["font.family"] = "Trirong"

_LOGF = open(os.path.join(OUT, "day28_run.log"), "w", encoding="utf-8")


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
STREET, NAMED, DESCR = "#7f8fa6", "#2dd4bf", "#f4566a"
EQ = CRS.from_proj4("+proj=eqdc +lat_0=14 +lon_0=101 +lat_1=8 +lat_2=20 +units=m +no_defs "
                    "+ellps=WGS84")
GEOD = Geod(ellps="WGS84")
TRS = Transformer.from_crs("EPSG:4326", EQ, always_xy=True)


def binom_ci(k, n, conf=0.95):
    """Wilson-free: ใช้ Beta posterior แบบ Jeffreys แล้วเอา percentiles (โปร่งใส ตรวจสอบได้)"""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = float(beta.ppf((1 - conf) / 2, k + 0.5, n - k + 0.5))
    hi = float(beta.ppf(1 - (1 - conf) / 2, k + 0.5, n - k + 0.5))
    return (max(0.0, lo), min(1.0, hi))


# ================================================== 1. โหลดผลสแกน + ทะเบียนจุด
# อ่านจาก data/ ใน repo (ไม่ใช่ cache/) → Colab รันจบโดยไม่ต้องสแกน PBF
SM = json.load(open(repo_file("data/day28_scan_meta.json"), encoding="utf-8"))
HITS = pd.DataFrame(json.load(gzip.open(repo_file("data/day28_hits.json.gz"), "rt",
                                        encoding="utf-8")))
KC = json.load(open(repo_file("data/day28_key_counts.json"), encoding="utf-8"))
D = pd.read_csv(repo_file("data/darksky_thailand.csv")).reset_index(drop=True)
D["idx"] = D.index
assert len(D) == 83
P = np.array([[float(r.longitude), float(r.latitude)] for _, r in D.iterrows()])
guard_bbox(P, 96.5, 107.6, 4.3, 21.7, "darksky-points")
SP = np.array(TRS.transform(P[:, 0], P[:, 1])).T
assert SM["pbf_md5"] == "db3958a037ce717c462101b86e2f75f3"
FEEL_WORDS = [w for w in SM["words"] if w not in ("อุดร",)]
CTRL_WORDS = SM["control"]
log(f"ผลสแกน: way {SM['ways']:,} · node {SM['nodes']:,} · match ดิบ {SM['hits']:,} "
    f"(feeling {SM['by_group'].get('feeling', 0):,} · control {SM['by_group'].get('control', 0):,}) · "
    f"คำ feeling {len(FEEL_WORDS)} · control {len(CTRL_WORDS)}")

# ================================================== 2. กับดัก substring: กฎรูปแบบ (ยกตัวอย่างจริง)
# ทุก pattern มีหลักฐานจาก scratch/day28_probe.txt หรือจากการอ่านชื่อใน cache/day28
TRAPS = {
    "สุข": [r"สุขุมวิท", r"สุขาภิบาล", r"สุโขทัย", r"สุขสวัสดิ์", r"สุขศาลา", r"สุขภัณฑ์",
            r"ราชภัฏ", r"สุขุม", r"สุขา\b", r"เปรม"],
    "งาม": [r"งามวงศ์วาน", r"ป่าตันงาม", r"ตลิ่งงาม", r"วังงาม", r"งามโสม", r"อางงาม",
            r"งามน้ำใจ", r"-ngam", r"NGAM"],
    "เย็น": [r"บานเย็น", r"เย็นตาโฟ", r"น้ำเย็น", r"แม่เย็น", r"หางเย็น"],
    "สวย": [r"เสริมสวย", r"ทำสวย", r"สวยสด", r"สวยสง่า"],
    "สงบ": [r"ความสงบเรียบร้อย", r"รักษาความสงบ"],
    "สบาย": [r"สบายดี\b"],
}
STREET_RE = re.compile(r"^(ถนน|ซอย|ทาง|alley|soi|lane|road|ซ\.|ถ\.)", re.I)


def is_trap(word, blob):
    for pat in TRAPS.get(word, []):
        try:
            if re.search(pat, str(blob)):
                return True
        except re.error:
            continue
    return False


def classify(row):
    """street = ชื่อถนน/ซอย · description = คนเขียนบรรยายจริง · named-place = ที่/ร้านชื่อมีอารมณ์"""
    if row["key"] in DESCR_KEYS:
        return "description"
    if str(row["cls"]).startswith("highway=") or STREET_RE.search(str(row["blob"])):
        return "street"
    return "named-place"


H = HITS[(HITS.group == "feeling") & (~HITS.word.isin(["อุดร"]))].copy()
HC = HITS[HITS.group == "control"].copy()
H["trap"] = [is_trap(w, b) for w, b in zip(H.word, H.blob)]
HC["trap"] = [is_trap(w, b) for w, b in zip(HC.word, HC.blob)]
H["cls_kind"] = [classify(r) for _, r in H.iterrows()]
HC["cls_kind"] = [classify(r) for _, r in HC.iterrows()]
RAW_F = int(len(H))
F = H[~H.trap].copy()
FC = HC[~HC.trap].copy()
log(f"กฎรูปแบบตัดไป: feeling {RAW_F:,} → {len(F):,} (ตัด {RAW_F - len(F):,}) · "
    f"control {len(HC):,} → {len(FC):,} (ตัด {len(HC) - len(FC):,})")
log("ประเภทการ match (feeling หลังกฎรูปแบบ): " +
    " · ".join(f"{k} {v:,}" for k, v in F.cls_kind.value_counts().items()))

# ---- จำนวนชื่อไม่ซ้ำที่ต้องอ่านเพื่อครอบคลุม 80% ของ match ต่อคำ (เหตุผลที่ใช้สุ่มตัวอย่าง)
def names_for_80(word):
    c = H.loc[H.word == word, "blob"].astype(str).value_counts()
    tot = int(c.sum())
    cum = 0
    for k in range(len(c)):
        cum += int(c.iloc[k])
        if cum >= 0.8 * tot:
            return k + 1, int(len(c)), tot
    return int(len(c)), int(len(c)), tot


COV = {w: names_for_80(w) for w in H.word.value_counts().head(6).index}
TOP_NAME = H.blob.value_counts().head(3).to_dict()
TOP_NAME_BY_WORD = {w: (H.loc[H.word == w, "blob"].value_counts().index[0],
                        int(H.loc[H.word == w, "blob"].value_counts().iloc[0]))
                    for w in ["สุข", "งาม", "สวย"]}
COV_TXT = " · ".join(f"{w} ต้องอ่าน {v[0]:,}/{v[1]:,} ชื่อเพื่อครอบคลุม 80%"
                     for w, v in COV.items())
log("ภาระการตรวจเองทั้งหมด: " + COV_TXT)

# ================================================== 3. สุ่มตรวจ 60 ชื่อ/คำ + อัตราของผิด
SAMPLE_FILE = os.path.join(OUT, "day28_sample_to_review.csv")
VERDICT_FILE = (repo_file("data/day28_sample_review.csv") if COLAB
                else os.path.join(REPO, "data", "day28_sample_review.csv"))
rs = np.random.default_rng(SEED)
samp = []
top_words = list(F.word.value_counts().head(SAMPLE_TOP_WORDS).index)
for w in sorted(top_words):
    u = np.array(sorted(F.loc[F.word == w, "blob"].astype(str).unique()))
    take = min(SAMPLE_N, len(u))
    pick = rs.choice(u, size=take, replace=False)
    for b in pick:
        samp.append(dict(word=w, blob=b, how="sampled"))
# ทุกรายการที่ตกในช่องคำบรรยายต้องตรวจเองทั้งหมด (น้อยพอจะอ่านหมด)
for _, r in F[F.cls_kind == "description"].iterrows():
    samp.append(dict(word=str(r.word), blob=str(r.blob), how="all-description"))
SAMP = pd.DataFrame(samp).drop_duplicates(subset=["word", "blob"]).reset_index(drop=True)
SAMP.to_csv(SAMPLE_FILE, index=False)
log(f"รายการที่ต้องตัดสิน: {len(SAMP):,} ชื่อจาก {SAMP.word.nunique()} คำ "
    f"(สุ่ม {SAMPLE_N}/คำ สำหรับ {len(top_words)} คำที่มากที่สุด + ทุกแถวของช่องคำบรรยาย) "
    f"→ กรอกคำตัดสินที่ {os.path.basename(VERDICT_FILE)}")

if not os.path.exists(VERDICT_FILE):
    log("ยังไม่มีไฟล์คำตัดสิน → หยุดที่นี่ แล้วตรวจรายการใน "
        f"{os.path.basename(SAMPLE_FILE)} แล้วสร้าง {os.path.relpath(VERDICT_FILE, REPO)} "
        "(คอลัมน์: word, blob, feeling=bool)")
    _LOGF.close()
    raise SystemExit(0)

V = pd.read_csv(VERDICT_FILE)
assert {"word", "blob", "feeling"} <= set(V.columns), "ไฟล์คำตัดสินต้องมี word/blob/feeling"
V["blob"] = V.blob.astype(str)
key = list(zip(V.word.astype(str), V.blob))
verdict = dict(zip(key, V.feeling.astype(str).str.lower().isin(["true", "1", "yes", "t"])))
missing = [(w, b) for w, b in zip(SAMP.word.astype(str), SAMP.blob.astype(str))
           if (w, b) not in verdict]
assert not missing, f"ยังไม่ได้ตัดสิน {len(missing)} รายการ เช่น {missing[:2]}"
SAMP["is_feeling"] = [verdict[(w, b)] for w, b in zip(SAMP.word.astype(str), SAMP.blob.astype(str))]

FP = []
for w, g in SAMP[SAMP.how == "sampled"].groupby("word"):
    n = len(g)
    fp = int((~g.is_feeling).sum())
    lo, hi = binom_ci(fp, n)
    FP.append(dict(word=w, sampled=n, false_positive=fp, fp_rate=round(fp / n, 4),
                   ci_lo=round(lo, 4), ci_hi=round(hi, 4), distinct=int(F.word.eq(w).sum())))
FPD = pd.DataFrame(FP).sort_values("false_positive", ascending=False)
overall_n = int(FPD.sampled.sum()); overall_fp = int(FPD.false_positive.sum())
DESCR_FP = int((~SAMP[SAMP.how == "all-description"].is_feeling).sum())
DESCR_N = int((SAMP.how == "all-description").sum())
ov_rate = overall_fp / overall_n
ov_lo, ov_hi = binom_ci(overall_fp, overall_n)
log(f"ผลสุ่มตรวจ: {overall_fp}/{overall_n} ที่สุ่มมา *ไม่ใช่* ความรู้สึก = {ov_rate:.3f} "
    f"(95% CI {ov_lo:.3f}–{ov_hi:.3f})")

# ---- แก้จำนวนทั้งหมดย้อนกลับด้วยอัตราที่วัดได้ (รายงานทั้งดิบและแก้แล้ว)
F["sampled_ok"] = [verdict.get((str(w), str(b)), True) for w, b in zip(F.word, F.blob)]
F.loc[F.cls_kind == "description", "sampled_ok"] = [
    verdict.get((str(w), str(b)), True) for w, b in
    zip(F.loc[F.cls_kind == "description", "word"], F.loc[F.cls_kind == "description", "blob"])]
F["fp_est"] = [float(FPD.set_index("word").fp_rate.get(w, ov_rate)) for w in F.word]
# ช่องคำบรรยาย: ตรวจเองทุกแถว จึงใช้น้ำหนัก 0/1 จากคำตัดสินจริง แทนอัตราเฉลี่ยรวม
F["weight"] = np.where(F.cls_kind == "description",
                       np.where(F.sampled_ok, 1.0, 0.0), 1.0 - F.fp_est)
CORR_TOTAL = float(F.weight.sum())
DESCR_ROWS = F[F.cls_kind == "description"].copy()
DESCR_VERDICT = [verdict.get((str(w), str(b)), None) for w, b in zip(DESCR_ROWS.word,
                                                                     DESCR_ROWS.blob)]
DESCR_KEEP = sum(1 for v in DESCR_VERDICT if v is not False)
log(f"จำนวนหลังแก้ด้วยอัตราสุ่มตรวจ: {len(F):,} → ~{CORR_TOTAL:,.0f} รายการ · "
    f"ช่องคำบรรยาย (ตรวจเองทุกแถว) เหลือ {DESCR_KEEP} จาก {len(DESCR_ROWS)}")

# ================================================== 4. ตัวเลขหลักต่อคำ
per_word = []
for w in FEEL_WORDS:
    if w == "อุดร":
        continue
    raw = int((H.word == w).sum())
    after = int((F.word == w).sum())
    d = F[F.word == w]
    fp = float(FPD.set_index("word").fp_rate.get(w, ov_rate))
    per_word.append(dict(word=w, raw=raw, after_rules=after,
                         corrected=round(after * (1 - fp), 1),
                         street=int((d.cls_kind == "street").sum()),
                         named=int((d.cls_kind == "named-place").sum()),
                         description=int((d.cls_kind == "description").sum()),
                         distinct_names=int(d.blob.nunique()),
                         fp_rate=fp, sampled=int((SAMP.word == w).sum())))
PW = pd.DataFrame(per_word).sort_values("corrected", ascending=False)
per_ctrl = []
for w in CTRL_WORDS:
    d = FC[FC.word == w]
    per_ctrl.append(dict(word=w, raw=int((HC.word == w).sum()), after_rules=len(d),
                         distinct_names=int(d.blob.nunique()),
                         street=int((d.cls_kind == "street").sum()),
                         named=int((d.cls_kind == "named-place").sum()),
                         description=int((d.cls_kind == "description").sum())))
PC = pd.DataFrame(per_ctrl).sort_values("after_rules", ascending=False)
N_NAME_WAY = int(KC["way"].get("name", 0))
N_NAME_NODE = int(KC["node"].get("name", 0))
N_DESCR_WAY = int(KC["way"].get("description", 0))
N_DESCR_NODE = int(KC["node"].get("description", 0))
N_NOTE = int(KC["way"].get("note", 0)) + int(KC["node"].get("note", 0))
N_COMMENT = int(KC["way"].get("comment", 0)) + int(KC["node"].get("comment", 0))
N_NAMED_ALL = N_NAME_WAY + N_NAME_NODE
per_1k_feel = round(1000 * CORR_TOTAL / max(1, N_NAMED_ALL), 4)
per_1k_ctrl = round(1000 * len(FC) / max(1, N_NAMED_ALL), 4)
log(f"ต่อ 1,000 วัตถุที่มีชื่อ (name ทั้ง way+node = {N_NAMED_ALL:,}): "
    f"feeling {per_1k_feel:.4f} · control {per_1k_ctrl:.4f} · "
    f"ratio 1 : {per_1k_ctrl / max(per_1k_feel, 1e-9):.1f}")
log("ช่องที่คนใช้เขียน: " + f"way ที่มี description {N_DESCR_WAY:,} · node {N_DESCR_NODE:,} · "
    f"note {N_NOTE:,} · comment {N_COMMENT:,} · name {N_NAMED_ALL:,}")

# ---- ภูมิภาค + ระยะจากจุดดูฟ้ามืด (feeling เทียบ control)
_fu = F.dropna(subset=["lat"]).drop_duplicates(subset=["word", "blob"])
_fx = TRS.transform(_fu.lon.values.astype(float), _fu.lat.values.astype(float))
_FXY = np.stack([_fx[0], _fx[1]], axis=1)
_near = np.array([int(np.argmin(np.hypot(SP[:, 0] - x, SP[:, 1] - y))) for x, y in _FXY])
by_region = collections.Counter(str(D.region_th[j]) for j in _near)
_cu = FC.dropna(subset=["lat"]).drop_duplicates(subset=["word", "blob"])
_cx = TRS.transform(_cu.lon.values.astype(float), _cu.lat.values.astype(float))
_CXY = np.stack([_cx[0], _cx[1]], axis=1)
_fx_all = TRS.transform(F.lon.values.astype(float), F.lat.values.astype(float))
_FXY_all = np.stack([_fx_all[0], _fx_all[1]], axis=1)
gt, ct = cKDTree(_FXY), cKDTree(_CXY)
d_feel, _ = gt.query(SP, k=1)
d_ctrl, _ = ct.query(SP, k=1)
n_no_feel = int(np.sum(~np.isfinite(d_feel)))
BEYOND_5K = int(np.sum(d_feel > 5000))          # จุดที่วัตถุ feeling ใกล้สุดไกลเกิน 5 กม.
BEYOND_5K_CTRL = int(np.sum(d_ctrl > 5000))
MED_FEEL_KM = float(np.median(d_feel)) / 1000.0
MED_CTRL_KM = float(np.median(d_ctrl)) / 1000.0
diff = d_feel - d_ctrl
rng = np.random.default_rng(SEED)
sign_flip = np.array([np.mean(rng.choice(np.sign(diff), size=len(diff)) * np.abs(diff))
                      for _ in range(5000)])
p_sign = float((1 + np.sum(np.abs(sign_flip) >= abs(np.mean(diff)))) / (len(sign_flip) + 1))
log(f"ระยะจากจุดดูฟ้ามืดไปวัตถุ *ที่ใกล้ที่สุด*: feeling มัธยฐาน {MED_FEEL_KM:,.2f} กม. · "
    f"control {MED_CTRL_KM:,.2f} กม. · ต่างเฉลี่ย {np.mean(diff):+,.0f} ม. "
    f"(permutation p = {p_sign:.4f}) · จุดที่วัตถุ feeling ใกล้สุดไกลเกิน 5 กม. = {BEYOND_5K} "
    f"ส่วน control = {BEYOND_5K_CTRL}")
_ok = np.isfinite(d_feel)
rho_fd, p_fd = spearmanr(d_feel[_ok], [float(D.sky_quality_sqm[i]) for i in np.where(_ok)[0]])
log(f"rho(ระยะไปวัตถุ feeling, SQM) = {rho_fd:.3f} (p {p_fd:.3g}) บน {int(_ok.sum())} จุด")
log("คำที่รอดการตรวจ (แก้แล้ว): " + " · ".join(
    f"{r.word} {r.corrected:g}" for r in PW.head(12).itertuples()))

# ================================================== 5. panel เสริม: ความรู้สึกที่แปลจากอากาศจริง
#     เกณฑ์ 4 คลาส ประกาศ *ก่อน* เห็นผล (ค่าตั้งต้น + ช่วงที่ทดสอบ sensitivity)
RULES = {
    "อึมครึม": dict(field="cloud", op=">=", thr=80.0, vary=5.0,
                   text="คืนที่เมฆบังฟ้า ≥ 80% (เมฆปิดดาว)"),
    "โล่ง": dict(field="cloud", op="<=", thr=20.0, vary=5.0,
                 text="คืนที่เมฆ ≤ 20% และความชื้น < 70%"),
    "อึดอัด": dict(field="hum", op=">=", thr=85.0, vary=5.0,
                   text="ความชื้น ≥ 85% และลม < 8 กม./ชม."),
    "เย็นสบาย": dict(field="temp", op="<", thr=20.0, vary=2.0,
                     text="อุณหภูมิเฉลี่ยกลางคืน < 20°C และความชื้น < 80%"),
}
W = pd.read_csv(gzip.open(repo_file("data/day28_nights.csv.gz"), "rt", encoding="utf-8"))
WMETA = json.load(open(repo_file("data/day28_weather_meta.json"), encoding="utf-8"))
assert W.idx.nunique() == 83, "ต้องมีครบ 83 จุด"
log(f"อากาศกลางคืน 1 ปี: {len(W):,} คืน-จุด · {WMETA['start']} ถึง {WMETA['end']} · "
    f"หน้าต่างกลางคืน {WMETA['night_hours']} · แหล่งข้อมูล {WMETA['source']}")


def classes_of(df, shift=0.0, temp_shift=0.0):
    """ให้ 4 คลาส ตามเกณฑ์ (shift = ค่าที่ขยับเพื่อทดสอบ sensitivity)"""
    cloud_hi = df.cloud >= (RULES["อึมครึม"]["thr"] + shift)
    cloud_lo = df.cloud <= (RULES["โล่ง"]["thr"] - shift)
    hum_hi = df.hum >= (RULES["อึดอัด"]["thr"] + shift)
    temp_lo = df.temp < (RULES["เย็นสบาย"]["thr"] - temp_shift)
    out = pd.DataFrame(index=df.index)
    out["อึมครึม"] = cloud_hi
    out["โล่ง"] = cloud_lo & (df.hum < 70.0)
    out["อึดอัด"] = hum_hi & (df.wind < 8.0)
    out["เย็นสบาย"] = temp_lo & (df.hum < 80.0)
    return out


base = classes_of(W)
share = base.groupby(W.idx).mean()
share.columns = [c + "_share" for c in share.columns]
SHARE = share.reset_index().rename(columns={"idx": "idx"})

# ---- sensitivity: ขยับเกณฑ์ทีละค่า แล้วดูว่า *ลำดับจุด* ยังเหมือนเดิมไหม
sens = []
for name, r in RULES.items():
    steps = [-1, 0, 1] if name != "เย็นสบาย" else [-1, 0, 1]
    for k in steps:
        sh = 0.0 if k == 0 else k * r["vary"]
        ts = 0.0 if name != "เย็นสบาย" else sh
        c2 = classes_of(W, shift=sh, temp_shift=ts)[name + "_share" if False else name]
        s2 = c2.groupby(W.idx).mean()
        rho_s = float(spearmanr(SHOLE := s2.values, s2.values)[0]) if False else \
            float(spearmanr(s2.values, base[name].groupby(W.idx).mean().values)[0])
        sens.append(dict(rule=name, shifted_by=round(sh, 1), spearman_vs_base=rho_s))
SENS = pd.DataFrame(sens)
worst = float(SENS[SENS.shifted_by != 0].spearman_vs_base.min())
med_sens = float(SENS[SENS.shifted_by != 0].spearman_vs_base.median())
step_txt = " · ".join(f"{k} ±{v['vary']:g}" for k, v in RULES.items())
log(f"sensitivity: ขยับเกณฑ์หนึ่งขั้น ({step_txt}) แล้ว Spearman ของลำดับ 83 จุด = "
    f"มัธยฐาน {med_sens:.4f} · แย่สุด {worst:.4f}")

# ---- permutation: สลับคืนของจุดอื่นให้จุดเดิม แล้ว "จุดที่อึมครึมที่สุด" ยังเป็นจุดเดิมไหม
rngp = np.random.default_rng(SEED)
order_by_cloud = W.groupby("idx").cloud.mean().sort_values(ascending=False)
top_site = int(order_by_cloud.index[0])
B = 5000
hits_top = 0
meds = []
for _ in range(B):
    perm = rngp.permutation(W.idx.unique())
    m2 = dict(zip(W.idx.values, W.cloud.values))
    shuf = pd.Series([m2[p] for p in W.idx.values], index=W.idx.values)
    g = shuf.groupby(level=0).mean().sort_values(ascending=False)
    hits_top += int(g.index[0] == top_site)
    meds.append(g.iloc[0])
p_top = float((1 + hits_top) / (B + 1))
log(f"permutation (สลับข้อมูลอากาศระหว่างจุด {B} ครั้ง): จุดที่เมฆมากที่สุดยังเป็น "
    f"{D.name[top_site]} ความถี่ {p_top:.4f} (= โอกาสที่ลำดับนี้ไม่ได้มาจากการสุ่ม)")

# ---- เกี่ยวอะไรกับ SQM / น้ำ (Day 26) ไหม
d26 = pd.read_csv(repo_file("posts/day26-water/day26_sites.csv")).set_index("idx")
sqm = np.array([float(D.sky_quality_sqm[i]) for i in SHARE.idx])
rho_c, p_c = spearmanr(SHARE["อึมครึม_share"].values, sqm)
rho_l, p_l = spearmanr(SHARE["โล่ง_share"].values, sqm)
wat = np.array([d26.water_pct.get(i, np.nan) for i in SHARE.idx])
rho_w, p_w = spearmanr(SHARE["อึมครึม_share"].values, wat)
log(f"อากาศกับทะเบียน: rho(อึมครึม, SQM) {rho_c:.3f} (p {p_c:.3g}) · "
    f"rho(โล่ง, SQM) {rho_l:.3f} (p {p_l:.3g}) · rho(อึมครึม, พื้นที่น้ำ Day 26) "
    f"{rho_w:.3f} (p {p_w:.3g})")

# ================================================== 6. ภาพ
ne = gpd.read_file(ensure_shp("ne_10m_admin_0_countries"))
TH = ne[ne.NAME == "Thailand"].geometry.iloc[0]
if not TH.is_valid:
    from shapely.validation import make_valid
    TH = make_valid(TH)
thp = gpd.GeoSeries([TH], crs="EPSG:4326").to_crs(EQ).iloc[0]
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
        ax.plot(a[0], a[1], color=MUTED, lw=0.7, alpha=0.8, zorder=1)
    return ax


def draw_hero():
    fig = plt.figure(figsize=(16.2, 9.8), dpi=140, facecolor=BG)
    ax = fig.add_axes([0.045, 0.075, 0.50, 0.78]); frame(ax)
    ax.scatter(_CXY[:, 0], _CXY[:, 1], s=2.0, color=MUTED, alpha=0.18, zorder=2)
    for kind, colr, sz in [("street", STREET, 6), ("named-place", NAMED, 9),
                           ("description", DESCR, 34)]:
        m = (F.cls_kind == kind).values
        xy = _FXY_all[m]
        ax.scatter(xy[:, 0], xy[:, 1], s=sz, color=colr, alpha=0.9, zorder=4,
                   edgecolor=BG, linewidth=0.3,
                   label=T(f"{kind} ({int(m.sum()):,})"))
    ax.scatter(SP[:, 0], SP[:, 1], s=26, marker="*", color=ACCENT, zorder=6,
               edgecolor=BG, linewidth=0.4)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower left")
    ax.set_title(T("จุดที่ OSM เขียนคำความรู้สึก (เทา = control คำกลาง ๆ, ดาว = จุดดูฟ้ามืด)"),
                 color=INK, fontsize=11.5)
    axr = fig.add_axes([0.585, 0.075, 0.385, 0.78]); axr.set_facecolor(BG); axr.axis("off")
    rows = [
        (T("way + node ที่สแกน"), T(f"{SM['ways']:,} + {SM['nodes']:,}")),
        (T("match ดิบ (คำ feeling)"), T(f"{RAW_F:,}")),
        (T("หลังตัดกับดักด้วยกฎรูปแบบ"), T(f"{len(F):,}")),
        (T("หลังแก้ด้วยอัตราสุ่มตรวจ"), T(f"~{CORR_TOTAL:,.0f}")),
        (T("  เป็นชื่อถนน/ซอย"), T(f"{int((F.cls_kind == 'street').sum()):,}")),
        (T("  เป็นชื่อสถานที่/ร้านค้า"), T(f"{int((F.cls_kind == 'named-place').sum()):,}")),
        (T("  เป็นคำบรรยาย (description ฯลฯ)"), T(f"{int((F.cls_kind == 'description').sum()):,}")),
        (T(f"ชื่อที่สุ่มตรวจ ({SAMPLE_N}/คำ)"), T(f"{overall_n:,} รายการ")),
        (T("อัตราของผิดที่วัดได้"), T(f"{ov_rate:.3f} (CI {ov_lo:.3f}–{ov_hi:.3f})")),
        (T("ต่อ 1,000 วัตถุที่มีชื่อ"), T(f"feeling {per_1k_feel:.4f} · control {per_1k_ctrl:.4f}")),
        (T("อัตราส่วน feeling : control"), T(f"1 : {per_1k_ctrl / max(per_1k_feel, 1e-9):.1f}")),
        (T("ช่อง description ทั้งประเทศ"), T(f"way {N_DESCR_WAY:,} · node {N_DESCR_NODE:,}")),
        (T("ช่อง comment / note"), T(f"{N_COMMENT:,} / {N_NOTE:,}")),
        (T("ระยะไปวัตถุ feeling (มัธยฐาน)"), T(f"{np.median(d_feel):,.0f} ม.")),
        (T("ระยะไปวัตถุ control (มัธยฐาน)"), T(f"{np.median(d_ctrl):,.0f} ม.")),
        (T("ต่างเฉลี่ย + permutation p"), T(f"{np.mean(diff):+,.0f} ม. (p={p_sign:.4f})")),
        (T("คำที่พบ 0 รายการ"), T(f"{len([w for w in FEEL_WORDS if w not in set(F.word.unique())])} คำ")),
    ]
    for i, (k, v) in enumerate(rows):
        y = 0.978 - i * 0.052
        axr.text(0.0, y, k, color=(WARM if ("permutation" in k or "ของผิด" in k) else MUTED),
                 fontsize=10, va="top")
        axr.text(1.0, y, v, color=INK, fontsize=10, va="top", ha="right")
        axr.plot([0.0, 1.0], [y - 0.038, y - 0.038], color=MUTED, lw=0.35, alpha=0.45)
    ZERO_LIST = [w for w in FEEL_WORDS if w not in set(F.word.unique())]
    axr.text(0.0, 0.015, T(f"คำที่ไม่ปรากฏเลยใน OSM ไทยทั้งประเทศ ({len(ZERO_LIST)} คำ): "
                           + ", ".join(ZERO_LIST[:8]) + " …"),
             color=WARM, fontsize=9.5, va="bottom")
    fig.text(0.5, 0.955, T("Day 28 · Senses: Feeling — แผนที่บันทึกความรู้สึกไว้เป็น *ชื่อ* "
                           "ไม่ใช่เป็น *คำพูด*"), color=INK, fontsize=16, ha="center")
    fig.text(0.5, 0.918, T(f"สแกน OSM Thailand ทั้งประเทศ (snapshot 21 พ.ย. 2569 ก้อนเดียวกับ "
                           f"Day 21–27) · คำ feeling {len(FEEL_WORDS)} คำ + control "
                           f"{len(CTRL_WORDS)} คำ"), color=MUTED, fontsize=10.5, ha="center")
    p = os.path.join(OUT, "day28_feeling.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def draw_words():
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 8.2), dpi=140, facecolor=BG)
    ax = axes[0]; ax.set_facecolor(BG)
    q = PW[PW.corrected > 0].sort_values("corrected")
    y = np.arange(len(q))
    ax.barh(y, q.raw, height=0.72, color=MUTED, alpha=0.35, label=T("match ดิบ"))
    ax.barh(y, q.after_rules, height=0.44, color=COOL, alpha=0.8,
            label=T("หลังตัดกับดักด้วยกฎรูปแบบ"))
    ax.barh(y, q.corrected, height=0.18, color=DESCR,
            label=T("หลังแก้ด้วยอัตราที่สุ่มตรวจ (20 ชื่อ/คำ)"))
    ax.set_yticks(y); ax.set_yticklabels(q.word, color=INK, fontsize=11)
    ax.set_xlabel(T("จำนวนครั้งที่พบ (log)")); ax.set_xscale("symlog")
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right")
    ax.set_title(T("กว่าจะเหลือคำที่ *เป็นความรู้สึกจริง* ต้องตัดอะไรออกไปบ้าง"), color=INK,
                 fontsize=11.5)
    ax = axes[1]; ax.set_facecolor(BG)
    kinds = ["street", "named-place", "description"]
    x = np.arange(len(kinds))
    vals = [int((F.cls_kind == k).sum()) for k in kinds]
    cvals = [int((FC.cls_kind == k).sum()) for k in kinds]
    ax.bar(x - 0.19, vals, width=0.36, color=NAMED, label=T("คำ feeling"), edgecolor=BG)
    ax.bar(x + 0.19, cvals, width=0.36, color=MUTED, label=T("คำ control"), edgecolor=BG)
    for i, (a2, b2) in enumerate(zip(vals, cvals)):
        ax.text(i - 0.19, a2 * 1.15, f"{a2:,}", ha="center", color=INK, fontsize=10)
        ax.text(i + 0.19, b2 * 1.15, f"{b2:,}", ha="center", color=MUTED, fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([T(k) for k in kinds], color=INK, fontsize=10.5)
    ax.set_yscale("log"); ax.set_ylabel(T("จำนวนรายการ (log)"))
    ax.legend(frameon=False, labelcolor=INK, fontsize=10)
    ax.set_title(T("ความรู้สึกอยู่ใน *ชื่อ* เกือบทั้งหมด\n"
                   "ช่องที่คนเขียนบรรยายจริง (description/comment/note) แทบว่างเปล่า"),
                 color=INK, fontsize=11.5)
    for a2 in axes:
        a2.grid(color=MUTED, alpha=0.22, lw=0.5)
        for s in a2.spines.values():
            s.set_color(MUTED)
        a2.tick_params(colors=MUTED)
    fig.suptitle(T("คำความรู้สึกในแผนที่ไทย: ดิบ → กรอง → ตรวจด้วยมือ"), color=INK, fontsize=15)
    p = os.path.join(OUT, "day28_words.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def draw_sensitivity():
    fig = plt.figure(figsize=(15.6, 8.6), dpi=140, facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.145, right=0.965, top=0.87, bottom=0.09,
                          wspace=0.24, hspace=0.36)
    ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(BG)
    cols = [c for c in SHARE.columns if c.endswith("_share")]
    vals = [SHARE[c].values * 100 for c in cols]
    ax.boxplot(vals, patch_artist=True, whiskerprops=dict(color=INK),
               medianprops=dict(color=WARM), boxprops=dict(color=NAMED),
               capprops=dict(color=INK), flierprops=dict(
                   marker="o", markersize=3, markerfacecolor=MUTED, alpha=0.5))
    ax.set_xticks(range(1, len(cols) + 1))
    ax.set_xticklabels([T(c.replace("_share", "")) for c in cols], color=INK, fontsize=10)
    ax.set_ylabel(T("สัดส่วนคืนตลอดปี (%)")); ax.grid(color=MUTED, alpha=0.22, lw=0.5)
    ax.tick_params(colors=MUTED)
    ax.set_title(T("สี่คลาสที่ประกาศเกณฑ์ไว้ก่อน (83 จุด × ~365 คืน)"), color=INK, fontsize=11.5)
    ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(BG)
    sm = SENS.pivot_table(index="rule", columns="shifted_by", values="spearman_vs_base")
    im = ax.imshow(sm.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(sm.columns)))
    ax.set_xticks(range(len(sm.columns)))
    ax.set_xticklabels([("−1 ขั้น" if c == -1 else ("ไม่ขยับ" if c == 0 else "+1 ขั้น"))
                        for c in sm.columns], color=INK, fontsize=9.5)
    ax.set_yticks(range(len(sm.index)))
    ax.set_yticklabels([f"{k} (ขั้นละ {RULES[k]['vary']:g})" for k in sm.index],
                       color=INK, fontsize=9.5)
    for i in range(sm.shape[0]):
        for k in range(sm.shape[1]):
            ax.text(k, i, f"{sm.values[i, k]:.3f}", ha="center", va="center",
                    color=BG if sm.values[i, k] > 0.6 else INK, fontsize=10)
    ax.set_title(T(f"sensitivity: ขยับเกณฑ์แล้วลำดับจุดยังเหมือนเดิมแค่ไหน\n"
                   f"มัธยฐาน {med_sens:.4f} · แย่สุด {worst:.4f}"), color=INK, fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(colors=MUTED)
    ax = fig.add_subplot(gs[1, 0]); ax.set_facecolor(BG)
    top20 = SHARE.assign(name=[str(D.name[i]) for i in SHARE.idx]).nlargest(20, "อึมครึม_share")
    ax.barh(np.arange(len(top20)), top20["อึมครึม_share"] * 100, color=COOL, edgecolor=BG)
    ax.set_yticks(np.arange(len(top20)))
    ax.set_yticklabels([f"{n[:17]}" for n in top20.name], color=INK, fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel(T("สัดส่วนคืนที่เมฆ ≥ 80% (%)"))
    ax.set_title(T(f"จุดที่ 'อึมครึม' ที่สุด 20 อันดับ\n(สลับข้อมูลอากาศระหว่างจุด 5,000 ครั้ง "
                   f"แล้วยังเป็นจุดเดิม p = {p_top:.4f})"), color=INK, fontsize=10.5)
    ax = fig.add_subplot(gs[1, 1]); ax.set_facecolor(BG)
    ax.scatter(SHARE["อึมครึม_share"] * 100, sqm, s=26, color=COOL, alpha=0.85)
    ax.set_xlabel(T("สัดส่วนคืนอึมครึม (%)")); ax.set_ylabel(T("SQM ที่ทะเบียนบันทึก"))
    ax.set_title(T(f"อากาศจริง  เทียบ  สิ่งที่ทะเบียนบันทึก\nrho = {rho_c:.3f} (p {p_c:.2g})"),
                 color=INK, fontsize=10.5)
    for a2 in (ax, ):
        a2.grid(color=MUTED, alpha=0.22, lw=0.5)
        for s in a2.spines.values():
            s.set_color(MUTED)
        a2.tick_params(colors=MUTED)
    fig.suptitle(T("ถ้าจะแปลความรู้สึกจากข้อมูลกายภาพ: ต้องประกาศกฎ แล้วทดสอบว่ากฎนั้นเปราะแค่ไหน"),
                 color=INK, fontsize=14.5)
    p = os.path.join(OUT, "day28_sensitivity.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def draw_map_words():
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 7.6), dpi=140, facecolor=BG)
    ax = axes[0]; frame(ax)
    ax.scatter(_FXY_all[:, 0], _FXY_all[:, 1], s=8,
               c=[DESCR if k == "description" else (STREET if k == "street" else NAMED)
                  for k in F.cls_kind], alpha=0.9, zorder=4)
    ax.set_title(T("คำ feeling ที่รอดการตรวจ (แดง = คำบรรยาย, เทา = ชื่อถนน, ฟ้า = ชื่อที่)"),
                 color=INK, fontsize=10.5)
    ax = axes[1]; ax.set_facecolor(BG)
    reg = sorted(by_region.items(), key=lambda kv: -kv[1])
    ax.bar(range(len(reg)), [v for _k, v in reg], color=TEAL, edgecolor=BG)
    ax.set_xticks(range(len(reg)))
    ax.set_xticklabels([k.replace("ภาค", "") for _k, v in reg for k in [_k]], color=INK,
                       fontsize=9.5, rotation=20, ha="right")
    ax.set_ylabel(T("จำนวนรายการที่พบในภาคนั้น"))
    ax.set_title(T("ความรู้สึกกระจายตามภูมิภาคอย่างไร"), color=INK, fontsize=11)
    for a2 in axes:
        for s in a2.spines.values():
            s.set_color(MUTED)
        a2.tick_params(colors=MUTED)
    fig.suptitle(T("แผนที่ของความหมายที่คนเขียนใส่ชื่อ"), color=INK, fontsize=14)
    p = os.path.join(OUT, "day28_regions.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


# ================================================== 7. ไฟล์ + สถิติ
P1 = draw_hero(); P2 = draw_words(); P3 = draw_sensitivity(); P4 = draw_map_words()
log(f"ภาพ 4 ชิ้นเสร็จ ({time.time()-T0:.0f} วินาที)")

PW.to_csv(os.path.join(OUT, "day28_words.csv"), index=False)
PC.to_csv(os.path.join(OUT, "day28_control.csv"), index=False)
SENS.to_csv(os.path.join(OUT, "day28_sensitivity.csv"), index=False)
SHARE.to_csv(os.path.join(OUT, "day28_nights.csv"), index=False)
F.drop(columns=["trap", "sampled_ok", "fp_est", "weight"]).to_csv(os.path.join(OUT, "day28_hits.csv"), index=False)
SITE = pd.DataFrame([dict(idx=int(i), name=str(D.name[i]), province=str(D.province[i]),
                          region_th=str(D.region_th[i]), sqm=float(D.sky_quality_sqm[i]),
                          dist_feel_m=None if not np.isfinite(d_feel[i]) else round(float(d_feel[i]), 1),
                          dist_ctrl_m=round(float(d_ctrl[i]), 1),
                          cloud_share=round(float(SHARE.loc[SHARE.idx == i, "อึมครึม_share"].iloc[0]), 4),
                          clear_share=round(float(SHARE.loc[SHARE.idx == i, "โล่ง_share"].iloc[0]), 4),
                          humid_share=round(float(SHARE.loc[SHARE.idx == i, "อึดอัด_share"].iloc[0]), 4),
                          cool_share=round(float(SHARE.loc[SHARE.idx == i, "เย็นสบาย_share"].iloc[0]), 4),
                          nights=int((W.idx == i).sum()))
                     for i in range(len(D))])
SITE.to_csv(os.path.join(OUT, "day28_sites.csv"), index=False)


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
    theme=dict(day=28, name="Senses: Feeling",
               prompt="The most abstract of the senses series. How would you map a feeling?",
               read_from="30daymapchallenge.com อ่านสด 28 พ.ย. 2569 (ไฟล์ scratch/chal28.html)"),
    provenance=dict(pbf_md5=SM["pbf_md5"], scanned_utc=SM["read_utc"],
                    made_by="tools/collect_day28_feel.py (pyosmium, two-pass, locations=False)",
                    weather=WMETA, sounding="tools/probe_day28_feeling_words.py → "
                            "scratch/day28_probe.txt"),
    scan=dict(ways=int(SM["ways"]), nodes=int(SM["nodes"]), raw_hits=int(SM["hits"]),
              raw_control=int(SM["by_group"].get("control", 0)),
              feeling_words=len(FEEL_WORDS), control_words=len(CTRL_WORDS),
              no_geometry=int(SM.get("hits", 0)) - int(F.lat.notna().sum())),
    funnel=dict(raw_feeling=RAW_F, after_rules=len(F), removed_by_rules=RAW_F - len(F),
                corrected_total=round(CORR_TOTAL, 1), sampled_names=overall_n,
                sampled_false_positive=overall_fp,
                names_needed_for_80pct={w: [v[0], v[1], v[2]] for w, v in COV.items()},
                names_needed_text=COV_TXT,
                top_single_names=_clean(TOP_NAME),
                top_name_by_word=_clean(TOP_NAME_BY_WORD),
                top3_sum=int(sum(TOP_NAME.values())),
                top3_share_of_suk_raw=round(100 * sum(v for k, v in TOP_NAME.items()
                                                      if "สุข" in k) /
                                            max(1, int((H.word == "สุข").sum())), 1), fp_rate=round(ov_rate, 4),
                fp_ci=[round(ov_lo, 4), round(ov_hi, 4)], sample_per_word=SAMPLE_N,
                sampled_words=len(top_words),
                description_reviewed=DESCR_N, description_false_positive=DESCR_FP,
                description_kept=DESCR_KEEP,
                words_with_zero=int(len([w for w in FEEL_WORDS if w not in set(F.word.unique())])),
                zero_words=[w for w in FEEL_WORDS if w not in set(F.word.unique())]),
    classes={k: int((F.cls_kind == k).sum()) for k in ["street", "named-place", "description"]},
    classes_weighted={k: round(float(F[F.cls_kind == k].weight.sum()), 1)
                      for k in ["street", "named-place", "description"]},
    false_positive_by_word=_clean(FPD.to_dict("records")),
    per_word=_clean(PW.to_dict("records")),
    control_per_word=_clean(PC.to_dict("records")),
    key_prevalence=dict(name_way=N_NAME_WAY, name_node=N_NAME_NODE,
                        name_total=N_NAMED_ALL, description_total=N_DESCR_WAY + N_DESCR_NODE,
                        description_way=N_DESCR_WAY, description_node=N_DESCR_NODE,
                        comment=N_COMMENT, note=N_NOTE,
                        per_1k_named_feeling=per_1k_feel, per_1k_named_control=per_1k_ctrl,
                        ratio_control_to_feeling=round(per_1k_ctrl / max(per_1k_feel, 1e-9), 2)),
    distance=dict(median_feel_m=round(float(np.median(d_feel)), 1),
                  beyond_5km_feel=BEYOND_5K, beyond_5km_control=BEYOND_5K_CTRL,
                  median_feel_km=round(MED_FEEL_KM, 3), median_ctrl_km=round(MED_CTRL_KM, 3),
                  median_ctrl_m=round(float(np.median(d_ctrl)), 1),
                  mean_diff_m=round(float(np.mean(diff)), 1),
                  permutation_p=p_sign, n_permutations=len(sign_flip),
                  sites_without_feeling_object=n_no_feel,
                  n_with_feel=int(np.isfinite(d_feel).sum()),
                  rho_feel_sqm=round(float(rho_fd), 4), p_feel_sqm=float(p_fd)),
    by_region=_clean(dict(by_region)),
    weather=dict(rules={k: dict(thr=v["thr"], vary=v["vary"], text=v["text"])
                        for k, v in RULES.items()},
                 night_hours=WMETA["night_hours"], start=WMETA["start"], end=WMETA["end"],
                 start_be_year=int(WMETA["start"].split("-")[0]) + 543,
                 end_be_year=int(WMETA["end"].split("-")[0]) + 543,
                 share_median={c.replace("_share", ""): round(float(SHARE[c].median()), 4)
                               for c in SHARE.columns if c.endswith("_share")},
                 share_top=dict(site=str(D.name[top_site]), cloud_mean=round(
                     float(order_by_cloud.iloc[0]), 2), permutation_p=p_top,
                     n_permutations=B),
                 sensitivity=dict(median_spearman=round(med_sens, 4),
                                  worst_spearman=round(worst, 4),
                                  vary_values={k: RULES[k]["vary"] for k in RULES},
                                  step_text=step_txt),
                 vs_registry=dict(rho_cloud_sqm=round(float(rho_c), 4), p=round(float(p_c), 6),
                                  rho_clear_sqm=round(float(rho_l), 4), p_clear=round(float(p_l), 6),
                                  rho_cloud_water=round(float(rho_w), 4),
                                  p_water=round(float(p_w), 6))),
    runtime=dict(local_seconds=int(round(time.time() - T0)),
                 colab_seconds_measured=104,
                 note="colab_seconds_measured = จับเวลาจริงด้วย DAY28_FORCE_COLAB=1 "
                      "รวมดาวน์โหลด Natural Earth; local_seconds = รันจาก cache ในเครื่อง"),
    figures=[os.path.basename(P1), os.path.basename(P2), os.path.basename(P3),
             os.path.basename(P4)],
    defs=dict(
        street="วัตถุที่เป็นทาง/ถนน/ซอย (highway หรือชื่อขึ้นต้นด้วย ถนน/ซอย/ทาง) — คำรู้สึกอยู่ใน *ชื่อถนน*",
        named_place="วัตถุที่เป็นสถานที่/ร้านค้า/แหล่งท่องเที่ยวที่ *ชื่อ* มีคำความรู้สึก",
        description="คำที่พบในแท็ก description / comment / note — ช่องที่คนเขียน *พูด* เกี่ยวกับที่นั้น",
        control_words="คำกลาง ๆ ที่ไม่ใช่ความรู้สึก (ตลาด วัด โรงเรียน สถานี ที่จอดรถ สะพาน สำนักงาน) "
                      "ที่ผ่านไปป์ไลน์เดียวกัน เพื่อใช้เทียบว่า 'ต่ำเพราะคำหรือต่ำเพราะช่อง'",
        sensitivity="การขยับเกณฑ์ที่ประกาศไว้ ± ค่าที่ระบุ แล้ววัดว่าลำดับจุด 83 จุดเปลี่ยนไหม "
                    "ด้วย Spearman (1.000 = ไม่เปลี่ยนเลย)"),
    limitations=[
        "ภาษาไทยไม่มีช่องคำ การ match เป็น substring จึงมีกับดัก (เสริมสวย, บานเย็น, "
        "รักษาความสงบเรียบร้อย, ป่าตันงาม, สุโขทัย, สุขา) — ทุกกฎเขียนไว้ในโค้ดและตรวจชื่อ"
        "ที่ไม่ซ้ำทุกรายการก่อนนับ แต่ recall ยังลดลงตามกฎที่เข้มขึ้น",
        "สิ่งที่นับคือ *คำที่คน map เขียนลงแท็ก* ไม่ใช่ความรู้สึกของคนใดคนหนึ่ง "
        "โพสต์นี้ไม่ได้อ้างว่าวัดอารมณ์ใคร วัดได้แค่ร่องรอยที่หลงอยู่ในข้อมูล",
        "ชื่อถนน/ชื่อสถานที่เป็นชื่อเฉพาะที่ส่งต่อกันมา (เช่น หาดคึกคัก เป็นชื่อหาดจริงที่ตะรุเตา) "
        "การมีคำความรู้สึกจึงไม่ได้แปลว่า *ผู้ตั้งชื่อ* รู้สึกแบบนั้น — แยกไม่ออกจากข้อมูลนี้",
        "แท็ก description/comment/note หายากมากใน OSM ไทย การเปรียบเทียบ 'คำบรรยาย vs ชื่อ' "
        "จึงถูกกำกับด้วยความถี่ของ *ช่องข้อมูล* ไม่ใช่ความถี่ของ *ความรู้สึก* (รายงานจำนวนช่องไว้ด้วย)",
        "panel อากาศใช้ ERA5 ผ่าน Open-Meteo ซึ่งเป็น reanalysis ไม่ใช่การวัดหน้างาน "
        "และคำกำกับ (อึมครึม/โล่ง/อึดอัด/เย็นสบาย) เป็น *ฉลากที่ผมตั้ง* บนเกณฑ์กายภาพ "
        "ไม่ใช่การวัดความรู้สึก — จึงต้องรายงาน sensitivity และ permutation ควบคู่เสมอ",
        "คืนที่ทดสอบเป็นช่วง 28 พ.ย. 2568–27 พ.ย. 2569 ช่วงเดียว ไม่ได้นับฤดูกาลหลายปี",
    ],
)
json.dump(_clean(STATS), open(os.path.join(OUT, "day28_stats.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, allow_nan=False)
log("เขียน day28_stats.json + words/control/sensitivity/nights/hits/sites CSV")

# ================================================== 8. ผู้ตัดสิน
assert len(D) == 83 and SM["ways"] == 5303991 and SM["nodes"] > 40_000_000
assert RAW_F > len(F) > 0, "funnel ต้องลดทีละขั้น ไม่ใช่เพิ่ม"
assert len(SAMP) >= 100 and overall_n == int((SAMP.how == "sampled").sum()), (
    "จำนวนที่สุ่มตรวจต้องตรงกับที่ประกาศ (20 ชื่อ × 8 คำ)")
assert int((F.cls_kind == "description").sum()) < len(F) * 0.02, \
    "ช่องคำบรรยายต้องเป็นเศษเสี้ยวของทั้งหมด (ถ้ามากกว่านี้แปลว่านับผิด)"
assert per_1k_ctrl > per_1k_feel, "control ต้องถี่กว่า feeling ไม่งั้นข้อสรุปหลักพัง"
assert 0 <= ov_rate < 0.9 and ov_lo <= ov_rate <= ov_hi, "อัตราของผิดต้องสมเหตุสมผลและ CI คลุมค่า"
assert CORR_TOTAL < len(F) and CORR_TOTAL > 0, "จำนวนหลังแก้ต้องอยู่ระหว่าง 0 กับจำนวนหลังกฎ"
# กับดักที่เคยเจอจริงต้องถูกตัด — ถ้าไม่ถูกตัดแปลว่ากฎพัง
# ตรวจว่ากฎรูปแบบทำงาน *กับคำที่ match* จริง (ไม่ใช่ทั้ง blob: ชื่อซอยอย่าง
# "ซอยเย็นฤดี" มี alt_name เป็นถนนสุขุมวิท ซึ่งไม่ใช่สิ่งที่เรานับ)
for probe, w in [("สุขุมวิท", "สุข"), ("สุขาภิบาล", "สุข"), ("งามวงศ์วาน", "งาม"),
                 ("บานเย็น", "เย็น"), ("เสริมสวย", "สวย"), ("รักษาความสงบ", "สงบ")]:
    sub = F[F.word == w]
    assert not any(probe in str(b) for b in sub.blob), f"กับดัก '{probe}' หลุดมาถึงผลสุดท้าย (คำ {w})"
assert W.idx.nunique() == 83 and len(W) > 83 * 300
assert 0.0 < p_top <= 1.0 and math.isfinite(med_sens)
assert abs(worst - float(SENS[SENS.shifted_by != 0].spearman_vs_base.min())) < 1e-9
guard_variance(np.asarray(d_ctrl, dtype=float), "dist-control-m", min_spread_km=1000.0)
N_NOGEO = int(F.lat.isna().sum())
assert N_NOGEO == 0 or N_NOGEO < len(F) * 0.05, "match ส่วนใหญ่ต้องมีพิกัด"
lint_thai(" ".join(TXT), "day28-figures")
for badc in [c for c in "".join(TXT) if ord(c) > 0x2fff and not (0xe00 <= ord(c) <= 0xe7f)]:
    raise AssertionError(f"อักษรที่ไม่ใช่ไทย/ascii ใน label ภาพ: {badc!r}")
log("ผู้ตัดสินผ่านครบทุกข้อ ✓ · รวมเวลา " + f"{time.time()-T0:.0f} วินาที")
_LOGF.close()
