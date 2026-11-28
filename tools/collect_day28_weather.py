# -*- coding: utf-8 -*-
"""
collect_day28_weather.py — ดึงสภาพอากาศ *กลางคืน* 1 ปีของจุดดูฟ้ามืด 83 จุด
จาก Open-Meteo ERA5 archive (API เปิด ไม่ต้องมี key) เพื่อใช้ทำ *panel เสริม* ของ Day 28

เหตุผลที่ต้องมี panel นี้: แบบที่ 1 (คำความรู้สึกใน OSM) ตอบว่า "แผนที่แทบไม่บันทึกความรู้สึก"
คำถามต่อไปคือ "แล้วถ้าเราจะแปลความรู้สึกจากข้อมูลกายภาพจริง ต้องทำอย่างไรถึงจะซื่อสัตย์"
คำตอบคือ: ต้อง *ประกาศกฎแปลก่อน* แล้วทดสอบว่าข้อสรุปไม่พังเมื่อขยับเกณฑ์ (sensitivity)

สิ่งที่เก็บต่อจุด: ค่าเฉลี่ยรายคืน (20:00–04:00 ตามเวลาท้องถิ่น) ของ
เมฆบังฟ้า, ความชื้นสัมพัทธ์, อุณหภูมิ, ลม, ปริมาณน้ำฝน — 365 คืน
การประกาศใช้: cache/day28/weather.json.gz + weather_meta.json
"""
import os, sys, json, time, gzip, datetime
import numpy as np, pandas as pd
import urllib.request

WORK = r"D:\GIS30Days"
CACHE = os.path.join(WORK, "cache", "day28")
REPO = os.path.join(WORK, "geo-notes")
os.makedirs(CACHE, exist_ok=True)
OUTF = os.path.join(CACHE, "weather.json.gz")
BASE = "https://archive-api.open-meteo.com/v1/archive"
# ERA5 มี latency ~5–10 วัน ถ้าขอถึงเมื่อวาน API จะตอบไม่ใช่ JSON (เจอจริงรอบแรก)
END = (datetime.date.today() - datetime.timedelta(days=12)).isoformat()
START = (datetime.date.fromisoformat(END) - datetime.timedelta(days=365)).isoformat()
HOURLY = "cloud_cover,relative_humidity_2m,temperature_2m,wind_speed_10m,precipitation"
NIGHT_HOURS = list(range(20, 24)) + list(range(0, 5))   # 20:00–04:00 = 9 ชั่วโมง
MAX_TRIES = 7


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


CHUNK_DAYS = 92        # ขอครั้งละ ~3 เดือน: ตอบเร็ว (1.5–2 วิ) และ cache ต่อช่วงได้
FAILED_CHUNKS = []
WDIR = os.path.join(CACHE, "w")
os.makedirs(WDIR, exist_ok=True)


def spans():
    d0 = datetime.date.fromisoformat(START)
    d1 = datetime.date.fromisoformat(END)
    out = []
    cur = d0
    while cur <= d1:
        nxt = min(cur + datetime.timedelta(days=CHUNK_DAYS - 1), d1)
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + datetime.timedelta(days=1)
    return out


def fetch(lat, lon, s, e):
    """ดึงช่วงหนึ่ง โดย cache ลงไฟล์ (บทเรียน Day 21: API ล้มกลางทางได้ งานต้อง resume ได้)"""
    dst = os.path.join(WDIR, f"{lat:.4f}_{lon:.4f}_{s}_{e}.json.gz")
    if os.path.exists(dst):
        return json.load(gzip.open(dst, "rt", encoding="utf-8"))
    url = (f"{BASE}?latitude={lat:.5f}&longitude={lon:.5f}&start_date={s}&end_date={e}"
           f"&hourly={HOURLY}&timezone=Asia%2FBangkok")
    last = None
    for k in range(MAX_TRIES):
        try:
            with urllib.request.urlopen(url, timeout=120) as f:
                d = json.load(f)
            if "hourly" not in d:
                raise RuntimeError(f"ไม่มี hourly ในคำตอบสำหรับ {s}..{e} (ช่วงวันอาจเกินที่ API มี)")
            with gzip.open(dst, "wt", encoding="utf-8") as g:
                json.dump(d, g)
            return d
        except Exception as ex:                     # network fail → retry แบบถอยหลัง
            last = ex
            time.sleep(min(60, 5 * (k + 1)))
    raise RuntimeError(f"fetch fail {s}..{e}: {last}")


def nightly(d):
    """รับทั้ง dict ที่มีคีย์ hourly และ dict ของ hourly โดยตรง"""
    """รวมค่ารายชั่วโมงเป็นรายคืน (เฉพาะหน้าต่างกลางคืนที่ประกาศไว้)"""
    h = d["hourly"] if "hourly" in d else d
    t = pd.to_datetime(pd.Series(h["time"]))
    df = pd.DataFrame({"date": t.dt.date, "hour": t.dt.hour})
    for k in ["cloud_cover", "relative_humidity_2m", "temperature_2m",
              "wind_speed_10m", "precipitation"]:
        df[k] = h[k]
    df = df[df.hour.isin(NIGHT_HOURS)]
    g = df.groupby("date").agg(
        cloud=("cloud_cover", "mean"), hum=("relative_humidity_2m", "mean"),
        temp=("temperature_2m", "mean"), wind=("wind_speed_10m", "mean"),
        rain=("precipitation", "sum"), n_hours=("cloud_cover", "count"))
    return g


def main():
    D = pd.read_csv(os.path.join(REPO, "data", "darksky_thailand.csv")).reset_index(drop=True)
    assert len(D) == 83
    rows = []
    t0 = time.time()
    SPANS = spans()
    n_from_cache = 0
    for i, r in D.iterrows():
        parts = {"time": [], "cloud_cover": [], "relative_humidity_2m": [],
                 "temperature_2m": [], "wind_speed_10m": [], "precipitation": []}
        for s, e in SPANS:
            fp = os.path.join(WDIR, f"{r.latitude:.4f}_{r.longitude:.4f}_{s}_{e}.json.gz")
            n_from_cache += int(os.path.exists(fp))
            try:
                dd = fetch(float(r.latitude), float(r.longitude), s, e)["hourly"]
            except RuntimeError as ex:            # ช่วงเดียวที่พังไม่ควรทำลายทั้งงาน
                FAILED_CHUNKS.append(f"{i}:{s}..{e}:{str(ex)[:60]}")
                continue
            for k in parts:
                parts[k].extend(dd[k])
        g = nightly(parts)
        for date, x in g.iterrows():
            rows.append(dict(idx=int(i), date=str(date), cloud=float(x.cloud),
                             hum=float(x.hum), temp=float(x.temp), wind=float(x.wind),
                             rain=float(x.rain), n_hours=int(x.n_hours)))
        if (i + 1) % 10 == 0:
            log(f"  {i+1}/83 จุด · แถวสะสม {len(rows):,} · cache ที่ใช้ {n_from_cache}/"
        f"{(i + 1) * len(SPANS)} · {time.time()-t0:.0f} วิ")
    W = pd.DataFrame(rows)
    W.to_csv(gzip.open(OUTF, "wt", encoding="utf-8"), index=False)
    meta = dict(source="Open-Meteo Historical Weather API (ERA5 reanalysis, no key required)",
                start=START, end=END, chunk_days=CHUNK_DAYS, n_chunks=len(spans()),
                night_hours="20:00-04:01 Asia/Bangkok (9 ชั่วโมง)",
                night_hours_list=NIGHT_HOURS, variables=HOURLY.split(","),
                sites=int(W.idx.nunique()), nights=int(W.date.nunique()),
                rows=int(len(W)), mean_nights_per_site=round(float(W.groupby("idx").size().mean()), 2),
                failed_chunks=FAILED_CHUNKS, n_failed_chunks=len(FAILED_CHUNKS),
                fetched_utc=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                secs=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(CACHE, "weather_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log(f"เขียน {OUTF} — {meta['rows']:,} แถว · {meta['sites']} จุด · "
        f"คืนเฉลี่ย/จุด {meta['mean_nights_per_site']} · ใช้เวลา {meta['secs']} วิ")
    assert meta["sites"] == 83, "ต้องได้ครบ 83 จุด"
    assert meta["rows"] > 83 * 300, "จำนวนคืนต่อจุดต้องใกล้ 365"


if __name__ == "__main__":
    main()
