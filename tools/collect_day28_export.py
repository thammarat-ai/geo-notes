# -*- coding: utf-8 -*-
"""
collect_day28_export.py — ส่งออกผลสแกนคำความรู้สึก + ข้อมูลอากาศกลางคืน เป็นไฟล์ใน repo
เพื่อให้ `tools/day28_feeling.py` รันบน Colab จบได้โดยไม่ต้องสแกน PBF 330 MB
(ธรรมเนียมเดียวกับ Day 25/26/27 ที่ทำให้ badge "Open In Colab" รันได้จริง)

รัน:  python tools/collect_day28_export.py   (หลัง collect_day28_feel.py + collect_day28_weather.py)
ออก: geo-notes/data/day28_hits.json.gz · day28_key_counts.json · day28_scan_meta.json ·
     geo-notes/data/day28_nights.csv.gz · day28_weather_meta.json
"""
import os, json, gzip, time, shutil, hashlib
import pandas as pd

WORK = r"D:\GIS30Days"
SRC = os.path.join(WORK, "cache", "day28")
DST = os.path.join(WORK, "geo-notes", "data")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(DST, exist_ok=True)
    pairs = [("hits.json.gz", "day28_hits.json.gz"),
             ("key_counts.json", "day28_key_counts.json"),
             ("scan_meta.json", "day28_scan_meta.json"),
             ("weather_meta.json", "day28_weather_meta.json")]
    for src, dst in pairs:
        s = os.path.join(SRC, src)
        d = os.path.join(DST, dst)
        shutil.copyfile(s, d)
        print(f"  {dst:26s} {os.path.getsize(d)/1e6:6.2f} MB")

    W = pd.read_csv(gzip.open(os.path.join(SRC, "weather.json.gz"), "rt", encoding="utf-8"))
    W.to_csv(gzip.open(os.path.join(DST, "day28_nights.csv.gz"), "wt", encoding="utf-8"),
             index=False)
    print(f"  {'day28_nights.csv.gz':26s} "
          f"{os.path.getsize(os.path.join(DST, 'day28_nights.csv.gz'))/1e6:6.2f} MB "
          f"({len(W):,} แถว)")

    sm = json.load(open(os.path.join(DST, "day28_scan_meta.json"), encoding="utf-8"))
    sm["exported_utc"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    sm["sha_hits"] = sha(os.path.join(DST, "day28_hits.json.gz"))
    json.dump(sm, open(os.path.join(DST, "day28_scan_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    assert sm["pbf_md5"] == "db3958a037ce717c462101b86e2f75f3"
    assert sm["hits"] == 46427 or sm["hits"] > 0
    print("export เสร็จ")


if __name__ == "__main__":
    main()
