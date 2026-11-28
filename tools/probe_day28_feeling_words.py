# -*- coding: utf-8 -*-
"""
probe_day28_feeling_words.py — สounding เท่านั้น: ใน OSM Thailand มี "คำความรู้สึก"
อยู่ในแท็กมากพอที่จะทำเป็นโพสต์ได้ไหม (นับดิบ ยังไม่กรองกับดักคำไทย)

รัน:  python tools/probe_day28_feeling_words.py
ออก: scratch/day28_probe.txt
"""
import os, sys, time, collections
import osmium

WORK = r"D:\GIS30Days"
PBF = os.path.join(WORK, "cache", "day21", "thailand.osm.pbf")

FEEL = ["สวย", "งาม", "สงบ", "เงียบ", "เย็น", "สบาย", "โรแมนติก", "โรแมนติค", "ผจญภัย",
        "น่ากลัว", "วังเวง", "คึกคัก", "น่ารัก", "ผ่อนคลาย", "เวิ้งว้าง", "โดดเดี่ยว",
        "อุดร", "สวยงาม"]
NEUTRAL = ["ตลาด", "วัด", "โรงเรียน", "สถานี", "ที่จอดรถ"]
KEYS_SEEN = collections.Counter()
HITS = collections.Counter()
HITS_BY_KEY = collections.defaultdict(collections.Counter)
EXAMPLES = collections.defaultdict(list)
N_WAYS = 0
N_TAGGED = 0


class Scan(osmium.SimpleHandler):
    def way(self, w):
        global N_WAYS, N_TAGGED
        N_WAYS += 1
        t = dict(w.tags)
        if not t:
            return
        N_TAGGED += 1
        for k in t:
            KEYS_SEEN[k] += 1
        for k in ("name", "description", "comment", "note", "short_name", "official_name",
                  "tourism", "leisure", "amenity"):
            v = t.get(k)
            if not v:
                continue
            for w_ in FEEL + NEUTRAL:
                if w_ in v:
                    HITS[w_] += 1
                    HITS_BY_KEY[w_][k] += 1
                    if len(EXAMPLES[w_]) < 4 and w_ in FEEL:
                        EXAMPLES[w_].append((k, v[:70]))


t0 = time.time()
s = Scan()
s.apply_file(PBF, locations=False)
out = []
out.append(f"way ทั้งหมด {N_WAYS:,} · way ที่มีแท็ก {N_TAGGED:,} · ใช้เวลา {time.time()-t0:.0f} วิ")
out.append(f"คีย์ที่พบ 20 อันดับ: {KEYS_SEEN.most_common(20)}")
out.append("\nคำความรู้สึก (นับดิบ ยังไม่กรองกับดักคำ):")
for w_ in FEEL:
    out.append(f"  {w_:12s} {HITS[w_]:6,}  โดยคีย์ {dict(HITS_BY_KEY[w_])}")
out.append("\nคำกลาง ๆ (control):")
for w_ in NEUTRAL:
    out.append(f"  {w_:12s} {HITS[w_]:6,}  โดยคีย์ {dict(HITS_BY_KEY[w_])}")
out.append("\nตัวอย่าง:")
for w_, ex in EXAMPLES.items():
    out.append(f"  {w_}: {ex}")
txt = "\n".join(out)
open(os.path.join(WORK, "scratch", "day28_probe.txt"), "w", encoding="utf-8").write(txt)
print(txt[:3000])
