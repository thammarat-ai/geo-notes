# -*- coding: utf-8 -*-
"""
collect_day28_feel.py — สแกน OSM Thailand หา "คำความรู้สึก" ที่คน map เขียนไว้จริง
ในแท็กทุกแบบที่คนใช้บรรยาย (name / name:th / name:en / alt_name / official_name /
short_name / description / comment / note / tourism / leisure) พร้อมสองอย่างที่สำคัญ:

  1) นับ *ความถี่ของคีย์* ทั้งประเทศ — เพราะถ้าไม่มีใครมีช่องให้เขียนความรู้สึก
     ผลนับคำจะต่ำจากโครงสร้างของข้อมูล ไม่ใช่เพราะคนไทยไม่รู้สึก
  2) เก็บทุกการ match พร้อม blob เต็ม + แท็กประเภทวัตถุ + พิกัด
     เพื่อ *ตรวจด้วยมือทุกรายการ* (บทเรียน Day 23: คำไทยไม่มีช่องคำ จึงมีกับดัก substring
     เช่น เสริมสวย / บานเย็น / ความสงบเรียบร้อย / ป่าตันงาม)

รัน:  python tools/collect_day28_feel.py          (ใช้เวลา ~4–6 นาที, locations=True)
ออก: cache/day28/{hits.json.gz, key_counts.json, scan_meta.json}
"""
import os, sys, json, time, gzip, collections
import osmium

WORK = r"D:\GIS30Days"
CACHE = os.path.join(WORK, "cache", "day28")
PBF = os.path.join(WORK, "cache", "day21", "thailand.osm.pbf")
os.makedirs(CACHE, exist_ok=True)

WORDS = ["สวย", "งาม", "สงบ", "เงียบ", "เย็น", "สบาย", "โรแมนติก", "โรแมนติค", "ผจญภัย", "น่ากลัว",
         "วังเวง", "คึกคัก", "น่ารัก", "ผ่อนคลาย", "เวิ้งว้าง", "โดดเดี่ยว", "ร่มรื่น",
         "ร่มเย็น", "ลึกลับ", "เศร้า", "หวาดเสียว", "ตื่นเต้น", "อบอุ่น", "บริสุทธิ์",
         "ยิ่งใหญ่", "อลังการ", "สวยงาม", "สุข", "สุนทรีย", "อ้างว้าง", "เยือกเย็น"]
CONTROL = ["ตลาด", "โรงเรียน", "สถานี", "วัด", "ที่จอดรถ", "สะพาน", "สำนักงาน"]
TEXT_KEYS = ["name", "name:th", "name:en", "alt_name", "official_name", "short_name",
             "description", "comment", "note", "tourism", "leisure", "amenity",
             "landuse", "place", "historic"]
CLASS_KEYS = ["highway", "tourism", "leisure", "amenity", "place", "building",
              "natural", "landuse", "shop", "historic", "waterway"]

HITS = []
KEY_COUNT = collections.Counter()          # คีย์ -> จำนวนวัตถุที่มีคีย์นั้น (ทั้งประเทศ)
KEY_COUNT_NODE = collections.Counter()
CLS_COUNT = collections.Counter()
N_WAYS = N_NODES = 0
WORDS_BY_KEY = collections.defaultdict(collections.Counter)


def scan_tags(tags, kind, ident, lat, lon):
    """คืน True ถ้ามี match (ไว้จด id ของ way ที่ต้องหาพิกัดทีหลัง)"""
    """ตรวจ blob ทุกคีย์ข้อความ แล้วเก็บการ match พร้อมบริบท"""
    if not tags:
        return False
    for k in TEXT_KEYS:
        v = tags.get(k)
        if v:
            (KEY_COUNT if kind == "way" else KEY_COUNT_NODE)[k] += 1
    blob = " | ".join(str(tags.get(k, "")) for k in TEXT_KEYS if tags.get(k))
    found = False
    if not blob:
        return found
    cls = ";".join(f"{k}={tags[k]}" for k in CLASS_KEYS if tags.get(k)) or "no-class"
    for w in WORDS:
        if w in blob:
            HITS.append(dict(word=w, kind=kind, id=int(ident), key=next(
                (k for k in TEXT_KEYS if w in str(tags.get(k, ""))), ""),
                blob=blob[:220], cls=cls,
                lat=(None if lat is None else round(float(lat), 6)),
                lon=(None if lon is None else round(float(lon), 6)),
                group="feeling"))
            WORDS_BY_KEY["way"][w] += 1
    found = True
    for w in CONTROL:
        if w in blob:
            HITS.append(dict(word=w, kind=kind, id=int(ident), key=next(
                (k for k in TEXT_KEYS if w in str(tags.get(k, ""))), ""),
                blob=blob[:220], cls=cls,
                lat=(None if lat is None else round(float(lat), 6)),
                lon=(None if lon is None else round(float(lon), 6)),
                group="control"))
            WORDS_BY_KEY["way"][w] += 1
    return found


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class Pass1(osmium.SimpleHandler):
    """รอบแรก (locations=False): เก็บการ match ทั้งหมด + จด id ของ way ที่ต้องหาพิกัด
    เหตุผลที่แบ่งสองรอบ: การสร้าง index พิกัดของ node ทั้งประเทศ (locations=True)
   แพงมากทั้งที่ way ที่ match มีเพียงไม่กี่พันเส้น — บทเรียนจาก Day 21"""
    def __init__(self):
        super().__init__()
        self.need = {}          # way id -> node ref แรกที่มี id

    def way(self, w):
        global N_WAYS
        N_WAYS += 1
        tags = w.tags
        if not tags:
            return
        hit = scan_tags(dict(tags), "way", w.id, None, None)
        if hit:
            for nr in w.nodes:
                self.need[int(w.id)] = int(nr.ref)
                break

    def node(self, n):
        global N_NODES
        N_NODES += 1
        if not n.tags:
            return
        scan_tags(dict(n.tags), "node", n.id, n.location.lat, n.location.lon)


class Pass2(osmium.SimpleHandler):
    """รอบสอง: หาพิกัดของ node ที่ way ที่ match อ้างถึง"""
    def node(self, n):
        if n.id in pending:
            done[int(n.id)] = (n.location.lat, n.location.lon)


t0 = time.time()
pending = None
done = {}
p1 = Pass1()
p1.apply_file(PBF, locations=False)
pending = set(p1.need.values())
log(f"รอบ 1 เสร็จ: way {N_WAYS:,} · node {N_NODES:,} · match {len(HITS):,} · "
    f"way ที่ต้องหาพิกัด {len(p1.need):,} เส้น ({time.time()-t0:.0f} วิ)")
p2 = Pass2()
p2.apply_file(PBF, locations=False)
log(f"รอบ 2 เสร็จ: ได้พิกัด node {len(done):,}/{len(pending):,} ({time.time()-t0:.0f} วิ)")
for h in HITS:
    if h["kind"] == "way" and h["lat"] is None:
        nid = p1.need.get(h["id"])
        if nid in done:
            h["lat"], h["lon"] = round(done[nid][0], 6), round(done[nid][1], 6)
N_NOGEO = sum(1 for h in HITS if h["lat"] is None)
log(f"match ที่ไม่มีพิกัด (way ที่หา node ไม่เจอ) {N_NOGEO:,} รายการ")



def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
print(f"สรุป: way {N_WAYS:,} · node {N_NODES:,} · hits {len(HITS):,} · ไม่มีพิกัด {N_NOGEO:,}")
json.dump(HITS, gzip.open(os.path.join(CACHE, "hits.json.gz"), "wt", encoding="utf-8"),
          ensure_ascii=False)
json.dump(dict(way=KEY_COUNT, node=KEY_COUNT_NODE),
          open(os.path.join(CACHE, "key_counts.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
json.dump(dict(ways=N_WAYS, nodes=N_NODES, hits=len(HITS), words=WORDS, control=CONTROL,
               pbf_md5="db3958a037ce717c462101b86e2f75f3",
               read_utc=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
               by_word=collections.Counter(h["word"] for h in HITS),
               by_group=collections.Counter(h["group"] for h in HITS),
               by_kind=collections.Counter(h["kind"] for h in HITS)),
          open(os.path.join(CACHE, "scan_meta.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("by_word:", collections.Counter(h["word"] for h in HITS).most_common())
print("keys(way):", KEY_COUNT.most_common(14))
print("keys(node):", KEY_COUNT_NODE.most_common(14))
