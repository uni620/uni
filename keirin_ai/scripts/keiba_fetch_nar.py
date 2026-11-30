"""地方競馬（JpnI を毎年やる4場：大井・川崎・船橋・盛岡）の過去レースを netkeiba から取り込む（個人の分析用）。

中央とは別の data/nar.sqlite に保存する（中央の分析に混ざらないように）。3秒間隔、途中から再開できる。
1) db.netkeiba.com/race/list/<日付>/ を1日ずつ見て、4場のレースIDを集める（地方は平日も開催があるので全部の日を見る）
2) db.netkeiba.com/race/<ID>/ を新しい順に取り込む
使い方: python scripts/keiba_fetch_nar.py [制限秒数] [さかのぼる最初の日 YYYYMMDD]
"""
import gzip
import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.sources.http import PoliteFetcher  # noqa: E402
from keiba.parse import NAR_VENUES, parse_race  # noqa: E402
from keiba.store import connect, save_race  # noqa: E402

limit = float(sys.argv[1]) if len(sys.argv) > 1 else 7000
start = sys.argv[2] if len(sys.argv) > 2 else "20191001"
t0 = time.time()
con = connect(str(ROOT / "data" / "nar.sqlite"))
cache = ROOT / "data" / "nar_cache"
cache.mkdir(parents=True, exist_ok=True)
f = PoliteFetcher("keiba-ai-personal/0.1", 3.0, str(ROOT / "data" / "keiba_cache_misc"))
today = date.today()


def left() -> bool:
    return time.time() - t0 < limit


def get(url: str) -> str:
    return f.get(url, use_cache=False, encoding="utf-8")


# 1) 日ごとの一覧（新しい日から）
d = today - timedelta(days=1)
end = date(int(start[:4]), int(start[4:6]), int(start[6:]))
while left() and d >= end:
    ds = d.strftime("%Y%m%d")
    if not con.execute("SELECT 1 FROM k_dates WHERE date=? AND listed=1", (ds,)).fetchone():
        ids = sorted(set(re.findall(r"/race/(\d{12})/", get(f"https://db.netkeiba.com/race/list/{ds}/"))))
        ids = [i for i in ids if i[4:6] in NAR_VENUES]
        con.executemany("INSERT OR IGNORE INTO k_race_ids (race_id, date) VALUES (?,?)", [(i, ds) for i in ids])
        con.execute("INSERT OR REPLACE INTO k_dates (date, listed) VALUES (?,1)", (ds,))
        con.commit()
    d -= timedelta(days=1)
n_ids = con.execute("SELECT COUNT(*) FROM k_race_ids").fetchone()[0]
print(f"一覧 {d + timedelta(days=1)} まで見た / レースID {n_ids} 件", flush=True)

# 2) 結果ページ（新しい順）
todo = con.execute("SELECT race_id FROM k_race_ids WHERE fetched=0 ORDER BY race_id DESC").fetchall()
n = ok = 0
for (rid,) in todo:
    if not left():
        break
    try:
        p = cache / f"{rid}.html.gz"
        if p.exists():
            html = gzip.decompress(p.read_bytes()).decode("utf-8")
        else:
            html = get(f"https://db.netkeiba.com/race/{rid}/")
            p.write_bytes(gzip.compress(html.encode("utf-8")))
        r = parse_race(html, rid)
        if not r["results"]:
            raise ValueError("結果の表が無い")
        save_race(con, r)
        con.execute("UPDATE k_race_ids SET fetched=1, error=NULL WHERE race_id=?", (rid,))
        ok += 1
    except Exception as e:  # noqa: BLE001
        con.execute("UPDATE k_race_ids SET error=? WHERE race_id=?", (str(e)[:200], rid))
    n += 1
    if n % 50 == 0:
        con.commit()
    if n % 500 == 0:
        print(f"{n}件 成功{ok} 経過{(time.time()-t0)/60:.0f}分 直近{rid}", flush=True)
con.commit()
rem = con.execute("SELECT COUNT(*) FROM k_race_ids WHERE fetched=0").fetchone()[0]
print(f"--- 終了 今回{n}件 成功{ok} 残り{rem}件 保存済み{con.execute('SELECT COUNT(*) FROM k_races').fetchone()[0]}レース", flush=True)
