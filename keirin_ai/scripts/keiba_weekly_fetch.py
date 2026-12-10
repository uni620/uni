"""中央競馬の週末のレース結果だけを netkeiba から取り込む（個人の分析用。取る量を最小にした版）。

- 取る日: 指定がなければ「直近の土曜・日曜」。祝日開催は引数で日付を足す。
- 3秒以上の間隔で取る。サイトに断られた（403など）ら、続けて3回で止める（何度もつつかない）。
- 取ったページは data/keiba_cache/ に保存し、2回目からはそれを使う。
使い方: python scripts/keiba_weekly_fetch.py [YYYYMMDD ...]
"""
import gzip
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.sources.http import PoliteFetcher  # noqa: E402
from keiba.parse import list_race_ids, parse_race  # noqa: E402
from keiba.store import connect, save_race  # noqa: E402


def last_weekend(today: date) -> list[str]:
    sat = today - timedelta(days=(today.weekday() - 5) % 7)
    if sat >= today:
        sat -= timedelta(days=7)
    out = [sat, sat + timedelta(days=1)]
    return [d.strftime("%Y%m%d") for d in out if d < today]


days = sys.argv[1:] or last_weekend(date.today())
con = connect(str(ROOT / "data" / "keiba.sqlite"))
cache = ROOT / "data" / "keiba_cache"
cache.mkdir(parents=True, exist_ok=True)
f = PoliteFetcher("keiba-ai-personal/0.1", 3.0, str(ROOT / "data" / "keiba_cache_misc"))
refused = 0


def get(url: str) -> str | None:
    global refused
    try:
        html = f.get(url, use_cache=False, encoding="utf-8")
        refused = 0
        return html
    except RuntimeError as e:
        refused += 1
        print(f"  取れず: {e}", flush=True)
        if refused >= 3:
            print("サイトに続けて断られたので止めます。時間をおいてやり直してください。", flush=True)
            sys.exit(1)
        return None


for d in days:
    print(f"{d[4:6]}月{d[6:]}日のレース一覧取り込み中", flush=True)
    html = get(f"https://db.netkeiba.com/race/list/{d}/")
    if html is None:
        continue
    ids = list_race_ids(html)
    con.execute("INSERT OR IGNORE INTO k_dates (date) VALUES (?)", (d,))
    con.executemany("INSERT OR IGNORE INTO k_race_ids (race_id, date) VALUES (?,?)", [(i, d) for i in ids])
    con.execute("UPDATE k_dates SET listed=1 WHERE date=?", (d,))
    con.commit()
    print(f"  {len(ids)}レース", flush=True)

todo = con.execute("SELECT race_id FROM k_race_ids WHERE fetched=0 AND date IN (%s) ORDER BY race_id"
                   % ",".join("?" * len(days)), days).fetchall()
ok = 0
for i, (rid,) in enumerate(todo):
    if i % 12 == 0:
        print(f"レース結果取り込み中 {i}/{len(todo)}", flush=True)
    p = cache / f"{rid}.html.gz"
    if p.exists():
        html = gzip.decompress(p.read_bytes()).decode("utf-8")
    else:
        html = get(f"https://db.netkeiba.com/race/{rid}/")
        if html is None:
            continue
        p.write_bytes(gzip.compress(html.encode("utf-8")))
    try:
        dd = parse_race(html, rid)
        if not dd["results"]:
            raise ValueError("結果の表が無い")
        save_race(con, dd)
        con.execute("UPDATE k_race_ids SET fetched=1, error=NULL WHERE race_id=?", (rid,))
        ok += 1
    except Exception as e:  # noqa: BLE001
        con.execute("UPDATE k_race_ids SET error=? WHERE race_id=?", (str(e)[:200], rid))
    con.commit()
print(f"完了 {ok}/{len(todo)} レース", flush=True)
