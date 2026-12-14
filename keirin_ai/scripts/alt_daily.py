"""記録用の2つの予想（keirin/alt_record.py）で今日のレースを予想し、本命の2車複・3連複を1点ずつ仮想購入として記録する。
戦略名: 「風よけ物理・本命（記録用）」「展開シナリオ＋本紙の印・本命（記録用）」。オッズは使わない。通信はしない。
毎朝の処理（cloud_daily.sh）で動かす。--dry は記録せず表示だけ。"""
import sys
from datetime import date, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.alt_record import predict  # noqa: E402
from keirin.config import load_config  # noqa: E402
from keirin.db import DB  # noqa: E402
from keirin.pipeline import features_for  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry" in sys.argv
day = args[0] if args else date.today().isoformat()
cfg = load_config(None)
db = DB(str(ROOT / "data" / "keirin.sqlite"))
feats = features_for(db, cfg, until_date=day)
out = predict(db.con, feats, day)
th = out.pop("_th")
print("風よけ物理の係数: 強さ %.3f / 主導権の先頭 %.3f / 番手 %.3f / 3番手以降 %.3f / 他ラインの先頭・単騎 %.3f" % tuple(th))
started = {r[0] for r in db.con.execute(
    "SELECT race_id FROM races WHERE date=? AND (has_result=1 OR (start_time IS NOT NULL AND date||' '||start_time <= ?))",
    (day, datetime.now().strftime("%Y-%m-%d %H:%M")))}
ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
n = 0
for rid, by in out.items():
    if rid in started:
        continue
    for strat, v in by.items():
        if not dry:
            db.save_method_preds(rid, strat, v["cars"], v["p"])
        for bt, combo, prob in v["bets"]:
            if dry:
                continue
            cur = db.con.execute(
                """INSERT OR IGNORE INTO bets (mode, race_id, date, strategy, bet_type, combo, stake, prob, odds,
                       odds_final, ev, decided_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                ("live", rid, day, strat, bt, combo, 100, prob, 0, 0, 0, ts))
            n += cur.rowcount
db.commit()
print(f"記録用（風よけ物理・展開シナリオ＋本紙の印）: {len(out)} レースを予想、仮想購入 {n} 点（{day}）")
