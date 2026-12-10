"""自動AI v1（競輪）の学び直しと確かめ。

  python3 scripts/auto_ai.py train      # 今日より前の全データで学び直し、買い方を選び直して保存（毎朝 cloud_daily.sh から）
  python3 scripts/auto_ai.py backtest   # 「毎週この手順で学び直していたら」の成績（確定オッズ、2026-07-01〜）

保存先（git に入れない）: data/market_models/auto_ai_v1.pkl, data/auto_ai_feats.pkl
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.db import DB  # noqa: E402
from keirin import auto_ai  # noqa: E402

CACHE = ROOT / "data" / "auto_ai_feats.pkl"
OUT = ROOT / "data" / "market_models" / "auto_ai_v1.pkl"


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    db = DB(str(ROOT / "data" / "keirin.sqlite"))
    feat = auto_ai.build_features(db, cache=CACHE)
    print(f"材料: {feat.race_id.nunique()}レース {len(feat)}組 {feat.date.min()}〜{feat.date.max()}", flush=True)
    if cmd == "backtest":
        start = sys.argv[2] if len(sys.argv) > 2 else "2026-07-01"
        bl: list = []
        wf = auto_ai.walk_forward(feat, start, bets_out=bl)
        if bl:
            pd.concat(bl, ignore_index=True).to_pickle(ROOT / "data" / "auto_ai_bets.pkl")
        print(wf.to_string(index=False))
        b = wf[wf.点数 > 0]
        if len(b):
            print(f"\n合計: 買った週 {len(b)}/{len(wf)} 点数 {b.点数.sum()} 的中 {int(b.的中.sum())} "
                  f"回収率 {b.払戻.sum() / (100 * b.点数.sum()) * 100:.1f}%")
        wf.to_pickle(ROOT / "data" / "auto_ai_walkforward.pkl")
        return
    today = sys.argv[2] if len(sys.argv) > 2 else date.today().isoformat()
    st = auto_ai.train(feat, today)
    pd.to_pickle(st, OUT)
    print(f"{auto_ai.VERSION} 学び直し {today}: 学習 {st['n_train_races']}レース")
    if st["rule"] is None:
        print("  直近28日で基準（回収率の下側の見込み100%以上）に届く買い方なし → 今日は買わない")
    else:
        print("  選んだ買い方: " + " ".join(f"{k}={v}" for k, v in st["rule"].items()))
    if len(st["val_table"]):
        print("  直近28日の上位:\n" + st["val_table"].head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
