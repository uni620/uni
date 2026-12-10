"""自動AI v2（競輪・出走表）の学び直しと確かめ。

  python3 scripts/auto_ai2.py train      # 出走表モデルとオッズの合わせ方を学び直し、買い方を選び直して保存
  python3 scripts/auto_ai2.py backtest   # 「毎週この手順で学び直していたら」の成績（確定オッズ、2026-07-01〜）

保存先（git に入れない）: data/market_models/auto_ai_v2.pkl, data/auto_ai2_card_oos.pkl, data/auto_ai_feats.pkl
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.config import load_config  # noqa: E402
from keirin.db import DB  # noqa: E402
from keirin import auto_ai, auto_ai2  # noqa: E402
from keirin.pipeline import features_for  # noqa: E402

FEATS = ROOT / "data" / "auto_ai_feats.pkl"
OOS = ROOT / "data" / "auto_ai2_card_oos.pkl"
OUT = ROOT / "data" / "market_models" / "auto_ai_v2.pkl"
CARD_START = "2026-03-01"     # 出走表モデルの最初の予想週（それより前は学習だけに使う）


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    today = sys.argv[2] if cmd == "train" and len(sys.argv) > 2 else date.today().isoformat()
    db = DB(str(ROOT / "data" / "keirin.sqlite"))
    cf = features_for(db, load_config())
    print(f"出走表の材料: {cf.race_id.nunique()}レース {cf.date.min()}〜{cf.date.max()}", flush=True)
    oos = auto_ai2.card_oos(cf, CARD_START, today, cache=OOS)
    feat = auto_ai.build_features(db, cache=FEATS)
    feat = auto_ai2.add_card_probs(feat, oos)
    print(f"オッズの材料（出走表の確率つき）: {feat.race_id.nunique()}レース {feat.date.min()}〜{feat.date.max()}", flush=True)
    if cmd == "backtest":
        start = sys.argv[2] if len(sys.argv) > 2 else "2026-07-01"
        wf, bets = auto_ai2.walk_forward(feat, start)
        print(wf.to_string(index=False))
        b = wf[wf.点数 > 0]
        if len(b):
            print(f"\n合計: 買った週 {len(b)}/{len(wf)} 点数 {b.点数.sum()} 的中 {int(b.的中.sum())} "
                  f"回収率 {b.払戻.sum() / (100 * b.点数.sum()) * 100:.1f}%")
        wf.to_pickle(ROOT / "data" / "auto_ai2_walkforward.pkl")
        bets.to_pickle(ROOT / "data" / "auto_ai2_bets.pkl")
        return
    st = auto_ai2.train(feat, today)
    # 今日〜これからのレース（結果がまだ無いもの）の1着の確率を、結果のある全データで学んだ出走表モデルで出しておく
    # （scripts/odds_watch.py が締切8分前にこれを使う）
    b = auto_ai2.card_fit(cf[cf.date < today])
    up = cf[(cf.date >= today) & cf.y_win.isna()]
    st["today_pc"] = {}
    if len(up):
        up = up.assign(pc=auto_ai2.card_predict(b, up))
        st["today_pc"] = {rid: dict(zip(g.car_no.astype(int), g.pc.astype(float))) for rid, g in up.groupby("race_id")}
    pd.to_pickle(st, OUT)
    print(f"  出走表の確率: これからの {len(st['today_pc'])} レース分")
    print(f"{auto_ai2.VERSION} 学び直し {today}: 学習 {st['n_train_races']}レース")
    print("  選んだ買い方: " + (" ".join(f"{k}={v}" for k, v in st["rule"].items()) if st["rule"] else "なし → 今日は買わない"))


if __name__ == "__main__":
    main()
