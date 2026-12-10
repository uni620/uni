"""自動AI 見込み学習版（v1: オッズ / v2: オッズ＋出走表）の学び直しと確かめ。学習から全部「8分前のオッズ」の見方。

  python3 scripts/auto_pre.py train [日付]      # v1・v2 を学び直し、買い方を選び直して保存（毎朝 cloud_daily.sh から）
  python3 scripts/auto_pre.py backtest [開始日]  # 「毎週この手順で学び直していたら」の成績（2026-07-01〜）

保存先（git に入れない）: data/market_models/auto_pre_v1.pkl, auto_pre_v2.pkl
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keirin.config import load_config  # noqa: E402
from keirin.db import DB  # noqa: E402
from keirin import auto_ai, auto_ai2, auto_pre  # noqa: E402
from keirin.pipeline import features_for  # noqa: E402

FEATS = ROOT / "data" / "auto_ai_feats.pkl"
OOS = ROOT / "data" / "auto_ai2_card_oos.pkl"
OUT = {False: ROOT / "data" / "market_models" / "auto_pre_v1.pkl", True: ROOT / "data" / "market_models" / "auto_pre_v2.pkl"}
SEED = 0


def ci(b: pd.DataFrame) -> str:
    g = b.groupby("race_id").agg(s=("ret", "size"), r=("ret", "sum"))
    S, R = g.s.to_numpy(), g.r.to_numpy()
    rng = np.random.default_rng(0)
    bs = np.array([R[i].sum() / S[i].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(2000))])
    return f"{R.sum() / S.sum():.1f}%（95%幅 {np.percentile(bs, 2.5):.0f}〜{np.percentile(bs, 97.5):.0f}）"


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    today = sys.argv[2] if cmd == "train" and len(sys.argv) > 2 else date.today().isoformat()
    db = DB(str(ROOT / "data" / "keirin.sqlite"))
    feat = auto_ai.build_features(db, cache=FEATS)
    pre = auto_pre.sim_pre(feat, SEED)
    print(f"材料（8分前の見方）: {pre.race_id.nunique()}レース {pre.date.min()}〜{pre.date.max()}", flush=True)
    cf = features_for(db, load_config())
    oos = auto_ai2.card_oos(cf, "2026-03-01", today, cache=OOS)
    pre2 = auto_ai2.add_card_probs(pre, oos)
    for use_card, P in ((False, pre), (True, pre2)):
        name = "v2（出走表）" if use_card else "v1"
        if cmd == "backtest":
            start = sys.argv[2] if len(sys.argv) > 2 else "2026-07-01"
            print(f"■ {name}", flush=True)
            wf, bets = auto_pre.walk_forward(P, start, use_card)
            print(wf.to_string(index=False))
            if len(bets):
                print(f"合計 {name}: 買った週 {(wf.点数 > 0).sum()}/{len(wf)} 点数 {len(bets)} 的中 {(bets.ret > 0).sum()} 回収率 {ci(bets)}")
            bets.to_pickle(ROOT / "data" / f"auto_pre_bets_{'v2' if use_card else 'v1'}.pkl")
            continue
        st = auto_pre.train(P, today, use_card)
        if use_card:
            b = auto_ai2.card_fit(cf[cf.date < today])
            up = cf[(cf.date >= today) & cf.y_win.isna()]
            st["today_pc"] = {}
            if len(up):
                up = up.assign(pc=auto_ai2.card_predict(b, up))
                st["today_pc"] = {rid: dict(zip(g.car_no.astype(int), g.pc.astype(float))) for rid, g in up.groupby("race_id")}
        pd.to_pickle(st, OUT[use_card])
        print(f"{st['version']} 学び直し {today}: 学習 {st['n_train_races']}レース / 選んだ買い方: "
              + (" ".join(f"{k}={v}" for k, v in st["rule"].items()) if st["rule"] else "なし → 今日は買わない"))


if __name__ == "__main__":
    main()
