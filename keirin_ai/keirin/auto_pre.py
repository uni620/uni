"""自動AI 見込み学習版（v1・v2 共通）: モデル自体を「発走8分前のオッズ」で学ぶ。

これまで（auto_ai / auto_ai2）は確定オッズで学び、本番は8分前のオッズに決まった倍率（0.82 など）を掛けていた。
この版は、学習・買い方の選び直し・過去の確認のすべてを「8分前に見えていたはずのオッズ」で行う。
1. 8分前のオッズを作る: 確定オッズに、実測の 確定/8分前 の比（data/auto_ai_pre_noise.pkl、券種・オッズ帯ごと）を
   ランダムに当てる。券種どうしのずれの材料（q など）も、その8分前のオッズから計算し直す。
2. 2つのモデルを券種ごとに学ぶ（材料はすべて8分前のもの）:
   - 当たる確率（ロジスティック回帰）
   - 当たったときの払戻 ÷ 8分前のオッズ（線形回帰。= そのオッズがどれだけ下がるか／上がるかの見込みを材料から学ぶ）
   期待値 = 当たる確率 × 8分前のオッズ × 見込みの比。決まった倍率は使わない。
3. 買い方の選び直し・「買わない」の判断は v1 と同じ（直近28日で回収率の下側の見込みが一番高いもの）。

正直な限界: 8分前のオッズは実測（151レース）の動きからランダムに作ったもの。締切直前のお金が結果を知っている
（情報を持った）お金だという効果は入らないので、現実はこれより悪い可能性がある。本番の記録で確かめる。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import auto_ai
from .auto_ai import BTS, FLAG_COLS, _LR, apply_rule, choose_rule

VERSION = "自動AI 見込み学習版"


# ---------------------------------------------------------------- オッズ → 券種どうしのずれの材料（まとめて計算）
def _parse(x: pd.DataFrame) -> pd.DataFrame:
    s = x["combo"].str.replace(">", "-", regex=False).str.split("-", expand=True)
    x = x.assign(_a=s[0].astype(int), _b=s[1].astype(int), _c=pd.to_numeric(s[2], errors="coerce") if 2 in s else np.nan)
    x["_p1"] = np.minimum(x._a, x._b)
    x["_p2"] = np.maximum(x._a, x._b)
    return x


def market_feats(x: pd.DataFrame) -> pd.DataFrame:
    """x: race_id, bt, combo, odds（＋ほかの列はそのまま）→ market_model.market_table と同じ材料の列を作り直す。"""
    drop = ["q", "q_ex", "q_tr", "q_qu", "q_wi", "share", "s_wi", "s_qu", "s_ex", "w3"]
    x = _parse(x.drop(columns=[c for c in drop if c in x]).reset_index(drop=True))
    inv = 1.0 / x["odds"]
    x["q"] = inv / inv.groupby([x.race_id, x.bt]).transform("sum")
    ex = x[x.bt == "2車単"]
    q_ex = ex.groupby(["race_id", "_p1", "_p2"]).q.sum().rename("q_ex")
    pw = ex.groupby(["race_id", "_a"]).q.sum()
    tr = x[x.bt == "3連複"]
    t = pd.concat([pd.DataFrame({"race_id": tr.race_id, "_p1": np.minimum(u, v), "_p2": np.maximum(u, v), "q": tr.q})
                   for u, v in ((tr._a, tr._b), (tr._a, tr._c), (tr._b, tr._c))])
    t["_p1"] = t._p1.astype(int)
    t["_p2"] = t._p2.astype(int)
    q_tr = t.groupby(["race_id", "_p1", "_p2"]).q.sum().rename("q_tr")
    q_qu = x[x.bt == "2車複"].groupby(["race_id", "_p1", "_p2"]).q.sum().rename("q_qu")
    q_wi = x[x.bt == "ワイド"].groupby(["race_id", "_p1", "_p2"]).q.sum().rename("q_wi")
    pair = pd.concat([q_ex, q_tr, q_qu, q_wi], axis=1)
    two = x.bt != "3連複"
    k = pd.MultiIndex.from_arrays([x.race_id, x._p1, x._p2])
    for c in pair.columns:
        x[c] = np.where(two, pair[c].reindex(k).to_numpy(), np.nan)
    # 2車単の share = q / (q + 裏の q)
    exq = ex.set_index(["race_id", "_a", "_b"]).q
    rev = exq.reindex(pd.MultiIndex.from_arrays([x.race_id, x._b, x._a])).to_numpy()
    x["share"] = np.where(x.bt == "2車単", x.q / (x.q + rev), np.nan)
    # 3連複: 3つのペアの合計と、3人の1着の確率（2車単から）の積
    three = ~two
    c3 = x._c.fillna(0).astype(int)
    for col, src in (("s_wi", q_wi), ("s_qu", q_qu), ("s_ex", q_ex)):
        tot = 0.0
        for u, v in ((x._a, x._b), (x._a, c3), (x._b, c3)):
            tot = tot + src.reindex(pd.MultiIndex.from_arrays([x.race_id, np.minimum(u, v), np.maximum(u, v)])).to_numpy()
        x[col] = np.where(three, tot, np.nan)
    w = 1.0
    for u in (x._a, x._b, c3):
        w = w * pw.reindex(pd.MultiIndex.from_arrays([x.race_id, u])).to_numpy()
    x["w3"] = np.where(three, w, np.nan)
    return x.drop(columns=["_a", "_b", "_c", "_p1", "_p2"])


def sim_pre(feat: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """確定オッズの材料表 → 8分前に見えていたはずのオッズと、それで計算し直した材料の表（払戻 ret は実際のまま）。"""
    x = auto_ai.pre_view(feat, np.random.default_rng(seed))
    return market_feats(x)


# ---------------------------------------------------------------- 学習
def _X(x: pd.DataFrame, bt: str, use_card: bool) -> np.ndarray:
    base = auto_ai._X(x, bt)
    if not use_card:
        return base
    lh = np.log(x["h"].astype(float).clip(lower=1e-9))
    return np.column_stack([base, lh, lh - np.log(x["q"].astype(float).clip(lower=1e-9))])


def _need(bt: str, use_card: bool) -> list[str]:
    return auto_ai._cols(bt) + (["h"] if use_card else [])


def make(use_card: bool):
    """→ (fit, predict)。use_card=True が v2（出走表の確率 h を足す）。"""

    def fit(feat: pd.DataFrame) -> dict:
        model = {}
        for bt in BTS:
            x = feat[feat.bt == bt].dropna(subset=_need(bt, use_card))
            if len(x) < 2000:
                continue
            X = _X(x, bt, use_card)
            y = (x["ret"] > 0).to_numpy()
            lr = _LR().fit(X, y.astype(int))
            # 当たったときの 払戻/8分前のオッズ を材料から見込む（リッジ回帰）
            Z = np.column_stack([np.ones(y.sum()), (X[y] - lr.mu) / lr.sd])
            r = (x["ret"].to_numpy()[y] / 100.0) / x["odds"].to_numpy()[y]
            r = np.clip(r, 0.2, 3.0)
            A = Z.T @ Z + 1.0 * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
            beta = np.linalg.solve(A, Z.T @ r)
            model[bt] = {"mu": lr.mu, "sd": lr.sd, "w": lr.w, "beta": beta, "r_mean": float(r.mean())}
        return model

    def predict(feat: pd.DataFrame, model: dict) -> pd.DataFrame:
        out = []
        for bt, x in feat.groupby("bt"):
            m = model.get(bt)
            if m is None:
                continue
            x = x.dropna(subset=_need(bt, use_card)).copy()
            if x.empty:
                continue
            Z = np.column_stack([np.ones(len(x)), (_X(x, bt, use_card) - m["mu"]) / m["sd"]])
            x["pm"] = 1 / (1 + np.exp(-(Z @ m["w"])))
            x["ratio"] = np.clip(Z @ m["beta"], 0.2, 3.0)
            x["ev"] = x["pm"] * x["odds"] * x["ratio"]
            out.append(x)
        return pd.concat(out, ignore_index=True) if out else feat.iloc[0:0]

    return fit, predict


# ---------------------------------------------------------------- 毎日の学び直し / 過去で確かめる
def train(pre: pd.DataFrame, today: str, use_card: bool) -> dict:
    """pre は sim_pre() の表（8分前の見方）。28日前までで学習→直近28日で買い方を選ぶ→全部で学び直す。"""
    fit, predict = make(use_card)
    pre = pre[pre.date < today]
    cut = (pd.Timestamp(today) - pd.Timedelta(days=auto_ai.VAL_DAYS)).strftime("%Y-%m-%d")
    rule, R = choose_rule(predict(pre[pre.date >= cut], fit(pre[pre.date < cut])))
    return {"version": VERSION + (" v2（出走表）" if use_card else " v1"), "trained_at": today, "model": fit(pre),
            "rule": rule, "use_card": use_card, "val_table": R.head(20), "n_train_races": int(pre.race_id.nunique())}


def walk_forward(pre: pd.DataFrame, start: str, use_card: bool, step_days: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, predict = make(use_card)
    out, bets = [], []
    for d0 in pd.date_range(start, pre.date.max(), freq=f"{step_days}D"):
        d0s, d1s = d0.strftime("%Y-%m-%d"), (d0 + pd.Timedelta(days=step_days)).strftime("%Y-%m-%d")
        st = train(pre, d0s, use_card)
        wk = pre[(pre.date >= d0s) & (pre.date < d1s)]
        if st["rule"] is None or wk.empty:
            out.append({"週": d0s, "買い方": "買わない", "点数": 0, "払戻": 0, "的中": 0})
            continue
        b = apply_rule(predict(wk, st["model"]), st["rule"])
        bets.append(b.assign(週=d0s))
        out.append({"週": d0s, "買い方": " ".join(f"{k}={v}" for k, v in st["rule"].items()),
                    "点数": len(b), "払戻": int(b.ret.sum()), "的中": int((b.ret > 0).sum())})
        print(f"  {d0s} {out[-1]['買い方']} 点数{len(b)} 回収{b.ret.sum() / max(1, 100 * len(b)):.2f}", flush=True)
    return pd.DataFrame(out), (pd.concat(bets, ignore_index=True) if bets else pd.DataFrame())


__all__ = ["VERSION", "market_feats", "sim_pre", "make", "train", "walk_forward"]
