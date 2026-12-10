"""自動AI v2（競輪・出走表）: 出走表から「各選手の1着の確率」を毎週学び直し、オッズと合わせて買い方を選び直す。

v1（オッズだけ）との違い
- 出走表の材料（features.py: 位置の適性・ラインの力量差・直近の着順・3か月の成績・格・出走表の勝率やS/H/B など）で
  LightGBM が各選手の1着の確率を出す。結果のある全期間（2026-01〜）で学べるので、オッズの材料より期間が長い。
- その確率から、ハーヴィル式（1着の確率の比で2着・3着も決まると仮定）で 2車複・2車単・ワイド・3連複 の
  各目の確率を出し、v1 の材料（券種どうしのずれ）に「出走表から見た確率」と「市場との差」を足して、
  券種ごとのロジスティック回帰で当たる確率を学び直す。
- 買い方の選び直し（直近28日で一番「回収率の下側の見込み」が高いもの、届かなければ買わない）は v1 と同じ。

リーク防止
- 出走表の確率は「その週より前のレースだけで学習したモデル」で出す（週ごとに学び直し、cache に貯める）。
- features.py の材料は、もともと予想するレースより前の情報だけで作られている。
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from . import auto_ai
from .auto_ai import BTS, FLAG_COLS, _LR, apply_rule, choose_rule
from .features import CARD_FEATURES, FEATURES, POS_RECORD_FEATURES, BANK_FEATURES, SCORE_FEATURE

VERSION = "自動AI v2（出走表）"
CARD_COLS = FEATURES + POS_RECORD_FEATURES + BANK_FEATURES + CARD_FEATURES + [SCORE_FEATURE]
CAT = ["pos_type", "race_class_code"]
LGB = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 40,
       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
       "verbose": -1, "seed": 42, "num_threads": 2}
ROUNDS = 500


# ---------------------------------------------------------------- 出走表 → 1着の確率
def card_fit(cf: pd.DataFrame):
    import lightgbm as lgb
    d = cf[cf.y_win.notna()]
    return lgb.train(LGB, lgb.Dataset(d[CARD_COLS].astype(float), d.y_win, categorical_feature=CAT), ROUNDS)


def card_predict(booster, cf: pd.DataFrame) -> pd.Series:
    raw = pd.Series(booster.predict(cf[CARD_COLS].astype(float)), index=cf.index)
    return raw / raw.groupby(cf.race_id).transform("sum")


def card_oos(cf: pd.DataFrame, start: str, end: str, step_days: int = 7, cache: Path | None = None) -> pd.DataFrame:
    """start〜end を週ごとに区切り、各週を「その週より前だけで学習したモデル」で予想する（貯めて使い回す）。"""
    old = pd.read_pickle(cache) if cache is not None and Path(cache).exists() else pd.DataFrame(columns=["race_id", "car_no", "pc", "week"])
    out = [old]
    for d0 in pd.date_range(start, end, freq=f"{step_days}D"):
        d0s, d1s = d0.strftime("%Y-%m-%d"), (d0 + pd.Timedelta(days=step_days)).strftime("%Y-%m-%d")
        if d0s in set(old.week):
            continue
        wk = cf[(cf.date >= d0s) & (cf.date < d1s)]
        if wk.empty:
            continue
        b = card_fit(cf[cf.date < d0s])
        out.append(pd.DataFrame({"race_id": wk.race_id, "car_no": wk.car_no.astype(int), "pc": card_predict(b, wk), "week": d0s}))
        print(f"  出走表モデル {d0s}: 学習 {cf[cf.date < d0s].race_id.nunique()}レース → {wk.race_id.nunique()}レース予想", flush=True)
    res = pd.concat(out, ignore_index=True)
    if cache is not None:
        # まだ終わっていない週は貯めない（あとで出走表が増えるため、次回やり直す）
        done = pd.to_datetime(res.week) + pd.Timedelta(days=step_days) <= pd.Timestamp(end)
        res[done].to_pickle(cache)
    return res


# ---------------------------------------------------------------- 1着の確率 → 各目の確率（ハーヴィル式）
def harville(pc: dict[int, float]) -> dict[tuple[str, str], float]:
    cars = list(pc)
    p = np.array([pc[c] for c in cars], float)
    p = p / p.sum()
    n = len(cars)
    ex, wi, tri = {}, {}, {}
    for i, j in itertools.permutations(range(n), 2):
        pij = p[i] * p[j] / (1 - p[i])
        ex[(i, j)] = pij
        for k in range(n):
            if k in (i, j):
                continue
            pijk = pij * p[k] / (1 - p[i] - p[j])
            key = tuple(sorted((i, j, k)))
            tri[key] = tri.get(key, 0.0) + pijk
            for a, b in ((i, j), (i, k), (j, k)):
                kk = tuple(sorted((a, b)))
                wi[kk] = wi.get(kk, 0.0) + pijk
    out = {}
    for (i, j), v in ex.items():
        out[("2車単", f"{cars[i]}>{cars[j]}")] = v
        if i < j:
            out[("2車複", "-".join(map(str, sorted((cars[i], cars[j])))))] = v + ex[(j, i)]
    for (i, j), v in wi.items():
        out[("ワイド", "-".join(map(str, sorted((cars[i], cars[j])))))] = v
    for t, v in tri.items():
        out[("3連複", "-".join(map(str, sorted(cars[x] for x in t))))] = v
    return out


def add_card_probs(feat: pd.DataFrame, oos: pd.DataFrame) -> pd.DataFrame:
    """v1 の材料表に h（出走表から見た各目の確率）を足す。予想のないレースは落とす。"""
    rows = []
    for rid, g in oos.groupby("race_id"):
        for (bt, c), v in harville(dict(zip(g.car_no, g.pc))).items():
            rows.append((rid, bt, c, v))
    H = pd.DataFrame(rows, columns=["race_id", "bt", "combo", "h"])
    x = feat.merge(H, on=["race_id", "bt", "combo"], how="inner")
    return x


# ---------------------------------------------------------------- 学習（v1 の材料＋出走表の確率）
def _X(x: pd.DataFrame, bt: str) -> np.ndarray:
    base = auto_ai._X(x, bt)
    lh = np.log(x["h"].astype(float).clip(lower=1e-9))
    return np.column_stack([base, lh, lh - np.log(x["q"].astype(float).clip(lower=1e-9))])


def fit(feat: pd.DataFrame) -> dict:
    model = {}
    for bt in BTS:
        x = feat[feat.bt == bt].dropna(subset=auto_ai._cols(bt) + ["h"])
        if len(x) < 2000:
            continue
        lr = _LR().fit(_X(x, bt), (x["ret"] > 0).astype(int).values)
        model[bt] = {"mu": lr.mu, "sd": lr.sd, "w": lr.w}
    return model


def predict(feat: pd.DataFrame, model: dict) -> pd.DataFrame:
    out = []
    for bt, x in feat.groupby("bt"):
        m = model.get(bt)
        if m is None:
            continue
        x = x.dropna(subset=auto_ai._cols(bt) + ["h"]).copy()
        Z = np.column_stack([np.ones(len(x)), (_X(x, bt) - m["mu"]) / m["sd"]])
        x["pm"] = 1 / (1 + np.exp(-(Z @ m["w"])))
        x["ev"] = x["pm"] * x["odds"]
        out.append(x)
    return pd.concat(out, ignore_index=True) if out else feat.iloc[0:0]


def train(feat: pd.DataFrame, today: str, seed: int = 0) -> dict:
    st = auto_ai.train(feat, today, fit, predict, seed)
    st["version"] = VERSION
    return st


def walk_forward(feat: pd.DataFrame, start: str, step_days: int = 7, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """→ (週ごとの表, 買った目の一覧)。見込みは v1 と同じ（auto_ai.walk_forward）。"""
    bl: list = []
    wf = auto_ai.walk_forward(feat, start, step_days, bl, fit, predict, seed)
    return wf, (pd.concat(bl, ignore_index=True) if bl else pd.DataFrame())


__all__ = ["VERSION", "card_fit", "card_predict", "card_oos", "harville", "add_card_probs", "fit", "predict",
           "train", "walk_forward"]
