"""記録用の2つの予想（2026-12-11 追加。お金の判断には使わず、本番で成績を貯めるだけ）。

1) 風よけ物理・本命（記録用）
   強さ = 過去10走の上り（レース内の相対）から「位置×主導権」で速く見えた分を引いた平均（大きいほど強い）。
   点数 = b·強さ + 位置の損得（主導権ラインの先頭/番手/3番手以降、他ラインの先頭・単騎）。
   主導権（Bを取るライン）の確率で全展開を混ぜる。競走得点・人気・オッズは使わない。
   検証: 8〜12月で当てはめ→2〜7月の本命3連複 87.6%（基準 75.4%）、逆向き 90.3%。100%は超えていない。
2) 展開シナリオ＋本紙の印・本命（記録用）
   段階1=主導権の確率、段階2=「その展開のときの1着確率」（LightGBM の特徴＋展開＋本紙の印）、全展開で混ぜる。
   検証（2〜12月）: 2車複の当たり方 −29.8‰（基準より良い）、本命3連複 82.2%・本命2車複 79.6%。100%は超えていない。
どちらも 2・3着はライン連動（line_combos.DEFAULT_PARAMS）で決め、2車複・3連複の一番確率の高い1点を買う。
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import tenkai
from .features import CATEGORICAL, FEATURES, SCORE_FEATURE
from .line_combos import DEFAULT_PARAMS, ordered_probs, relation_features
from .model import LGB_PARAMS

PHYS_NAME = "風よけ物理・本命（記録用）"
V2_NAME = "展開シナリオ＋本紙の印・本命（記録用）"
FE = FEATURES + [SCORE_FEATURE]
CAT = [c for c in CATEGORICAL if c in FE]
MK = ["h◎", "h○", "h▲", "h△", "h×"]
SCN = ["led", "led_head", "led_banme", "led_3p", "led_size", "lead_p_own"]


def _lk(df: pd.DataFrame) -> pd.Series:
    lk = df.race_id + "_" + df.line_id.fillna(-df.car_no).astype(int).astype(str)
    return lk.where(df.line_size.fillna(1) > 1, df.race_id + "_s" + df.car_no.astype(int).astype(str))


def _pB(T: pd.DataFrame, today: str, end: str) -> pd.Series:
    """主導権の確率。過去は前後半で交互に学習（自分の答えを見ない）、今日は全過去で学習。"""
    import lightgbm as lgb
    hist = T[(T.date < today) & T.clean].sort_values("date")
    out = pd.Series(np.nan, index=T.index)
    half = hist.date < hist.date.iloc[len(hist) // 2]
    for a, b in ((half, ~half), (~half, half)):
        m = lgb.train(tenkai.P, lgb.Dataset(hist.loc[a, tenkai.A], hist.loc[a, "gotB"]), 300)
        out[hist.index[b]] = m.predict(hist.loc[b, tenkai.A])
    m = lgb.train(tenkai.P, lgb.Dataset(hist[tenkai.A], hist.gotB), 300)
    td = T.index[(T.date >= today) & (T.date <= end)]
    out[td] = m.predict(T.loc[td, tenkai.A])
    return out / out.groupby(T.race_id).transform("sum")


def _strength(con, today: str, end: str) -> pd.DataFrame:
    """選手ごとの強さ（今日より前のレースだけ）。過去レースは「そのレースより前」の値、今日は最新の値。"""
    ri = pd.read_sql("SELECT race_id, car_no, agari, sb FROM result_info", con)
    ri["agari"] = pd.to_numeric(ri.agari, errors="coerce")
    e = pd.read_sql("""SELECT e.race_id, e.car_no, e.rider_id, e.line_id, e.line_pos, e.line_size, r.date
                       FROM entries e JOIN races r USING(race_id) WHERE r.date <= ?""", con, params=(end,))
    e = e.merge(ri, on=["race_id", "car_no"], how="left")
    e["lk"] = _lk(e)
    e["led"] = e.sb.astype(str).str.contains("B").groupby(e.lk).transform("any")
    ps, sz = e.line_pos.fillna(1), e.line_size.fillna(1)
    pc = np.select([sz <= 1, ps == 1, ps == 2], ["単騎", "先頭", "番手"], "3番手+")
    e["grp"] = pd.Series(pc, index=e.index) + np.where(e.led, "・主導権", "・他")
    ok = e.agari.between(9, 15) & (e.date < end)
    e["rel"] = np.where(ok, e.agari - e[ok].groupby("race_id").agari.transform("median").reindex(e.index), np.nan)
    gm = e[ok & (e.date < today)].groupby("grp").rel.mean()
    e["rel_adj"] = e.rel - e.grp.map(gm)
    e = e.sort_values(["date", "race_id"])
    # 走ごとに直近10走（3走以上）の平均 → 「前の開催日まで」の値を使う（同じ日の別レースの結果は使わない）
    r = e[e.rel_adj.notna()][["rider_id", "date", "rel_adj"]].copy()
    r["roll"] = r.groupby("rider_id").rel_adj.transform(lambda s: s.rolling(10, min_periods=3).mean())
    day = r.groupby(["rider_id", "date"]).roll.last().dropna().rename("pre").reset_index()
    day["dt"] = pd.to_datetime(day.date)
    e["dt"] = pd.to_datetime(e.date)
    # その日より前（同じ日は含めない）の最新の値
    e = pd.merge_asof(e.sort_values("dt"), day[["rider_id", "dt", "pre"]].sort_values("dt"), on="dt",
                      by="rider_id", allow_exact_matches=False)
    e["strength"] = -e.pre
    return e[["race_id", "car_no", "strength"]]


def _prep(g: pd.DataFrame) -> dict:
    g = g.sort_values("car_no")
    pos, sz = g.line_pos.fillna(1).to_numpy(), g.line_size.fillna(1).to_numpy()
    Ls, inv = np.unique(g.lk.to_numpy(), return_inverse=True)
    w = np.bincount(inv, weights=g.pB.fillna(0).to_numpy() + 1e-9); w = w / w.sum()
    led = inv[None, :] == np.arange(len(Ls))[:, None]
    X = np.stack([led & (pos == 1) & (sz >= 2), led & (pos == 2) & (sz >= 2), led & (pos >= 3),
                  ~led & ((pos == 1) | (sz <= 1))], -1).astype(float)
    fin = pd.to_numeric(g.finish, errors="coerce").to_numpy()
    return dict(s=g.strength.to_numpy(), X=X, w=w, win=int(np.argmax(fin == 1)) if (fin == 1).sum() == 1 else -1)


def _phys_p(r: dict, th: np.ndarray) -> np.ndarray:
    u = th[0] * r["s"][None, :] + r["X"] @ th[1:]
    q = np.exp(u - u.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    return r["w"] @ q


def _picks(O: np.ndarray, cars: list[int]) -> tuple[tuple[str, float], tuple[str, float]]:
    n = len(cars); Q = O.sum(2); Q = Q + Q.T
    iu = np.triu_indices(n, 1); k = int(np.argmax(Q[iu]))
    q = ("-".join(map(str, sorted([cars[iu[0][k]], cars[iu[1][k]]]))), float(Q[iu][k]))
    T = sum(O.transpose(p) for p in permutations(range(3)))
    best, bt = -1.0, (0, 1, 2)
    for x in range(n):
        for y in range(x + 1, n):
            for z in range(y + 1, n):
                if T[x, y, z] > best:
                    best, bt = float(T[x, y, z]), (x, y, z)
    return q, ("-".join(str(v) for v in sorted(cars[v] for v in bt)), best)


def predict(con, feats: pd.DataFrame, today: str, fit_races: int = 3000, end: str | None = None,
            full: bool = False) -> dict[str, dict[str, list]]:
    """→ {race_id: {戦略名: {bets: [(券種, 買い目, 確率), ...], cars, p}}}。feats は pipeline.features_for の出力。
    end を渡すと today〜end の全日を予想する（学習は today より前だけ。過去の検証用）。full=True で着順確率の表 O も返す。"""
    end = end or today
    import lightgbm as lgb
    T = tenkai.features(pd.read_sql(tenkai.QUERY, con))
    T = T[T.date <= end].copy()
    T["car_no"] = T.car_no.astype(int)
    T["gotB"] = T.sb.astype(str).str.contains("B").astype(float)
    T["clean"] = (T.groupby("race_id").gotB.transform("sum") == 1) & (T.scratched.fillna(0) != 1)
    T["pB"] = _pB(T, today, end)
    d = feats[~feats.race_class.astype(str).str.contains("ガールズ")].copy()
    d["car_no"] = d.car_no.astype(int)
    d = d.merge(T[["race_id", "car_no", "pB", "gotB", "clean"]], on=["race_id", "car_no"], how="left")
    d["lk"] = _lk(d)
    d = d.merge(_strength(con, today, end), on=["race_id", "car_no"], how="left")
    d["strength"] = d.strength.fillna(d.groupby("race_id").strength.transform("mean")).fillna(0)
    ei = pd.read_sql("SELECT race_id, car_no, honshi FROM entry_info", con)
    d = d.merge(ei, on=["race_id", "car_no"], how="left")
    for m in MK:
        d[m] = (d.honshi == m[1]).astype(float)
    d["h_any"] = d.groupby("race_id").honshi.transform(lambda s: s.notna().any()).astype(float)
    today_d = d[(d.date >= today) & (d.date <= end) & (d.scratched.fillna(0) != 1)]
    hist = d[(d.date < today) & d.clean.fillna(False).astype(bool) & d.y_win.notna()].copy()

    # --- 風よけ物理: 直近 fit_races レースで係数を当てはめ ---
    ids = hist.sort_values("date").race_id.unique()[-fit_races:]
    fit = [r for r in (_prep(g) for _, g in hist[hist.race_id.isin(ids)].groupby("race_id")) if r["win"] >= 0]
    nll = lambda th: -np.mean([np.log(max(_phys_p(r, th)[r["win"]], 1e-12)) for r in fit])  # noqa: E731
    th = minimize(nll, np.zeros(5), method="L-BFGS-B").x

    # --- 展開シナリオ＋本紙の印: 段階2（実際に主導権を取ったラインで学習） ---
    hist["led"] = (hist.lk == hist.race_id.map(hist[hist.gotB == 1].drop_duplicates("race_id").set_index("race_id").lk)).astype(float)
    cols = FE + SCN + MK + ["h_any"]

    def scen(x: pd.DataFrame) -> pd.DataFrame:
        sz, ps = x.line_size.fillna(1), x.line_pos.fillna(1)
        x["led_head"] = x.led * (ps == 1); x["led_banme"] = x.led * (ps == 2)
        x["led_3p"] = x.led * (ps >= 3); x["led_size"] = x.led * sz
        return x
    hist = scen(hist)
    hist["lead_p_own"] = hist.groupby("lk").pB.transform("sum")
    m2 = lgb.train(LGB_PARAMS, lgb.Dataset(hist[cols].astype(float), hist.y_win, categorical_feature=CAT), 600)
    L = today_d.groupby(["race_id", "lk"]).pB.sum().rename("w").reset_index()
    X = scen(today_d.merge(L.rename(columns={"lk": "scn"}), on="race_id").assign(
        led=lambda x: (x.lk == x.scn).astype(float)))
    X["lead_p_own"] = X.groupby(["race_id", "scn", "lk"]).pB.transform("sum")
    q = pd.Series(m2.predict(X[cols].astype(float)), index=X.index)
    X["q"] = q / q.groupby([X.race_id, X.scn]).transform("sum")
    XG = {k: g for k, g in X.groupby("race_id")}

    out: dict[str, dict[str, list]] = {}
    for rid, g in today_d.groupby("race_id"):
        g = g.sort_values("car_no")
        if len(g) < 3 or rid not in XG:
            continue
        cars = g.car_no.astype(int).tolist()
        lines = {int(r.car_no): (r.line_id, r.line_pos, r.line_size) for r in g.itertuples() if pd.notna(r.line_id)}
        rel, own = relation_features(cars, lines)
        res = {}
        p = _phys_p(_prep(g), th)
        res[PHYS_NAME] = (ordered_probs(p, rel, own, DEFAULT_PARAMS), p)
        Om, pm = 0, 0
        for _, s in XG[rid].groupby("scn"):
            s = s.sort_values("car_no")
            Om = Om + s.w.iloc[0] * ordered_probs(s.q.to_numpy(), rel, own, DEFAULT_PARAMS)
            pm = pm + s.w.iloc[0] * s.q.to_numpy()
        res[V2_NAME] = (Om, pm)
        out[rid] = {}
        for name, (O, p) in res.items():
            (qc, qp), (tc, tp) = _picks(O / O.sum(), cars)
            out[rid][name] = dict(bets=[("2車複", qc, qp), ("3連複", tc, tp)], cars=cars, p=list(np.asarray(p) / np.sum(p)))
            if full:
                out[rid][name]["O"] = O / O.sum()
    out["_th"] = th  # type: ignore[assignment]
    return out
