"""自動AI v1（競輪）: 毎日データが増えるたびに、自分で学び直し、自分で「買い方」を選び直す。

やること
1. 材料: 4券種（2車複・ワイド・2車単・3連複）の確定オッズから作る「券種どうしのずれ」（keirin/market_model.py と同じ）
   ＋ラインの形（同じラインか、先頭→番手か、3人とも別ラインか、頭が追込・単騎か）＋レースの種類。
2. 学習: 券種ごとのロジスティック回帰で「その目が当たる確率」を出す（オッズそのものも材料に入れる）。
3. 買い方の選び直し: 直近28日（学習に使っていない期間）で、券種・期待値の下限・オッズの上限・買う目の数・
   レースの種類の組み合わせを全部試し、「回収率の下側の見込み（平均−1標準誤差）」が一番高いものを選ぶ。
   どれも基準（下側の見込み ≥ MIN_LOWER）に届かなければ「買わない」を選ぶ。
4. 選んだ買い方は、全期間で学び直したモデルと一緒に data/market_models/auto_ai_v1.pkl に保存する。
   本番（scripts/odds_watch.py）は発走8分前のオッズでこれを使い、仮想購入だけを記録する（お金は使わない）。

注意（正直な限界）
- 回収率100%超えは約束できない。選び直しは「過去28日で良かった買い方」を使うので、たまたま良かった買い方を
  選んでしまう危険がある。walk_forward() で「毎週この手順を実際にやっていたら」の成績を必ず確かめる。
- 学習は確定オッズ、本番は8分前のオッズ。差は DRIFT（odds_watch と同じ値）で見込む。
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .market_model import BTS, market_table

VERSION = "自動AI v1"
VAL_DAYS = 28
MIN_LOWER = 1.00          # 選ぶ条件: 検証期間の回収率の下側の見込み（平均−1標準誤差）がこれ以上
MIN_BETS = 120            # 検証期間でこれより少ない買い方は選ばない（偶然を避ける）
DRIFT = {"2車複": 0.79, "2車単": 0.79, "3連複": 0.79, "ワイド": 0.68}   # 8分前→確定のオッズの下がり方

# 8分前→確定のオッズの下がり方の見込み（自動AIが選ぶ目。2026-12-07 測定: 11/20〜23 の161レースで、
# 8分前の期待値1.0以上だったワイド5倍以下 95目の中央値 0.82。ほかの券種は ver1c と同じ 0.79 を仮に使う）
AUTO_DRIFT = {"2車複": 0.79, "2車単": 0.79, "3連複": 0.79, "ワイド": 0.82}
# 過去の確認で「8分前のオッズ」を作るための、確定/8分前 の実測（data/auto_ai_pre_noise.pkl: 券種・確定オッズ帯ごと）
NOISE_FILE = Path(__file__).resolve().parents[1] / "data" / "auto_ai_pre_noise.pkl"
NOISE_BANDS = [0, 3, 5, 10, 20, 50, 1e9]

FLAG_COLS = ["same_line", "lead_2nd", "head_oikomi", "head_tanki", "tri_all_diff", "tri_one_line",
             "cls_A", "cls_chal", "cls_S", "big"]


# ---------------------------------------------------------------- 材料
def _line_info(ent: pd.DataFrame) -> dict[int, tuple]:
    return {int(r.car_no): (r.line_id, r.line_pos, r.line_size, r.style) for r in ent.itertuples()}


def race_rows(odds_by_type: dict, ent: pd.DataFrame, race_class: str, grade: str) -> pd.DataFrame | None:
    """1レース分の全組み合わせの材料。odds_by_type は {券種: {combo: odds}}。"""
    n = int((ent["scratched"].fillna(0) == 0).sum())
    tab = market_table(odds_by_type, n)
    if tab is None or tab.empty:
        return None
    li = _line_info(ent)
    rc = str(race_class or "")
    g = str(grade or "")
    out = []
    for r in tab.itertuples(index=False):
        d = r._asdict()
        cars = [int(x) for x in str(r.combo).replace(">", "-").split("-")]
        L = [li.get(c, (None, None, None, None)) for c in cars]
        f = dict.fromkeys(FLAG_COLS, 0.0)
        if len(cars) == 2:
            a, b = L
            same = a[0] is not None and a[0] == b[0] and (a[2] or 1) > 1
            f["same_line"] = float(same)
            if r.bt == "2車単":
                f["lead_2nd"] = float(same and a[1] == 1 and b[1] == 2)
                f["head_oikomi"] = float(a[3] == "追")
                f["head_tanki"] = float((a[2] or 0) == 1)
        else:
            ids = [x[0] for x in L if x[0] is not None]
            f["tri_all_diff"] = float(len(ids) == 3 and len(set(ids)) == 3)
            f["tri_one_line"] = float(len(ids) == 3 and len(set(ids)) == 1)
        f["cls_A"] = float(rc == "A級")
        f["cls_chal"] = float("チャレンジ" in rc)
        f["cls_S"] = float(rc == "S級")
        f["big"] = float(g in ("G1", "G2", "G3", "GP"))
        d.update(f)
        out.append(d)
    return pd.DataFrame(out)


def build_features(db, since: str = "2026-05-01", cache: Path | None = None) -> pd.DataFrame:
    """確定オッズがそろい、結果が出ているレースの材料表（キャッシュがあれば新しいレースだけ足す）。"""
    old = pd.read_pickle(cache) if cache is not None and Path(cache).exists() else None
    done = set(old.race_id) if old is not None else set()
    races = db.df("""SELECT race_id, date, race_class, grade FROM races
                     WHERE has_result=1 AND date>=? ORDER BY date""", (since,))
    races = races[~races.race_id.isin(done)]
    pay = db.df("SELECT race_id, bet_type AS bt, combo, payout FROM payouts")
    pay = pay.groupby(["race_id", "bt", "combo"]).payout.sum()
    rows = []
    for r in races.itertuples(index=False):
        if r.race_class and "ガールズ" in str(r.race_class):
            continue
        ent = db.df("SELECT car_no, line_id, line_pos, line_size, style, scratched FROM entries WHERE race_id=?", (r.race_id,))
        if ent.empty or (ent["scratched"].fillna(0) == 1).any():
            continue
        odds = {}
        for bt in BTS:
            o = db.con.execute("""SELECT combo, odds FROM odds WHERE race_id=? AND bet_type=? AND is_final=1
                                  AND fetched_at=(SELECT MAX(fetched_at) FROM odds WHERE race_id=? AND bet_type=? AND is_final=1)""",
                               (r.race_id, bt, r.race_id, bt)).fetchall()
            odds[bt] = {c: v for c, v in o}
        x = race_rows(odds, ent, r.race_class, r.grade)
        if x is None:
            continue
        x["race_id"] = r.race_id
        x["date"] = r.date
        x["ret"] = [pay.get((r.race_id, bt, c), 0) for bt, c in zip(x.bt, x.combo)]
        rows.append(x)
    new = pd.concat(rows, ignore_index=True) if rows else None
    allx = pd.concat([d for d in (old, new) if d is not None], ignore_index=True) if (old is not None or new is not None) else pd.DataFrame()
    if cache is not None and new is not None:
        allx.to_pickle(cache)
    return allx


# ---------------------------------------------------------------- 学習
class _LR:
    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])

        def f(w):
            p = 1 / (1 + np.exp(-(Z @ w)))
            loss = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).sum() + 0.5 / self.C * (w[1:] ** 2).sum()
            g = Z.T @ (p - y)
            g[1:] += w[1:] / self.C
            return loss, g
        self.w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, X):
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        return 1 / (1 + np.exp(-(Z @ self.w)))


def _cols(bt: str) -> list[str]:
    if bt == "3連複":
        return ["q", "s_wi", "s_qu", "s_ex", "w3"]
    c = ["q", "q_ex", "q_tr", "q_qu", "q_wi"]
    return c + ["share"] if bt == "2車単" else c


def _X(x: pd.DataFrame, bt: str) -> np.ndarray:
    logs = [np.log(x[c].astype(float).clip(lower=1e-9)) for c in _cols(bt)]
    return np.column_stack(logs + [np.log(x["odds"].astype(float)), x["nine"].astype(float)]
                           + [x[c].astype(float) for c in FLAG_COLS])


def fit(feat: pd.DataFrame) -> dict:
    model = {}
    for bt in BTS:
        x = feat[feat.bt == bt].dropna(subset=_cols(bt))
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
        x = x.dropna(subset=_cols(bt)).copy()
        Z = np.column_stack([np.ones(len(x)), (_X(x, bt) - m["mu"]) / m["sd"]])
        x["pm"] = 1 / (1 + np.exp(-(Z @ m["w"])))
        x["ev"] = x["pm"] * x["odds"]
        out.append(x)
    return pd.concat(out, ignore_index=True) if out else feat.iloc[0:0]


# ---------------------------------------------------------------- 見込み（8分前のオッズで決める本番に合わせる）
_NOISE = None


def _noise():
    global _NOISE
    if _NOISE is None:
        n = pd.read_pickle(NOISE_FILE)
        _NOISE = {k: g.e.to_numpy() for k, g in n.groupby(["bt", "band"])}
    return _NOISE


def pre_view(x: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """確定オッズの表から「8分前に見えていたはずのオッズ」を作る（実測の 確定/8分前 の比をランダムに当てる）。
    払戻（ret）は実際のまま。券種どうしのずれの材料（q など）は確定のまま（近似）。"""
    x = x.copy()
    band = np.digitize(x["odds"].to_numpy(float), NOISE_BANDS[1:-1], right=True)
    e = np.zeros(len(x))
    nz = _noise()
    for (bt, b), idx in pd.Series(range(len(x))).groupby([x["bt"].to_numpy(), band]).groups.items():
        pool = nz.get((bt, b))
        if pool is not None and len(pool):
            e[np.asarray(idx)] = rng.choice(pool, len(idx))
    x["odds"] = np.round(x["odds"].to_numpy(float) / np.exp(e), 1).clip(min=1.0)
    return x


def decide_view(x: pd.DataFrame, model: dict, predict_fn, rng: np.random.Generator | None) -> pd.DataFrame:
    """本番と同じ見方: (過去の確認なら作った)8分前のオッズで確率を出し、期待値 = 確率×オッズ×下がり方。"""
    if rng is not None:
        x = pre_view(x, rng)
    p = predict_fn(x, model)
    if len(p):
        p["ev"] = p["pm"] * p["odds"] * p["bt"].map(AUTO_DRIFT).fillna(0.79)
    return p


# ---------------------------------------------------------------- 買い方
BT_SETS = {"全券種": set(BTS), "ワイドなし": {"2車複", "2車単", "3連複"}, "2車複": {"2車複"}, "2車単": {"2車単"},
           "3連複": {"3連複"}, "ワイド": {"ワイド"}, "2車複+3連複": {"2車複", "3連複"}}
CLASS_SETS = {"全部": None, "チャレンジなし": "chal", "S級だけ": "S"}


def rule_grid():
    for (bn, ths, caps, mode, cn) in itertools.product(BT_SETS, [1.0, 1.1, 1.2, 1.3, 1.5], [5, 10, 20, 30, 50],
                                                         ["1点", "全部"], CLASS_SETS):
        yield {"券種": bn, "期待値": ths, "上限": caps, "買い方": mode, "レース": cn}


def apply_rule(p: pd.DataFrame, rule: dict) -> pd.DataFrame:
    x = p[p.bt.isin(BT_SETS[rule["券種"]]) & (p.odds <= rule["上限"])]
    c = CLASS_SETS[rule["レース"]]
    if c == "chal":
        x = x[x.cls_chal == 0]
    elif c == "S":
        x = x[x.cls_S == 1]
    x = x[x.ev >= rule["期待値"]]
    if rule["買い方"] == "1点" and len(x):
        x = x.loc[x.groupby("race_id").ev.idxmax()]
    return x


def score(b: pd.DataFrame) -> tuple[float, float, int]:
    if len(b) == 0:
        return np.nan, np.nan, 0
    r = b.groupby("race_id").agg(s=("ret", "size"), r=("ret", "sum"))
    roi = r.r.sum() / (100 * r.s.sum())
    per = r.r / (100 * r.s)
    se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.inf
    return roi, roi - se, len(b)


def choose_rule(pval: pd.DataFrame) -> tuple[dict | None, pd.DataFrame]:
    res = []
    for rule in rule_grid():
        roi, low, n = score(apply_rule(pval, rule))
        if n >= MIN_BETS:
            res.append({**rule, "回収率": roi, "下側": low, "点数": n})
    R = pd.DataFrame(res).sort_values("下側", ascending=False) if res else pd.DataFrame()
    if R.empty or R.iloc[0]["下側"] < MIN_LOWER:
        return None, R
    best = R.iloc[0]
    return {k: best[k] for k in ["券種", "期待値", "上限", "買い方", "レース"]}, R


# ---------------------------------------------------------------- 毎日の学び直し / 過去で確かめる
def train(feat: pd.DataFrame, today: str, fit_fn=None, predict_fn=None, seed: int = 0) -> dict:
    """today より前のデータで: (1) 28日前までで学習→直近28日で買い方を選ぶ（8分前のオッズと下がり方を見込んだ期待値で）
    (2) 全部で学び直す。"""
    fit_fn, predict_fn = fit_fn or fit, predict_fn or predict
    feat = feat[feat.date < today]
    cut = (pd.Timestamp(today) - pd.Timedelta(days=VAL_DAYS)).strftime("%Y-%m-%d")
    pval = decide_view(feat[feat.date >= cut], fit_fn(feat[feat.date < cut]), predict_fn, np.random.default_rng(seed))
    rule, R = choose_rule(pval)
    return {"version": VERSION, "trained_at": today, "model": fit_fn(feat), "rule": rule, "drift": AUTO_DRIFT,
            "val_table": R.head(20), "n_train_races": int(feat.race_id.nunique())}


def walk_forward(feat: pd.DataFrame, start: str, step_days: int = 7, bets_out: list | None = None,
                 fit_fn=None, predict_fn=None, seed: int = 0) -> pd.DataFrame:
    """「毎週、この手順で学び直して次の1週間を、8分前のオッズ（実測の動きから作ったもの）と下がり方の見込みで買っていたら」。
    払戻は実際の確定の払戻。bets_out を渡すと買った目を足していく。"""
    fit_fn, predict_fn = fit_fn or fit, predict_fn or predict
    days = pd.date_range(start, feat.date.max(), freq=f"{step_days}D")
    out = []
    rng = np.random.default_rng(seed + 1000)
    for d0 in days:
        d0s = d0.strftime("%Y-%m-%d")
        d1s = (d0 + pd.Timedelta(days=step_days)).strftime("%Y-%m-%d")
        st = train(feat, d0s, fit_fn, predict_fn, seed)
        wk = feat[(feat.date >= d0s) & (feat.date < d1s)]
        if st["rule"] is None or wk.empty:
            out.append({"週": d0s, "買い方": "買わない", "点数": 0, "払戻": 0, "的中": 0})
            continue
        b = apply_rule(decide_view(wk, st["model"], predict_fn, rng), st["rule"])
        if bets_out is not None:
            bets_out.append(b.assign(週=d0s))
        out.append({"週": d0s, "買い方": " ".join(f"{k}={v}" for k, v in st["rule"].items()),
                    "点数": len(b), "払戻": int(b.ret.sum()), "的中": int((b.ret > 0).sum())})
        print(f"  {d0s} {out[-1]['買い方']} 点数{len(b)} 回収{b.ret.sum() / max(1, 100 * len(b)):.2f}", flush=True)
    return pd.DataFrame(out)


__all__ = ["VERSION", "build_features", "fit", "predict", "train", "walk_forward", "apply_rule", "choose_rule",
           "race_rows", "DRIFT", "AUTO_DRIFT", "pre_view", "decide_view"]
