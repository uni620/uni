"""人気・オッズを使わない単勝予想（個人の分析用）。

A: 枠順だけ … コース×頭数帯×枠（馬番）の過去の勝率（少ない数は芝/ダ全体に寄せる）
B: 枠＋強さ … 過去走のタイム指数・着順・上がり・脚質、騎手/調教師の勝率、枠・馬番（人気とオッズは一切使わない）
検証: 2026年のレースを学習に使わずに当てる。今日の出馬表があれば勝率も出す。
使い方: python scripts/keiba_waku_model.py [出馬表のレースID ...]
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from keiba.features import CATS, FEATURES, REL, add_relative, encode_cats, history_features, load, prepare, rate_features  # noqa: E402
from keiba_win_model import parse_shutuba  # noqa: E402

TODAY_IDS = sys.argv[1:]
NO_POP = [f for f in FEATURES + REL if not (f.startswith("lodds") or f.startswith("popularity"))]


def nband(n):
    return pd.cut(n, [0, 10, 14, 18], labels=["~10頭", "11-14頭", "15頭~"]).astype(str)


def waku_table(tr: pd.DataFrame, k: float = 50):
    """コース×頭数帯×枠 の1頭あたり勝率。少ない場合は 芝ダ×頭数帯×枠 の勝率に寄せる。"""
    tr = tr.assign(nb=nband(tr["n"]))
    base = tr.groupby(["surface", "nb", "waku"])["win"].mean().rename("base")
    t = tr.groupby(["course", "surface", "nb", "waku"])["win"].agg(w="sum", c="size").reset_index()
    t = t.join(base, on=["surface", "nb", "waku"])
    t["wr"] = (t["w"] + t["base"] * k) / (t["c"] + k)
    return t, base


def predict_a(df, t, base):
    df = df.assign(nb=nband(df["n"]))
    x = df.merge(t[["course", "nb", "waku", "wr", "c"]], on=["course", "nb", "waku"], how="left")
    x = x.join(base, on=["surface", "nb", "waku"])
    x["pa"] = x["wr"].fillna(x["base"]).fillna(1 / x["n"])
    x["pa"] = x["pa"] / x.groupby("race_id")["pa"].transform("sum")
    return x


def report(t, col, name):
    t = t[t["win_odds"].notna()]
    eps = 1e-6
    ll = -np.mean(t["win"] * np.log(t[col] + eps) + (1 - t["win"]) * np.log(1 - t[col] + eps))
    top = t.loc[t.groupby("race_id")[col].idxmax()]
    ev = t[t[col] * t["win_odds"] >= 1.2]
    print(f"{name}: logloss {ll:.4f}  1位の単勝 的中{top.win.mean()*100:4.1f}% 回収{(top.win*top.win_odds).mean()*100:3.0f}%"
          f"  期待値1.2以上 {len(ev)}点 回収{(ev.win*ev.win_odds).mean()*100:3.0f}%")


def main():
    raw = load(str(ROOT / "data" / "keiba.sqlite"))
    today = pd.concat([parse_shutuba(r) for r in TODAY_IDS]) if TODAY_IDS else pd.DataFrame()
    if len(today):
        today = today[~today["cancelled"]].copy()
        today["date"] = "2026-11-29"
        today["finish_text"] = None
        raw = pd.concat([raw, today.drop(columns=["cancelled", "horse_name", "jockey"])], ignore_index=True)
    d = prepare(raw)
    d["is_today"] = d["race_id"].isin(TODAY_IDS)
    d.loc[d["is_today"], "n"] = d[d["is_today"]].groupby("race_id")["umaban"].transform("count")
    d = history_features(d)
    d = rate_features(d, "jockey_id", "jockey_rate")
    d = rate_features(d, "trainer_id", "trainer_rate")
    d = add_relative(d)
    d, _ = encode_cats(d)
    hist = d[~d["is_today"] & (d["date"] >= "2020-04-01") & (d["surface"] != "障")]
    train, test = hist[hist["date"] < "2026-01-01"], hist[hist["date"] >= "2026-01-01"].copy()

    t, base = waku_table(train)
    test = predict_a(test, t, base)
    test["pu"] = 1 / test["n"]
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1)
    m = lgb.train(params, lgb.Dataset(train[NO_POP], train["win"], categorical_feature=CATS), 2000,
                  valid_sets=[lgb.Dataset(test[NO_POP], test["win"], categorical_feature=CATS)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    test["pb"] = m.predict(test[NO_POP], num_iteration=m.best_iteration)
    test["pb"] = test["pb"] / test.groupby("race_id")["pb"].transform("sum")
    test["q"] = 1 / test["win_odds"]
    test["q"] = test["q"] / test.groupby("race_id")["q"].transform("sum")
    print(f"検証（2026年 {test.race_id.nunique()}レース）")
    report(test, "pu", "くじ引き（全頭同じ）")
    report(test, "pa", "A 枠順だけ        ")
    report(test, "pb", "B 枠＋強さ(人気なし)")
    report(test, "q", "参考: 人気(最終オッズ)")
    # 同じ強さなら枠でどれだけ差が出るか（Bの枠の効き具合）
    imp = pd.Series(m.feature_importance("gain"), index=NO_POP)
    print("Bで枠・馬番が占める重要度:", round((imp[["waku", "umaban"]].sum() / imp.sum()) * 100, 1), "%")
    print("Bの重要な特徴（上位10）:\n", (imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_string())
    test.to_csv(ROOT / "data" / "keiba_today" / "test_pred_nopop.csv", index=False)

    if len(today):
        t2, base2 = waku_table(hist)
        full = lgb.train(params, lgb.Dataset(hist[NO_POP], hist["win"], categorical_feature=CATS), int(m.best_iteration * 1.1))
        x = predict_a(d[d["is_today"]].copy(), t2, base2)
        x["pb"] = full.predict(x[NO_POP])
        x["pb"] = x["pb"] / x.groupby("race_id")["pb"].transform("sum")
        x = x.merge(today[["race_id", "umaban", "horse_name"]], on=["race_id", "umaban"])
        x[["race_id", "umaban", "waku", "horse_name", "pa", "pb", "c"]].to_csv(ROOT / "data" / "keiba_today" / "pred_nopop.csv", index=False)


if __name__ == "__main__":
    main()
