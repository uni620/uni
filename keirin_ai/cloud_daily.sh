#!/bin/bash
# クラウド（Linux）で毎朝1回動かす本番の流れ。時刻はすべて日本時間で扱う。
#   1. まだ結果が無いレースの結果だけを取り込む（出走表は取り直さない。2026-11-22 閲覧回数を減らすため）
#   2. 仮想購入を精算 → 全データで AI を学び直す → Excel を更新
#   3. 今日のレースのうち、まだ発走していないものを全部予想して仮想購入を記録する
#      （判断はこの時点の情報だけ。オッズは使わない。あとで欠車が出た買い目は返金扱い）
set -euo pipefail
cd "$(dirname "$0")"
export TZ=Asia/Tokyo

python3 -m keirin daily --date "$(date -d yesterday +%F)"
python3 -m keirin predict --all
python3 -m keirin report
python3 scripts/tenkai_daily.py "$(date +%F)"
python3 scripts/head_daily.py "$(date +%F)"
python3 scripts/girls_daily.py "$(date +%F)"
# 記録用（2026-12-11〜）: 風よけ物理・展開シナリオ＋本紙の印 の本命 2車複・3連複 1点ずつ（オッズは使わない）
python3 scripts/alt_daily.py "$(date +%F)" || echo "記録用（風よけ物理・展開＋本紙の印）の予想に失敗"
# 自動AI 見込み学習版 v1（オッズ）・v2（＋出走表）: 毎朝学び直し、直近28日で買い方を選び直す。学習から全部8分前のオッズの見方
# （締切8分前の仮想購入は odds_watch.py）
python3 scripts/auto_pre.py train "$(date +%F)" || echo "自動AI（見込み学習）の学び直しに失敗"
