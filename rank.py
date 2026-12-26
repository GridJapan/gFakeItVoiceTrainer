# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""曲の難しさを点数にして、ランク（SSS・SS・S・A・B・C・D・E）を付ける。

使い方:
  .venv/bin/python rank.py            足してある全曲に付け、web/songs.json に書く
  .venv/bin/python rank.py <id> ...   その曲だけ

考え方: 小さな上下は数えない。歌う人にとって難しいのは次の2つ。振れ幅を60点、高い所を40点とし、合わせて100点にする。

 ■ 振れ幅（大きく飛ぶ）
  octave   1オクターブ以上の跳躍    上下どちらも（回/分）
  up       大きく上がる           9半音以上の上がり（回/分）
  drop     急に落ちる            9半音以上の下がり（回/分）
  peak     いちばん大きい跳躍の幅   大きい順に5番めの跳躍の幅（半音）

 ■ 高い所（男性の声で出しにくくなる G4 から上）
  stay_g   高い所にいる時間       歌っている時間のうち、G4 以上の割合（%）
  stay_a   さらに高い所にいる時間   A4 以上の割合（%）
  move     高い所で動く          F#4 以上の音どうしで、3半音以上動く（回/分）
  dive     高い所へ飛びこむ       9半音以上を上がって A4 以上に着く（回/分）
  hold     高い所でのばす         A4 以上を地声で0.8秒以上のばす合計（秒/分）
  flip     地声と裏声の切り替え    地声の音から裏声の音へ、またはその逆へ移る（回/分）

 高い所の値は、地声を1、裏声を0.3として数える（同じ高さでも、裏声は地声より楽に出る）。
 地声か裏声かは、analyze.py が倍音の強さから見分けて song.json の falsetto に書いてある。
 その曲の音域が分かっているときは、web/songs.json のその曲に "known": {"low": 45, "chest": 72, "falsetto": null} の形で書いておく
 （地声の最低音・地声の最高音・裏声の最高音。MIDI の番号。裏声が無い曲は null）。書いてあれば、最高音より上の音（コーラスの混ざり・音程の取り違え）を捨て、
 地声の最高音より上は裏声、裏声が無い曲はすべて地声として数える。

数え方: 音符の区切りには頼らず、主役の声の音程の線（5ms ごと）から「落ちついた音」を取り出す。
高さが 0.75 半音の中におさまったまま 0.1 秒以上続く所を、落ちついた音とする（しゃくり・音のつなぎ目は入らない）。
主役の線が無くコーラスの線だけがある所は、コーラスの線を使う（重ねが厚い所は、主役の声までコーラス側に分かれるため）。これは高い所にいる時間とのばす秒数にだけ使い、跳躍は主役の線だけで数える。
落ちついた音から次の落ちついた音まで 0.4 秒以内のとき、その2つの高さの差を跳躍として数える。
音の高さは、録音のままの高さで見る（女性の曲は、そのままの高さで男性が歌うときの難しさになる）。
それぞれの値を「満点とする値」（FULL）で割って 0〜1 にし、重み（WEIGHT）を掛けて足す。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
G4, A4, FS4 = 67, 69, 66
TOL, MIN_LEN, GAP = 0.75, 0.1, 0.4     # 落ちついた音の幅（半音）・長さ（秒）、次の音までのあいだ（秒）
HOLD = 0.8                             # のばしたと見る長さ（秒）
EDGE = 0.7                             # 分かっている音域の外と見る幅（半音）

SWING = ("octave", "up", "drop", "peak")
HIGH = ("stay_g", "stay_a", "move", "dive", "hold", "flip")
FALSETTO = 0.3                         # 裏声の重み（地声を1として）
# 満点とする値と重み
FULL = {"octave": 2.5, "up": 3.5, "drop": 2.5, "peak": 14.0, "stay_g": 27.0, "stay_a": 15.0, "move": 3.5, "dive": 1.5, "hold": 3.0, "flip": 12.0}
WEIGHT = {"octave": 2.0, "up": 1.0, "drop": 1.0, "peak": 1.0, "stay_g": 1.0, "stay_a": 1.5, "move": 1.5, "dive": 1.0, "hold": 1.0, "flip": 1.0}
PEAK_FROM = 7.0                        # peak は、この幅（半音）を0点として数える
GRADES = [(80, "SSS"), (65, "SS"), (48, "S"), (38, "A"), (29, "B"), (21, "C"), (13, "D"), (0, "E")]     # この点数以上


def runs(m, step, t0):
    """音程の線から、落ちついた音 [(始まり, 終わり, 高さ)] を取り出す"""
    out, s, tot, n = [], None, 0.0, 0

    def close():
        if s is not None and n * step >= MIN_LEN:
            out.append((t0 + s * step, t0 + (s + n) * step, tot / n))
    for i, x in enumerate(m):
        if np.isnan(x):
            close()
            s = None
        elif s is None:
            s, tot, n = i, x, 1
        elif abs(x - tot / n) <= TOL:
            tot, n = tot + x, n + 1
        else:
            close()
            s, tot, n = i, x, 1
    close()
    return out


def settled(d, known=None):
    """跳躍 [(前の高さ, 後の高さ, 前が裏声か, 後が裏声か)]、歌の線（主役。主役が無い所はコーラス）、裏声の所を返す"""
    step, t0 = d["step"], d["t0"]
    lead = np.array([np.nan if v is None else v for v in d["midi"]], float)
    for a, b in d.get("low", []):                       # 不確かな所は使わない
        lead[max(0, int((a - t0) / step)):int((b - t0) / step) + 1] = np.nan
    back = np.array([np.nan if v is None else v for v in d.get("back") or []], float)
    back = np.where(np.isnan(lead), back, np.nan) if len(back) == len(lead) else np.full(len(lead), np.nan)
    fal = np.zeros(len(lead), bool)                     # 裏声の所
    for a, b in d.get("falsetto", []):
        fal[max(0, int(round((a - t0) / step))):int(round((b - t0) / step))] = True
    if known:                                           # 音域が分かっている曲は、その外の音を捨て、裏声の見分けもそれに合わせる
        top = max(known["chest"], known.get("falsetto") or 0)
        for m in (lead, back):
            m[m > top + EDGE] = np.nan               # 下は捨てない（低い音は、公表の最低音より下まで歌われている曲がある）
        if known.get("falsetto"):
            fal |= np.nan_to_num(np.where(np.isnan(lead), back, lead), nan=0) > known["chest"] + EDGE
        else:
            fal[:] = False
    notes = runs(lead, step, t0)                        # 跳躍は、主役の線だけで数える（コーラスの線には、1オクターブ下の重ねや合いの手が混ざる）
    voice = [fal[int((a - t0) / step):int((b - t0) / step)].mean() > 0.5 for a, b, _ in notes]      # 音ごとに、裏声かどうか
    leaps = [(round(p[2]), round(q[2]), f, g) for p, q, f, g in zip(notes, notes[1:], voice, voice[1:]) if q[0] - p[1] <= GAP]
    return leaps, np.where(np.isnan(lead), back, lead), fal


def measure(d, known=None):
    """song.json の中身から、10個の値を出す"""
    leaps, m, fal = settled(d, known)
    step, mins = d["step"], max(d["duration"] / 60, 0.1)
    on = ~np.isnan(m)
    if not on.any():
        return {k: 0.0 for k in SWING + HIGH}
    w = np.where(fal, FALSETTO, 1.0)                    # 高い所の重み
    wt = lambda falsetto: FALSETTO if falsetto else 1.0
    sizes = sorted((abs(y - x) for x, y, _, _ in leaps), reverse=True)
    hold = run = hole = 0                               # A4 以上の地声が続く長さ（50ms までの切れ目はつなぐ）
    for hi in list((np.nan_to_num(m, nan=0) >= A4 - 0.5) & ~fal) + [False] * 20:
        if hi:
            run, hole = run + 1 + hole, 0
        elif run and hole < 10:
            hole += 1
        else:
            hold += run * step if run * step >= HOLD else 0
            run = hole = 0
    return {
        "octave": sum(1 for x, y, _, _ in leaps if abs(y - x) >= 12) / mins,
        "up": sum(1 for x, y, _, _ in leaps if y - x >= 9) / mins,
        "drop": sum(1 for x, y, _, _ in leaps if y - x <= -9) / mins,
        "peak": float(sizes[4]) if len(sizes) > 4 else 0.0,
        "stay_g": float(w[on & (np.nan_to_num(m, nan=0) >= G4 - 0.5)].sum() / on.sum() * 100),
        "stay_a": float(w[on & (np.nan_to_num(m, nan=0) >= A4 - 0.5)].sum() / on.sum() * 100),
        "move": sum(wt(g) for x, y, _, g in leaps if x >= FS4 and y >= FS4 and abs(y - x) >= 3) / mins,
        "dive": sum(wt(g) for x, y, _, g in leaps if y - x >= 9 and y >= A4) / mins,
        "hold": hold / mins,
        "flip": sum(1 for _, _, f, g in leaps if f != g) / mins,
    }


def grade(values):
    """10個の値から、点数（0〜100）・ランク・内訳（項目ごとの点。振れ幅60点、高い所40点）を出す"""
    points = {}
    for group, top in ((SWING, 60), (HIGH, 40)):
        total = sum(WEIGHT[k] for k in group)
        for k in group:
            x = (values[k] - PEAK_FROM) / (FULL[k] - PEAK_FROM) if k == "peak" else values[k] / FULL[k]
            points[k] = round(min(1.0, max(0.0, x)) * WEIGHT[k] / total * top, 1)
    score = round(sum(points.values()), 1)
    return score, next(g for s, g in GRADES if score >= s), points


def rank_song(sid, known=None):
    v = measure(json.load(open(ROOT / "web/songs" / sid / "song.json")), known)
    score, g, points = grade(v)
    return {"grade": g, "score": score, "swing": round(sum(points[k] for k in SWING), 1), "high": round(sum(points[k] for k in HIGH), 1),
            "values": {k: round(x, 1) for k, x in v.items()}, "points": points}


def main(ids):
    idx = ROOT / "web/songs.json"
    songs = json.load(open(idx))
    for s in songs:
        if ids and s["id"] not in ids:
            continue
        s["rank"] = r = rank_song(s["id"], s.get("known"))
        print(f"{r['grade']:>3} {r['score']:5.1f}（振れ幅 {r['swing']:4.1f}・高い所 {r['high']:4.1f}）  {s['title']}")
    json.dump(songs, open(idx, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
