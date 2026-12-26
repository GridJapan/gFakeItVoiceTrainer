# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""聞き取った歌詞の時刻を残したまま、言葉を正しい歌詞に入れかえる。

使い方:
  .venv/bin/python fit_lyrics.py <id> <正しい歌詞のファイル>

正しい歌詞のファイルは、次のどちらか。
  .txt   1行が1フレーズ。空の行は無視する
  .json  {"lines": [["ぁあ、", ["君", "きみ"], "は"], ...]}  文字列はそのままの文字、[漢字, 読み] はふりがな付き

やること:
1. 聞き取った歌詞（最初に流したとき web/songs/<id>/lyrics.heard.json に取っておく）と、正しい歌詞を、どちらも読み（ひらがな）にする
2. 2つの読みを、全体でいちばん合う並べ方で突き合わせる
3. 正しい歌詞の1文字ごとに、合った相手の時刻を写す。合わなかった文字は、前後の時刻のあいだに置く
4. フレーズは、正しい歌詞の1行を1つにする

合った割合が低い行は、時刻が当てになりません。終わりに一覧を出すので、画面で聞いて直してください。
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pykakasi

ROOT = Path(__file__).resolve().parent
KKS = pykakasi.kakasi()
PER = 0.35            # 合う相手が無い所で、読み1文字に当てる長さ（秒・声が鳴っている時間で数える）
SMALL = set("ぁぃぅぇぉゃゅょゎっゕゖァィゥェォャュョヮッー〜～")     # 前の文字にくっつける


def kana(s):
    """読みを突き合わせ用にそろえる：ひらがな・小文字・記号なし"""
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
    return re.sub(r"[^0-9a-zぁ-ゖー]", "", s)


def read(s):
    """漢字まじりの文字を読みにする（聞き取った歌詞用）"""
    return kana("".join(p["hira"] for p in KKS.convert(s)))


def units_of(path):
    """正しい歌詞を [(行, 文字, 読み)] にする。ふりがな付きの漢字は1つの組、ほかは1文字ずつ"""
    p = Path(path)
    if p.suffix == ".json":
        lines = json.load(open(p))["lines"]
    else:
        lines = [[ln] for ln in p.read_text(encoding="utf-8").splitlines()]
    out, n = [], 0
    for line in lines:
        got = []
        for item in line:
            if isinstance(item, str):
                for tok in re.findall(r"[A-Za-z0-9']+|.", item):        # 英語は1語ずつ
                    got.append((tok, read(tok)))
            else:
                got.append((item[0], kana(item[1])))
        if any(r for _, r in got):
            out += [(n, s, r) for s, r in got]
            n += 1
    return out


def align(a, b):
    """2つの文字の並びを、全体でいちばん合う形に並べる。戻り値: a の各文字に合った b の位置（合わなければ -1）"""
    A, B = np.frombuffer(a.encode("utf-32-le"), np.uint32), np.frombuffer(b.encode("utf-32-le"), np.uint32)
    n, m = len(A), len(B)
    sc = np.zeros((n + 1, m + 1), np.int32)
    sc[0, :] = -np.arange(m + 1)
    sc[:, 0] = -np.arange(n + 1)
    for i in range(1, n + 1):
        diag = sc[i - 1, :-1] + np.where(B == A[i - 1], 2, -1)
        up = sc[i - 1, 1:] - 1
        row = np.maximum(diag, up)
        # 左からの伝わり（1つ進むごとに -1）は、まとめて計算する
        k = np.arange(1, m + 1)
        row = np.maximum.accumulate(np.r_[sc[i, 0], row] + np.r_[0, k])[1:] - k
        sc[i, 1:] = row
    hit, i, j = np.full(n, -1), n, m
    while i and j:
        if sc[i, j] == sc[i - 1, j - 1] + (2 if A[i - 1] == B[j - 1] else -1):
            if A[i - 1] == B[j - 1]:
                hit[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif sc[i, j] == sc[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return hit


def main(sid, src):
    out = ROOT / "web/songs" / sid
    heard = out / "lyrics.heard.json"
    if not heard.exists():
        heard.write_text((out / "lyrics.json").read_text(encoding="utf-8"), encoding="utf-8")
    words = json.load(open(heard))["words"]
    sing = json.load(open(out / "song.json"))["sing"]

    # 聞き取った側：読みの1文字ごとの時刻
    b, bt = "", []
    for w in words:
        r = read(w["w"])
        for k in range(len(r)):
            bt.append((w["t0"] + (w["t1"] - w["t0"]) * k / len(r), w["t0"] + (w["t1"] - w["t0"]) * (k + 1) / len(r)))
        b += r
    # 正しい側：読みの1文字ごとに、どの組の物か
    units = units_of(src)
    a, au = "", []
    for u, (_, _, r) in enumerate(units):
        a += r
        au += [u] * len(r)
    hit = align(a, b)
    line = np.array([units[u][0] for u in au])
    for ln in np.unique(line):                    # 3割も合わなかった行は、たまたま合っただけとみなして、時刻を写さない
        if (hit[line == ln] >= 0).mean() < 0.3:
            hit[line == ln] = -1

    # 組ごとの時刻。合った文字から取り、合わなかった所は前後のあいだに置く
    t0, t1 = np.full(len(units), np.nan), np.full(len(units), np.nan)
    spans = {}
    for i, j in enumerate(hit):
        if j >= 0:
            spans.setdefault(au[i], []).append(bt[j])
    for u, sp in spans.items():                   # 1組の中で合った所が離れているなら、いちばん多くまとまっている所を使う
        groups = [[sp[0]]]
        for x in sp[1:]:
            groups.append([x]) if x[0] - groups[-1][-1][1] > 1.5 else groups[-1].append(x)
        g = max(groups, key=len)
        t0[u], t1[u] = g[0][0], g[-1][1]
    ok = ~np.isnan(t0)
    if ok.sum() < 2:
        sys.exit("聞き取った歌詞と、ほとんど合いませんでした。曲が合っているか確かめてください")
    # 声が鳴っている時間だけを数えた物差しの上で、等間隔に置く（間奏に歌詞が流れこまない）
    edges = np.array(sing).reshape(-1)
    def voiced(t):
        return float(sum(max(0, min(t, y) - x) for x, y in sing))
    def at(v):
        acc = 0.0
        for x, y in sing:
            if acc + (y - x) >= v:
                return x + (v - acc)
            acc += y - x
        return float(edges[-1])
    weight = np.array([max(len(r), 1) if r else 0.2 for _, _, r in units])
    idx = np.where(ok)[0]
    for p, q in zip(np.r_[-1, idx], np.r_[idx, len(units)]):
        if q - p <= 1:
            continue
        need = weight[p + 1:q].sum() * PER          # 曲の頭と終わりは、文字数ぶんの長さだけさかのぼる（進む）
        lo = voiced(t1[p]) if p >= 0 else max(0, voiced(t0[q]) - need)
        hi = voiced(t0[q]) if q < len(units) else min(voiced(edges[-1]), voiced(t1[p]) + need)
        cum = np.r_[0, np.cumsum(weight[p + 1:q])]
        span = max(hi - lo, 0)
        for k, u in enumerate(range(p + 1, q)):
            t0[u], t1[u] = at(lo + span * cum[k] / cum[-1]), at(lo + span * cum[k + 1] / cum[-1])
    # 1行の中に3秒を超える切れ目があるなら、文字数の多い側を正しいとみなし、少ない側をそのとなりに寄せる
    lines = np.array([ln for ln, _, _ in units])
    for ln in np.unique(lines):
        us = [u for u in np.where(lines == ln)[0] if units[u][2]]
        cut = [0] + [k + 1 for k in range(len(us) - 1) if t0[us[k + 1]] - t1[us[k]] > 3] + [len(us)]
        if len(cut) == 2:
            continue
        parts = [us[a:b] for a, b in zip(cut[:-1], cut[1:])]
        main = max(parts, key=lambda g: sum(weight[u] for u in g))
        v = voiced(t0[main[0]])
        for u in [u for u in us if u < main[0]][::-1]:
            t1[u], v = at(v), v - weight[u] * PER
            t0[u] = at(max(v, 0))
        v = voiced(t1[main[-1]])
        for u in [u for u in us if u > main[-1]]:
            t0[u], v = at(v), v + weight[u] * PER
            t1[u] = at(v)
    for u in range(len(units)):                    # 読みの無い記号は、前の文字の終わりに置く
        if not units[u][2] and u:
            t0[u] = t1[u] = t1[u - 1]
    t1 = np.maximum(t1, t0 + 0.02)

    # 画面に出す言葉：1組を1つ。読みの無い記号と小さい文字は、前の言葉にくっつける
    new, phrases, miss = [], [], {}
    for u, (ln, s, r) in enumerate(units):
        first = not new or new[-1]["ln"] != ln
        if not first and (not r or s in SMALL):
            new[-1]["w"] += s
            new[-1]["t1"] = max(new[-1]["t1"], round(float(t1[u]), 2)) if r else new[-1]["t1"]
        elif r or first:
            new.append({"t0": round(float(t0[u]), 2), "t1": round(float(t1[u]), 2), "w": s, "ln": ln})
        if r:
            n, k = miss.get(ln, (0, 0))
            got = sum(1 for i in range(len(a)) if au[i] == u and hit[i] >= 0)
            miss[ln] = (n + len(r), k + got)
    for w, nx in zip(new, new[1:]):                          # 時刻が前後しないようにそろえる
        nx["t0"] = max(nx["t0"], w["t0"])
        w["t1"] = min(max(w["t1"], w["t0"] + 0.02), max(nx["t0"], w["t0"] + 0.02))
    for ln in sorted({w["ln"] for w in new}):
        ws = [w for w in new if w["ln"] == ln]
        phrases.append({"t0": ws[0]["t0"], "t1": ws[-1]["t1"]})
    weak = [(ln, k / n) for ln, (n, k) in sorted(miss.items()) if n and k / n < 0.5]
    for w in new:
        del w["ln"]
    json.dump({"words": new, "phrases": phrases}, open(out / "lyrics.json", "w"), ensure_ascii=False, indent=0)
    rate = (hit >= 0).mean() * 100
    print(f"入れかえました: {sid} / 言葉 {len(new)} / フレーズ {len(phrases)} / 読みが合った割合 {rate:.0f}%（正しい歌詞 {len(a)} 文字・聞き取り {len(b)} 文字）")
    if weak:
        print(f"合った割合が半分に届かない行 {len(weak)}（時刻が当てにならない）:")
        for ln, v in weak:
            print(f"  {ln + 1}行目  {phrases[ln]['t0']:.1f}〜{phrases[ln]['t1']:.1f}秒  {v * 100:.0f}%")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
