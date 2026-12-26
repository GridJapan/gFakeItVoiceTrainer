# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""声だけの wav から音程の曲線と音符の区切りを作り、画面用の JSON に書き出す。

使い方: .venv/bin/python analyze.py data/<id>/vocals.wav web/songs/<id>/song.json [data/<id>/lead.wav]
裏声で歌っている所も見分けて falsetto に書く。
lead.wav（コーラスを分けた主役の声）があれば、音程と音符はそこから作り、コーラスだけの所は back に別の線として残す。
低い声（D3 より下）が出てくる曲かどうかは、自分で見分ける。
"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, stft

import melody
from melody import STEP, SURE, track

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# 音符1つを立てる手間（大きいほど短い音を音符にしない）。滑りは1コマごとに GLIDE の手間がかかる
FINE, COARSE, GLIDE = 8.0, 36.0, 1.4
TURN = 0.7            # 「ぜんぶ」で1音に数える折り返しの深さ（半音）
LOW = 49.5            # これより低い音（D3 の下）を「低い声」とする
SPREAD = 0.35         # 1つの音の中で許す高さのゆれ（半音）
OCT_UP, OCT_DOWN = -18.0, -3.0   # 1オクターブの取りちがえを直す線（dB）。下の fix_octave を見る


def name(m):
    r = int(round(m))
    return f"{NAMES[r % 12]}{r // 12 - 1}"


def flatten_vibrato(seg):
    """ビブラート（毎秒4〜10回の規則的な揺れ）の所を、揺れの中心の高さに置きかえる。

    山と谷が5つ以上、ほぼ同じ間隔・同じ中心で続く所だけをビブラートとみなす。
    フェイク（音が階段のように動く）は中心が動くので、ここでは平らにしない。
    戻り値: (平らにした曲線, ビブラートだった所の真偽)
    """
    n = len(seg)
    flat, vib = seg.copy(), np.zeros(n, bool)
    if n < 40:
        return flat, vib
    sm = np.convolve(np.pad(seg, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    pk, _ = find_peaks(sm, prominence=0.15)
    tr, _ = find_peaks(-sm, prominence=0.15)
    ext = sorted([(i, 1) for i in pk] + [(i, -1) for i in tr])
    i = 0
    while i < len(ext) - 4:
        j = i
        while j + 1 < len(ext):
            a, b = ext[j], ext[j + 1]
            gap, amp = b[0] - a[0], abs(sm[b[0]] - sm[a[0]])
            if a[1] != b[1] and 9 <= gap <= 26 and 0.3 <= amp <= 2.6:
                j += 1
            else:
                break
        if j - i >= 4:
            mids = np.array([(sm[ext[k][0]] + sm[ext[k + 1][0]]) / 2 for k in range(i, j)])
            if np.ptp(mids) <= 0.6:
                s, e = ext[i][0], ext[j][0]
                flat[s:e + 1] = np.median(mids)
                vib[s:e + 1] = True
                i = j
                continue
        i += 1
    return flat, vib


def split_notes(flat, penalty):
    """曲線を「止まっている音」と「滑っている途中」に分ける。全体の手間がいちばん小さい分け方を選ぶ。

    戻り値: [(開始コマ, 終了コマ, 高さ)]。滑っている途中は、どの音符にも入らない。
    """
    n = len(flat)
    c1, c2 = np.concatenate([[0], np.cumsum(flat)]), np.concatenate([[0], np.cumsum(flat ** 2)])
    best, frm, kind = np.zeros(n + 1), np.zeros(n + 1, int), np.zeros(n + 1, bool)
    for e in range(1, n + 1):
        best[e], frm[e], kind[e] = best[e - 1] + GLIDE, e - 1, False
        s = np.arange(0, e - 7)                    # 40ミリ秒以上
        if len(s):
            k = e - s
            sse = (c2[e] - c2[s]) - (c1[e] - c1[s]) ** 2 / k
            cost = best[s] + penalty + sse / SPREAD ** 2
            i = int(cost.argmin())
            if cost[i] < best[e]:
                best[e], frm[e], kind[e] = cost[i], i, True
    out, e = [], n
    while e > 0:
        if kind[e]:
            out.append((frm[e], e))
        e = frm[e]
    res = []
    for s, e in out[::-1]:
        m = float(np.median(flat[s:e]))
        # 同じ高さが続き、あいだで大きく動いていなければ、1つの音にする
        if res and s - res[-1][1] <= 8 and abs(res[-1][2] - m) < 0.5:
            mid = flat[res[-1][1]:s]
            if not len(mid) or np.abs(mid - (res[-1][2] + m) / 2).max() < 0.9:
                s = res.pop()[0]
                m = float(np.median(flat[s:e]))
        res.append((s, e, m))
    return res


def drop_passing(segs):
    """次の2つは音符にせず、線だけで見せる。
    ・声の始まりのしゃくり上げ（80ミリ秒未満で次の音より低い）と、語尾の抜け（60ミリ秒未満）
    ・上がる途中、下がる途中の通り道（前後の音との間隔から見て、持ち時間が75ミリ秒未満）
    折り返しの音（前後より高い、または低い）は、短くてもフェイクの1音なので残す。
    """
    near = lambda a, b: b[0] - a[1] <= 12
    keep = []
    for i, (s, e, m) in enumerate(segs):
        p = segs[i - 1] if i and near(segs[i - 1], segs[i]) else None
        q = segs[i + 1] if i + 1 < len(segs) and near(segs[i], segs[i + 1]) else None
        if p is None and q is None:
            ok = e - s >= 16
        elif p is None:
            ok = e - s >= 16 or m > q[2] + 0.3
        elif q is None:
            ok = e - s >= 12
        elif min(p[2], q[2]) - 0.3 <= m <= max(p[2], q[2]) + 0.3:
            ok = (e + q[0]) / 2 - (p[1] + s) / 2 >= 15
        else:
            ok = True
        if ok:
            keep.append((s, e, m))
    return keep


def every_turn(flat, vib):
    """「ぜんぶ」用：線の折り返しと、上がり下がりの途中で一瞬とどまる所を、全部1音にする。

    音の境目は、となりの音との中間の高さを通る時刻。だから音と音のあいだにすき間ができない。
    戻り値: [(開始コマ, 終了コマ, 高さ)]
    """
    n = len(flat)
    c = gaussian_filter1d(flat, 1.2, mode="nearest")
    v = np.gradient(gaussian_filter1d(flat, 1.6, mode="nearest"))
    at = {0, n - 1}
    for sg in (1, -1):
        at |= set(find_peaks(np.pad(sg * c, 1, constant_values=-999), prominence=TURN)[0] - 1)
    speed = np.abs(v)
    for i in find_peaks(-speed)[0]:                       # 動きがゆるむ所（前後の速い所の半分以下）
        if speed[i] < 0.5 * min(speed[max(0, i - 10):i + 1].max(), speed[i:i + 11].max()):
            at.add(i)
    e = np.diff(np.r_[0, vib.astype(int), 0])             # ビブラートは1音のまま
    for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
        at = {i for i in at if not a <= i < b} | {(a + b) // 2}
    pts = [[i, float(c[i])] for i in sorted(at)]
    k = 1
    while k < len(pts):                                   # 高さがほぼ同じとなりは1音にまとめる
        if abs(pts[k][1] - pts[k - 1][1]) < 0.6:
            i, j = pts[k - 1][0], pts[k][0]
            pts[k - 1] = [i if abs(c[i] - c[i - 1 if i else 0]) <= abs(c[j] - c[j - 1]) else j, float(np.median(flat[i:j + 1]))]
            del pts[k]
        else:
            k += 1
    cut = [0]
    for (i, p), (j, q) in zip(pts[:-1], pts[1:]):
        w = c[i:j + 1]
        over = np.where((w - (p + q) / 2) * np.sign(q - p) >= 0)[0]
        cut.append(max(cut[-1], i + int(over[0]) if len(over) else (i + j) // 2))
    cut.append(n)
    return [(a, b, p) for a, b, (_, p) in zip(cut[:-1], cut[1:], pts) if b - a >= 4]


def notes_of(midi, conf, t0, penalty):
    out, a = [], 0
    while a < len(midi):
        if np.isnan(midi[a]):
            a += 1
            continue
        b = a
        while b < len(midi) and not np.isnan(midi[b]):
            b += 1
        flat, vib = flatten_vibrato(midi[a:b])
        for s, e, m in every_turn(flat, vib) if penalty is None else drop_passing(split_notes(flat, penalty)):
            sure = conf[a + s:a + e].mean() >= SURE
            if not sure and e - s < 24 and penalty:             # 不確かな所の短い切れ端は、音符にしない
                continue
            out.append({"t0": round(t0 + (a + s) * STEP, 3), "t1": round(t0 + (a + e) * STEP, 3), "midi": round(m, 2),
                        **({"vib": 1} if vib[s:e].mean() > 0.4 else {}),
                        **({} if sure else {"low": 1})})
        a = b
    return out


def runs(v):
    e = np.diff(np.r_[0, v.astype(int), 0])
    return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def sounding(x, sr, t0, n):
    """声が鳴っているコマ（いちばん大きい所から25dB以内）"""
    h = int(sr * 0.02)
    c = np.cumsum(np.r_[0, (x ** 2).mean(1)])
    i = np.clip(((t0 + np.arange(n) * STEP) * sr).astype(int), h, len(x) - h - 1)
    db = 10 * np.log10((c[i + h] - c[i - h]) / (2 * h) + 1e-9)
    return db > np.percentile(db, 99) - 25


def bridge(midi, conf, on):
    """声が鳴り続けているのに線が消えた0.3秒までの所を、前後の高さでつなぐ（不確か扱い）"""
    r = runs(~np.isnan(midi))
    for (_, a), (b, _) in zip(r[:-1], r[1:]):
        if b - a <= 60 and on[a:b].mean() > 0.8 and abs(midi[a - 1] - midi[b]) < 7:
            midi[a:b] = np.linspace(midi[a - 1], midi[b], b - a + 2)[1:-1]
            conf[a:b] = 0


def fix_octave(x, sr, t0, midi, conf):
    """1オクターブの取りちがえを、倍音の並びで確かめて直す。

    声の高さが f なら、f・3f・5f（奇数番め）にも 2f・4f・6f（偶数番め）にも力がある。
    ・線が1オクターブ低すぎると、奇数番めに力が無い（本当の倍音は偶数番めにしか無い）→ 1オクターブ上げる
    ・線が1オクターブ高すぎると、線の半分の高さの奇数番め（f/2・3f/2・5f/2）にも力がある → 1オクターブ下げる
    高さがつながっている一続き（となりのコマとの差が3半音未満）ごとに、中央の値で決める。
    戻り値: (上げた秒数, 下げた秒数)
    """
    n, hop = 4096, int(round(sr * STEP * 2))
    mono = x.mean(1) if x.ndim > 1 else x
    _, tt, Z = stft(mono, sr, nperseg=n, noverlap=n - hop)
    P = np.abs(Z) ** 2
    col = np.clip(np.round((t0 + np.arange(len(midi)) * STEP) / (hop / sr)).astype(int), 0, P.shape[1] - 1)
    f0 = 440 * 2 ** ((np.nan_to_num(midi, nan=69.0) - 69) / 12)

    def power(mult):
        b = np.clip(np.round(f0 * mult * n / sr).astype(int), 1, P.shape[0] - 2)
        return np.maximum(np.maximum(P[b - 1, col], P[b, col]), P[b + 1, col])

    even = sum(power(h) for h in (2, 4, 6)) + 1e-15
    up = 10 * np.log10((sum(power(h) for h in (1, 3, 5)) + 1e-15) / even)                   # 低いほど「低すぎ」
    main = sum(power(h) for h in (1, 2, 3)) + 1e-15
    down = 10 * np.log10((sum(power(h) for h in (0.5, 1.5, 2.5)) + 1e-15) / main)           # 高いほど「高すぎ」
    moved, pieces = [0, 0], []
    for a, b in runs(~np.isnan(midi)):
        cut = [a] + [a + 1 + i for i in np.where(np.abs(np.diff(midi[a:b])) >= 3)[0]] + [b]
        pieces += [(s, e) for s, e in zip(cut[:-1], cut[1:]) if e - s >= 6]
    # 上げたあとの高さが、0.3秒以上続く一続きのいちばん高い所より2半音を超えて高くなるなら、上げない
    fixed = lambda s, e: np.median(midi[s:e]) + (12 if np.median(up[s:e]) < OCT_UP else 0)
    top = max([fixed(s, e) for s, e in pieces if e - s >= 60], default=200.0) + 2
    for s, e in pieces:
            if np.median(up[s:e]) < OCT_UP:
                if e - s >= 30 and np.median(midi[s:e]) + 12 <= top:
                    midi[s:e] += 12
                    moved[0] += e - s
                else:                     # 短すぎるか高すぎて決めきれない所は、不確か扱いにする
                    conf[s:e] = 0
            elif np.median(down[s:e]) > OCT_DOWN and np.median(up[s:e]) > 0:
                midi[s:e] -= 12
                moved[1] += e - s
    return moved[0] * STEP, moved[1] * STEP


def chorus(x, sr, t0, midi):
    """主役が0.35秒以上休んでいる所で、コーラスが歌っている高さ（0.1秒以上続くものだけ）"""
    s0, m, c = track(x, sr)
    i = np.round((t0 - s0) / STEP).astype(int) + np.arange(len(midi))
    ok = (i >= 0) & (i < len(m))
    i = np.clip(i, 0, len(m) - 1)
    m, c = np.where(ok, m[i], np.nan), np.where(ok, c[i], 0)
    keep = np.zeros(len(midi), bool)
    for a, b in runs(np.isnan(midi)):
        keep[a:b] = b - a >= 70
    m[~keep] = np.nan
    for a, b in runs(~np.isnan(m)):
        if b - a < 20:
            m[a:b] = np.nan
    return m, c


def track_auto(x, sr):
    """低い声まで探してみて、0.1秒以上続く、はっきりした低い音が1つでもあれば、低い声の曲として扱う。

    無い曲では探す範囲を狭めてやり直す（声の無い所に線が出にくい）。
    """
    normal, melody.FMIN = melody.FMIN, melody.FMIN_LOW
    t0, midi, conf = track(x, sr)
    low = sum(b - a for a, b in runs(~np.isnan(midi) & (midi < LOW) & (conf >= SURE)) if b - a >= 20) * STEP
    print(f"低い声: {'あり' if low else 'なし'}（D3 より下が {low:.1f}秒）")
    if low:
        return t0, midi, conf
    melody.FMIN = normal
    return track(x, sr)


FALSETTO_DB = 3.0      # 上の倍音（2〜8番め）の力が、基音よりこの dB 以上強くなければ、裏声とみなす
FALSETTO_MIN = 0.3     # これより短い裏声は数えない（1音だけの判定のゆれを捨てる）
FALSETTO_FROM = 63.5   # これより高い音だけを見る（D#4 より上。低い音の弱い声は裏声と呼ばない）


def falsetto(x, sr, data):
    """主役の声から、裏声で歌っている所 [[開始, 終了], ...] を出す。

    地声は声帯が厚く閉じるので、基音より上の倍音が強く出る。裏声は基音ばかりが強い。
    高さが落ちついた音（0.75半音の中に0.1秒以上）ごとに、上の倍音の力と基音の力の比の中央値を見て決める。"""
    x = x.mean(1) if x.ndim > 1 else x
    n, hop = 4096, int(sr * 0.01)
    _, t, Z = stft(x, sr, nperseg=n, noverlap=n - hop, window="hann", boundary=None, padded=False)
    P, df = np.abs(Z) ** 2, sr / n
    midi = np.array([np.nan if v is None else v for v in data["midi"]], float)
    step, t0 = data["step"], data["t0"]
    out, a = [], 0
    while a < len(midi):                                # 落ちついた音を1つずつ取り出す
        if np.isnan(midi[a]):
            a += 1
            continue
        b, tot = a + 1, midi[a]
        while b < len(midi) and not np.isnan(midi[b]) and abs(midi[b] - tot / (b - a)) <= 0.75:
            tot, b = tot + midi[b], b + 1
        m = tot / (b - a)
        if (b - a) * step >= 0.1 and m >= FALSETTO_FROM:
            ratio = []
            for i in np.where((t >= t0 + a * step) & (t < t0 + b * step))[0]:
                f0 = 440 * 2 ** ((midi[min(len(midi) - 1, int(round((t[i] - t0) / step)))] - 69) / 12)
                if np.isnan(f0):
                    continue
                e = []
                for k in range(1, 9):
                    c, w = int(round(k * f0 / df)), max(2, int(round(0.03 * k * f0 / df)))
                    if c + w >= len(P):
                        break
                    e.append(P[c - w:c + w + 1, i].max())
                if len(e) >= 4 and e[0] > 0:
                    ratio.append(10 * np.log10(sum(e[1:]) / e[0] + 1e-12))
            if len(ratio) >= 5 and np.median(ratio) < FALSETTO_DB:
                if out and t0 + a * step - out[-1][1] <= 0.05:
                    out[-1][1] = round(t0 + b * step, 3)
                else:
                    out.append([round(t0 + a * step, 3), round(t0 + b * step, 3)])
        a = b
    return [r for r in out if r[1] - r[0] >= FALSETTO_MIN]


def main(src, dst, lead=None):
    x, sr = sf.read(lead or src)
    t0, midi, conf = track_auto(x, sr)
    up, down = fix_octave(x, sr, t0, midi, conf)
    print(f"1オクターブの取りちがえを直した: 上へ {up:.1f}秒 / 下へ {down:.1f}秒")
    bridge(midi, conf, sounding(x, sr, t0, len(midi)))
    fine, coarse = notes_of(midi, conf, t0, FINE), notes_of(midi, conf, t0, COARSE)
    low, a = [], 0                                  # 不確かな区間 [開始, 終了]
    bad = (~np.isnan(midi)) & (conf < SURE)
    while a < len(bad):
        if bad[a]:
            b = a
            while b < len(bad) and bad[b]:
                b += 1
            low.append([round(t0 + a * STEP, 3), round(t0 + b * STEP, 3)])
            a = b
        a += 1
    data = {"step": STEP, "t0": round(t0, 4), "duration": round(len(x) / sr, 3),
            "midi": [None if np.isnan(v) else round(float(v), 2) for v in midi],
            "all": notes_of(midi, conf, t0, None), "notes": fine, "coarse": coarse, "low": low}
    data["falsetto"] = falsetto(x, sr, data)
    if lead:
        x, sr = sf.read(src)
        back, bc = chorus(x, sr, t0, midi)
        bridge(back, bc, sounding(x, sr, t0, len(back)) & np.isnan(midi))
        data["back"] = [None if np.isnan(v) else round(float(v), 1) for v in back]
        full = np.ones(len(back))
        data["backNotes"], data["backCoarse"] = notes_of(back, full, t0, FINE), notes_of(back, full, t0, COARSE)
    data["sing"] = [[round(t0 + a * STEP, 3), round(t0 + b * STEP, 3)] for a, b in runs(sounding(x, sr, t0, len(midi)))]
    json.dump(data, open(dst, "w"), ensure_ascii=False, separators=(",", ":"))
    v = midi[~np.isnan(midi)]
    print(f"声のあるコマ {len(v)}（不確か {bad.sum() / len(v) * 100:.0f}%）/ 音符 ぜんぶ {len(data['all'])}・細かく {len(fine)}・おおまか {len(coarse)} / 範囲 {name(v.min())}〜{name(v.max())}")


if __name__ == "__main__":
    if sys.argv[1] == "--falsetto":                     # 足してある曲に、裏声の所だけを書き足す: analyze.py --falsetto <主役の声の wav> <song.json>
        d = json.load(open(sys.argv[3]))
        d["falsetto"] = falsetto(*sf.read(sys.argv[2]), d)
        json.dump(d, open(sys.argv[3], "w"), ensure_ascii=False, separators=(",", ":"))
        print(f"裏声 {sum(b - a for a, b in d['falsetto']):.1f}秒（{len(d['falsetto'])} か所）")
    else:
        main(*sys.argv[1:4])
