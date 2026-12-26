# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""声だけのステレオ音声から、主旋律の音程の曲線を取り出す。

1. 中央にある声だけを残す（コーラスは左右に広げて録られていることが多い）
2. 5ミリ秒ごとに音程の候補をいくつも出し、前後とつながりのよい道を1本選ぶ
3. 選ぶときは、その高さの倍音が中央に寄っているか（主役か）と、倍音がそろっているかを見る
4. 「主旋律と言い切れるか」をコマごとに 0〜1 で付ける
"""
import numpy as np
import parselmouth
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import istft, medfilt, stft

STEP = 0.005
FMIN, FMAX = 140, 1200    # 探す高さの範囲（Hz）。低い声の曲では、analyze.py が FMIN を FMIN_LOW に下げる
FMIN_LOW = 70
MIN_RUN = 9           # 45ms より短い声は捨てる
SURE = 0.5            # これ未満は「不確か」
VOICED, BREATH = 0.6, 1.0   # 周期のはっきりさが VOICED より低いほど、声とみなしにくくする（その強さが BREATH）
CUT = 0.4            # 線を切る、始めるときの手間。大きいほど線が細切れになりにくい
W = (0.4, 0.6, 0.2)  # 音程らしさ・中央に寄っている割合・倍音のそろい方 の重み


def center(x, sr, n=2048, hop=256):
    """左右で大きさも位相もそろっている成分だけを残す。戻り値は (中央の声, 時刻, 中央の強さ, 左右差の強さ)"""
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    _, t, L = stft(x[:, 0], sr, nperseg=n, noverlap=n - hop)
    _, _, R = stft(x[:, 1], sr, nperseg=n, noverlap=n - hop)
    M, S = (L + R) / 2, (L - R) / 2
    pm = np.maximum(uniform_filter1d(np.abs(M) ** 2, 3, axis=1), 0)
    ps = np.maximum(uniform_filter1d(np.abs(S) ** 2, 3, axis=1), 0)
    mask = np.clip((pm - 1.5 * ps) / (pm + 1e-12), 0, 1) ** 1.5
    _, y = istft(M * mask, sr, nperseg=n, noverlap=n - hop)
    return y[:len(x)], t, pm, ps


def harmonics(C, t, st, pm, ps, sr, n=2048, H=10):
    """候補の高さごとに、倍音の並びを見る。
    pure: その倍音が中央に寄っている割合（主役の声なら1に近く、左右のコーラスなら0に近い）
    full: 倍音と、そのあいだの谷との差（本当の高さなら大きく、1オクターブ下などの取りちがえなら小さい）
    """
    fi = np.clip(np.interp(t, st, np.arange(len(st))).round().astype(int), 0, len(st) - 1)
    f0 = 440 * 2 ** ((np.nan_to_num(C) - 69) / 12) * n / sr            # 単位は周波数の番号
    top = pm.shape[0] - 2
    amp = np.sqrt(pm)
    env = uniform_filter1d(amp, 41, axis=0) + 1e-9                    # 音色の山でそろえる
    good, tot, on, gap = (np.zeros(C.shape) for _ in range(4))
    for h in range(1, H + 1):
        b = f0 * h
        k = np.clip(b.round().astype(int), 1, top)
        w = np.where(b < top, 1 / h ** 0.4, 0)
        e = np.maximum(np.maximum(pm[k - 1, fi], pm[k + 1, fi]), pm[k, fi]) ** 0.35
        r = pm[k, fi] / (pm[k, fi] + ps[k, fi] + 1e-12)
        good += w * e * np.clip(2 * r - 1, 0, 1)
        tot += w * e
        on += w * np.minimum(amp[k, fi] / env[k, fi], 3)
        g = np.clip((f0 * (h - 0.5)).round().astype(int), 1, top)
        gap += w * np.minimum(amp[g, fi] / env[g, fi], 3)
    return good / (tot + 1e-12), (on - gap) / (np.abs(on) + np.abs(gap) + 1e-9)


def candidates(y, sr):
    snd = parselmouth.Sound(y, sr)
    p = snd.to_pitch_ac(time_step=STEP, pitch_floor=FMIN, pitch_ceiling=FMAX, max_number_of_candidates=10,
                        very_accurate=True, silence_threshold=0.0, voicing_threshold=0.0, octave_cost=0.01)
    a = p.to_array()
    f, s = np.nan_to_num(a["frequency"]), np.nan_to_num(a["strength"])
    ok = (f >= FMIN) & (f <= FMAX)
    inten = snd.to_intensity(time_step=STEP, minimum_pitch=FMIN)
    db = np.interp(p.xs(), inten.xs(), inten.values[0])
    return p.xs(), np.where(ok, 69 + 12 * np.log2(np.maximum(f, 1) / 440), np.nan), np.where(ok, s, 0), db


def features(x, sr):
    """音から、候補ごとの手がかりを出す（重い計算はここまで）"""
    y, st, pm, ps = center(x, sr)
    t, C, S, db = candidates(y, sr)          # C, S: 候補 × コマ
    pure, full = harmonics(C, t, st, pm, ps, sr)
    raw = S                                  # 周期のはっきりさ。息や子音・残響は低い
    S = np.where(np.isnan(C), 0, W[0] * S + W[1] * pure + W[2] * np.clip(full, 0, 1))
    return t, C, S, raw, pure, db > np.percentile(db, 99.5) - 36


def track(x, sr):
    """戻り値: (最初の時刻, 音程[MIDI 番号・声なしは nan], 確かさ 0〜1)"""
    return decode(*features(x, sr))


def decode(t, C, S, raw, pure, loud):
    def viterbi(home):
        K, T = C.shape
        gain = np.where(np.isnan(C), -9.0, S - 0.42 - BREATH * np.clip(VOICED - raw, 0, 1))
        if home is not None:                  # まわりの旋律の高さから大きく離れた候補を割り引く
            away = np.abs(np.nan_to_num(C) - home) - 7
            gain = gain - np.clip(away, 0, 12) * 0.05
        gain[:, ~loud] = -9.0
        C0 = np.nan_to_num(C)
        best, back = np.zeros((K + 1, T)), np.zeros((K + 1, T), int)
        best[:K, 0], best[K, 0] = gain[:, 0], 0
        for i in range(1, T):
            d = np.abs(C0[:, i][:, None] - C0[:, i - 1][None, :])
            # なめらかな動きは安く、つながったままの大きな飛びは高く
            tr = np.where(d < 1.2, d * 0.12, 0.15 + np.minimum(d, 14) * 0.16)
            full = np.empty((K + 1, K + 1))
            full[:K, :K] = best[:K, i - 1][None, :] - tr
            full[:K, K] = best[K, i - 1] - CUT
            full[K, :K] = best[:K, i - 1] - CUT
            full[K, K] = best[K, i - 1]
            back[:, i] = full.argmax(1)
            best[:, i] = full.max(1)
            best[:K, i] += gain[:, i]
        path = np.empty(T, int)
        path[-1] = best[:, -1].argmax()
        for i in range(T - 1, 0, -1):
            path[i - 1] = back[path[i], i]
        m = np.where(path < K, C[np.minimum(path, K - 1), np.arange(T)], np.nan)
        s = np.where(path < K, S[np.minimum(path, K - 1), np.arange(T)], 0)
        q = np.where(path < K, pure[np.minimum(path, K - 1), np.arange(T)], 0)
        return m, s, q

    m, s, q = viterbi(None)
    # 1回目の結果から、前後2秒の旋律の高さを出して、もう一度選び直す
    idx = np.where(~np.isnan(m) & (s > 0.7))[0]
    if len(idx) > 50:
        filled = np.interp(np.arange(len(m)), idx, m[idx])
        home = median_filter(filled, size=801, mode="nearest")
        m, s, q = viterbi(home)

    conf = uniform_filter1d(np.clip((s - 0.45) / 0.4, 0, 1) * np.clip((q - 0.35) / 0.4, 0, 1), 21)
    raw_m = m.copy()
    a = 0
    while a < len(m):                          # 短い切れ端を捨て、細かい飛びをならす
        if np.isnan(m[a]):
            a += 1
            continue
        b = a
        while b < len(m) and not np.isnan(m[b]):
            b += 1
        around = np.concatenate([raw_m[max(0, a - 200):a], raw_m[b:b + 200]])
        around = around[~np.isnan(around)]
        # 短くて、前後1秒の高さから5半音以上はなれた線も、測りまちがいとして捨てる
        stray = b - a < 24 and len(around) > 20 and abs(np.median(raw_m[a:b]) - np.median(around)) > 5
        if b - a < MIN_RUN or stray:
            m[a:b] = np.nan
        else:
            m[a:b] = medfilt(np.pad(m[a:b], 2, mode="edge"), 5)[2:-2]
        a = b
    conf = np.where(np.isnan(m), 0, conf)
    e = np.diff(np.r_[0, (~np.isnan(m)).astype(int), 0])
    on, off = np.where(e == 1)[0], np.where(e == -1)[0]
    for a, b in zip(off[:-1], on[1:]):         # 声が鳴り続けているのに同じ高さの途中で切れた所はつなぐ（不確か扱い）
        if b - a <= 24 and loud[a:b].all() and abs(m[a - 1] - m[b]) < 1.2:
            m[a:b] = np.linspace(m[a - 1], m[b], b - a + 2)[1:-1]
    return float(t[0]), m, conf
