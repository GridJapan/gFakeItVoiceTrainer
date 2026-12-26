# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""主旋律の追い方を、正解の分かるデータで確かめる。

曲の中の、コーラスのない40秒の声の音程を正解とし、そこへ高さを変えた自分の声を左右に広げて足して、
どれだけ正解どおりに追えるかを、直す前の方法と比べる。
"""
import sys

import librosa
import numpy as np
import parselmouth
import soundfile as sf

from melody import SURE, track

STEP = 0.005


def old(x, sr):
    snd = parselmouth.Sound(x.mean(1), sr)
    p = snd.to_pitch_ac(time_step=STEP, pitch_floor=140, pitch_ceiling=1200, very_accurate=True,
                        silence_threshold=0.03, voicing_threshold=0.5, octave_jump_cost=0.5)
    f = p.selected_array["frequency"]
    return p.xs()[0], np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1) / 440), np.nan)


def on_grid(t0, m, grid):
    i = np.round((grid - t0) / STEP).astype(int)
    return np.where((i >= 0) & (i < len(m)), m[np.clip(i, 0, len(m) - 1)], np.nan)


if len(sys.argv) < 2:
    sys.exit("使い方: .venv/bin/python test_melody.py data/<id>/vocals.wav [始まりの秒]（コーラスのない40秒を選ぶ）")
x, sr = sf.read(sys.argv[1])
START = int(sys.argv[2]) if len(sys.argv) > 2 else 6
x = x[START * sr:(START + 40) * sr]
lead = x.mean(1)
grid = np.arange(0.05, 39.9, STEP)
ta, a = old(x, sr)
tb, b, _ = track(np.stack([lead, lead], 1), sr)
A, B = on_grid(ta, a, grid), on_grid(tb, b, grid)
truth = np.where(np.abs(A - B) < 0.3, A, np.nan)      # 2つの方法が一致したコマだけを正解に使う
ng = np.isnan(A) & np.isnan(np.roll(A, 12)) & np.isnan(np.roll(A, -12))
print(f"コーラスなし、声の無い所に線: {np.mean(~np.isnan(B[ng])) * 100:.0f}%")
print(f"コーラスなしで2つの方法が一致: {np.mean(np.abs(A - B)[~np.isnan(A) & ~np.isnan(B)] < 0.3) * 100:.1f}%  正解に使うコマ {np.sum(~np.isnan(truth))}")



def voice(args):
    """左右で別々に歌ったように、高さと時間のゆれを変えた声を1本作る"""
    st, seed = args
    rng = np.random.default_rng(seed)
    v = librosa.effects.pitch_shift(lead, sr=sr, n_steps=st + rng.normal(0, 0.08))
    n = np.arange(len(v))
    wob = np.interp(n, np.linspace(0, len(v), 60), rng.normal(0, 0.012, 60)) * sr      # ±12ミリ秒ほどの前後
    return np.interp(n - 0.02 * sr + wob, n, v)


def level(want):
    lo, hi = 0.0, 5.0
    for _ in range(30):
        g = (lo + hi) / 2
        y = base + g * choir
        r = 20 * np.log10(np.sqrt(np.mean(((y[:, 0] - y[:, 1]) / 2) ** 2)) / np.sqrt(np.mean(y.mean(1) ** 2)))
        lo, hi = (g, hi) if r < want else (lo, g)
    y = base + g * choir
    loud = 10 * np.log10(np.mean(lead ** 2) / np.mean((g * choir).mean(1) ** 2))
    t0, m0 = old(y, sr)
    t1, m1, c1 = track(y, sr)
    m0, m1, c1 = on_grid(t0, m0, grid), on_grid(t1, m1, grid), on_grid(t1, c1, grid)
    ok = ~np.isnan(truth)
    good = lambda m: np.mean(np.nan_to_num(np.abs(m - truth), nan=99)[ok] < 0.5) * 100
    wrong = lambda m: np.mean(np.abs(m - truth)[ok & ~np.isnan(m)] >= 0.5) * 100
    sure = ok & (c1 >= SURE) & ~np.isnan(m1)
    none = np.isnan(A) & np.isnan(np.roll(A, 12)) & np.isnan(np.roll(A, -12))       # もとの声が無い所
    return (f"左右差{want:5.1f}dB（主役はコーラスより{loud:+.1f}dB）  正しく追えた: 前 {good(m0):5.1f}% → 後 {good(m1):5.1f}%   出した音程の誤り: 前 {wrong(m0):5.1f}% → 後 {wrong(m1):5.1f}%   "
            f"「確か」{sure.sum() / ok.sum() * 100:5.1f}%、そのうち誤り {np.mean(np.abs(m1 - truth)[sure] >= 0.5) * 100:4.1f}%   声の無い所に線: 前 {np.mean(~np.isnan(m0[none])) * 100:.0f}% → 後 {np.mean(~np.isnan(m1[none])) * 100:.0f}%")


base = np.stack([lead, lead], 1)
if __name__ == "__main__":
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        vs = pool.map(voice, [(4, 1), (4, 2), (-5, 3), (-5, 4), (7, 5), (7, 6)])
    choir = np.stack([vs[0] + vs[2] + vs[4], vs[1] + vs[3] + vs[5]], 1)
    with ctx.Pool(4) as pool:
        for line in pool.map(level, [-10, -6, -4.5, -3.5]):
            print(line)
