# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""音符の区切りを、正解の分かる作り物の旋律（フェイク・滑り・ビブラート）で確かめる。"""
import numpy as np

from analyze import COARSE, FINE, drop_passing, every_turn, flatten_vibrato, split_notes

STEP = 0.005
rng = np.random.default_rng(1)


def curve(notes, glide=0.04, vib=()):
    """[(高さ, 秒)] から、音と音のあいだを glide 秒でなめらかにつないだ曲線を作る"""
    c = np.concatenate([np.full(int(d / STEP), float(m)) + (0.6 * np.sin(2 * np.pi * 5.8 * np.arange(int(d / STEP)) * STEP) if i in vib else 0)
                        for i, (m, d) in enumerate(notes)])
    w = np.hanning(max(3, int(glide / STEP) | 1)); w /= w.sum()
    c = np.convolve(np.pad(c, len(w) // 2, mode="edge"), w, mode="valid")
    return c + rng.normal(0, 0.05, len(c))


def get(c, p):
    f, _ = flatten_vibrato(c)
    return [round(m) for _, _, m in drop_passing(split_notes(f, p))]


cases = [
    ("ゆっくり3音", [(60, .4), (64, .4), (62, .5)], .04, (), [60, 64, 62], [60, 64, 62]),
    ("速いフェイク 90ミリ秒×6音", [(67, .3), (69, .09), (67, .09), (64, .09), (62, .09), (60, .4)], .04, (), [67, 69, 67, 64, 62, 60], [67, 60]),
    ("半音ちがいの速い動き", [(67, .3), (68, .1), (67, .1), (65, .3)], .03, (), [67, 68, 67, 65], None),
    ("長いビブラートは1音", [(65, .2), (67, 1.2)], .04, (1,), [65, 67], [65, 67]),
    ("大きな滑り（0.2秒で7半音）", [(60, .4), (67, .5)], .2, (), [60, 67], [60, 67]),
    ("しゃくり上げは音符にしない", [(62, .06), (67, .5)], .03, (), [67], [67]),
    ("60ミリ秒の折り返しは残す", [(67, .3), (65, .065), (67, .3)], .02, (), [67, 65, 67], None),
    ("60ミリ秒の通り道は線だけ", [(60, .3), (62, .06), (64, .3)], .02, (), [60, 64], [60, 64]),
]
bad = 0
for title, notes, gl, vib, want_f, want_c in cases:
    c = curve(notes, gl, vib)
    f, g = get(c, FINE), get(c, COARSE)
    ok = f == want_f and (want_c is None or g == want_c)
    bad += not ok
    print("○" if ok else "×", title, "細かく", f, "おおまか", g, "" if ok else f"← 正解 {want_f} / {want_c}")
riff = [67, 69, 67, 64, 67, 64, 62, 64, 62, 60, 62, 60, 57, 60]
run = [72, 71, 69, 67, 64, 62, 60, 57]
for title, seq, dur, want in [("ぜんぶ：80ミリ秒の速い上下", riff, .08, riff), ("ぜんぶ：55ミリ秒の速い上下", riff, .055, riff), ("ぜんぶ：70ミリ秒でかけ下りる", run, .07, run),
                              ("ぜんぶ：長いビブラートは1音", None, 0, [65, 67])]:
    c = curve([(p, dur) for p in seq], .03) if seq else curve([(65, .2), (67, 1.2)], .04, (1,))
    seg = every_turn(*flatten_vibrato(c))
    got = [round(m) for _, _, m in seg]
    ok = got == want and all(a[1] == b[0] for a, b in zip(seg[:-1], seg[1:]))
    bad += not ok
    print("○" if ok else "×", title, got, "" if ok else f"← 正解 {want}")
print("全部合格" if not bad else f"{bad}件ちがう")
