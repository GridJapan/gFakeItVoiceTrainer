# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""画面で鳴らすピアノの音を作る。macOS に入っている音源（gs_instruments.dls）を fluidsynth で鳴らし、
3半音おきの音を1つの wav に並べる。間の高さは、画面側で近い音を少しだけ速く・遅く鳴らして作る。

使い方: .venv/bin/python make_piano.py   → web/piano.wav（C2 から A6 まで、3秒ずつ）
"""
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent
DLS = "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls"
LO, HI, STEP, SEC, SR = 36, 93, 3, 3.0, 44100
NOTES = list(range(LO, HI + 1, STEP))


def var(n):
    b = [n & 127]
    while n := n >> 7:
        b.insert(0, n & 127 | 128)
    return bytes(b)


def main():
    # 1拍=1秒、1拍=1000刻み。3秒ごとに1音
    ev = b"\x00\xff\x51\x03" + (1_000_000).to_bytes(3, "big") + b"\x00\xc0\x00\x00\xb0\x5b\x00\x00\xb0\x5d\x00"
    for i, n in enumerate(NOTES):
        ev += var(500 if i == 0 else 200) + bytes([0x90, n, 96]) + var(2800) + bytes([0x80, n, 0])
    ev += var(500) + b"\xff\x2f\x00"
    with tempfile.TemporaryDirectory() as d:
        mid, wav = Path(d) / "p.mid", Path(d) / "p.wav"
        mid.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 1000) + b"MTrk" + struct.pack(">I", len(ev)) + ev)
        subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.8", "-r", str(SR), "-F", str(wav), DLS, str(mid)],
                       check=True, stderr=subprocess.DEVNULL)      # DLS を SF2 として読もうとした、という無害なエラー表示を出さない
        x, _ = sf.read(wav)
    x = x.mean(1)
    n, out = int(SEC * SR), []
    for i in range(len(NOTES)):
        a = int((0.5 + i * SEC) * SR)
        y = x[a - 2000:a + n]
        peak = np.abs(y).max()
        s = max(0, int(np.argmax(np.abs(y) > peak * 0.02)) - 44)           # 音の出だしを頭にそろえる
        y = y[s:s + int(2.75 * SR)].copy()
        k = int(0.05 * SR)
        y[-k:] *= np.linspace(1, 0, k)
        y *= 0.1 / np.sqrt(np.mean(y[:int(0.4 * SR)] ** 2))                # どの高さも同じくらいの大きさに
        out.append(np.pad(y, (0, n - len(y))))
    out = np.concatenate(out)
    out *= min(1, 0.95 / np.abs(out).max())
    sf.write(ROOT / "web/piano.wav", out, SR, subtype="PCM_16")
    print(f"{len(NOTES)}音, {len(out) / SR:.0f}秒, 最大 {np.abs(out).max():.2f}")


if __name__ == "__main__":
    main()
