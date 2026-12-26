# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""声の wav から歌詞を聞き取る。歌の言葉も自分で見分ける。

歌詞用の環境の Python で流す（add_song.py が呼ぶ）。使い方: python lyrics.py <vocals.wav> <書き出す json>
"""
import json
import sys

import mlx.core as mx
import mlx_whisper
import numpy as np
from mlx_whisper.audio import N_SAMPLES, load_audio, log_mel_spectrogram, pad_or_trim
from mlx_whisper.transcribe import ModelHolder

MODEL = "mlx-community/whisper-large-v3-turbo"


def heard(audio, lang, **kw):
    return mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, language=lang, condition_on_previous_text=False, **kw)


def language(audio):
    """歌の言葉を決める。聞こえ方の判定は歌だと外れやすいので、日本語・英語・判定で出た言葉で実際に聞き取り、当てはまりの良い物を選ぶ"""
    model = ModelHolder.get_model(MODEL, mx.float16)
    total = {}
    for i in range(0, len(audio), N_SAMPLES):
        part = audio[i:i + N_SAMPLES]
        mel = log_mel_spectrogram(pad_or_trim(mx.array(part)), n_mels=model.dims.n_mels)
        for k, v in model.detect_language(mel.astype(mx.float16))[1].items():
            total[k] = total.get(k, 0) + v * float(np.sum(part ** 2))
    fit = {}
    for lang in {"ja", "en", max(total, key=total.get)}:
        segs = heard(audio, lang, temperature=0.0)["segments"]
        n = sum(len(s["tokens"]) for s in segs)
        fit[lang] = sum(s["avg_logprob"] * len(s["tokens"]) for s in segs) / n if n else -9
        if not np.isfinite(fit[lang]):          # 計算できなかった言葉は選ばない
            fit[lang] = -9
    print("当てはまり:", {k: round(v, 2) for k, v in fit.items()})
    return max(fit, key=fit.get)


def missed(audio, segs, sr=16000):
    """声が鳴っているのに、4秒以上ことばが出ていない所 [(始まり, 終わり)]。その中で声が3秒以上あるものだけ"""
    h = sr // 50
    db = 10 * np.log10(np.array([np.mean(audio[i:i + h] ** 2) for i in range(0, len(audio) - h, h)]) + 1e-9)
    loud = db > np.percentile(db, 99) - 25
    ends = [0.0] + [w["end"] for s in segs for w in s.get("words", [])] + [len(audio) / sr]
    starts = [0.0] + [w["start"] for s in segs for w in s.get("words", [])] + [len(audio) / sr]
    return [(a, b) for a, b in zip(ends[:-1], starts[1:]) if b - a > 4 and loud[int(a * 50):int(b * 50)].sum() / 50 >= 3]


def again(audio, lang, segs, sr=16000):
    """聞きもらした所だけを切り出して、もう一度聞き取る。取れた言葉を、時刻の順に足す"""
    for a, b in missed(audio, segs):
        x0 = max(0, int((a - 0.3) * sr))
        r = heard(audio[x0:int((b + 0.3) * sr)], lang, word_timestamps=True)
        got = [{"words": [{**w, "start": w["start"] + x0 / sr, "end": w["end"] + x0 / sr} for w in s.get("words", [])
                          if a - 0.2 <= w["start"] + x0 / sr and w["end"] + x0 / sr <= b + 0.2]} for s in r["segments"]]
        got = [s for s in got if s["words"]]
        said = [w["word"].strip() for s in got for w in s["words"]]
        if len(said) > 8 and len(set(said)) < len(said) * 0.3:       # 同じ言葉のくり返しは、聞きまちがいとして捨てる
            got = []
        print(f"聞き直し: {a:.1f}〜{b:.1f}秒 / 言葉 {sum(len(s['words']) for s in got)}")
        segs += got
    return sorted((s for s in segs if s.get("words")), key=lambda s: s["words"][0]["start"])


if __name__ == "__main__":
    audio = np.array(load_audio(sys.argv[1]))
    lang = language(audio)
    r = heard(audio, lang, word_timestamps=True)
    segs = again(audio, lang, r["segments"])
    json.dump({"language": lang, "segments": [{"words": [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in s.get("words", [])]}
                                              for s in segs]}, open(sys.argv[2], "w"), ensure_ascii=False)
    print(f"歌詞の言葉: {lang}")
