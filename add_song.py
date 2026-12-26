# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
"""曲を1つ取り込む：声の分離 → 主役の声とコーラスの分離 → 音程と音符 → 歌詞の起こし → 画面の曲一覧に登録。

使い方:
  .venv/bin/python add_song.py <音声ファイル>

渡すのは音声ファイルだけでよい。曲名（ファイルの情報か、ファイル名）・id・歌詞の言葉・低い声の有無は、自分で決める。
変えたいときだけ付ける:
  --title "曲名"           画面に出す名前
  --artist "歌手"          曲を選ぶ一覧に出す歌手名（付けなければ、ファイルに入っている名前）
  --register <id>          足してある曲を、一覧に登録し直す（長さと音域を書く）
  --id 名前                半角の英数字と _ - だけ。同じ id で流すと、その曲を作り直す
  --start 60 --dur 30      60秒の所から30秒間だけを足す
  --check                  道具がそろっているかだけを見る
  --relyrics <id>          足してある曲の歌詞だけを、聞き取り直す

途中のファイルは data/<id>/ に、画面用は web/songs/<id>/ に置く。
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
LEAD = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"      # 主役の声とコーラスを分ける
STOCK = re.compile(r"ご(視聴|清聴)ありがとう|チャンネル登録|字幕|[Tt]hanks? (you )?for watching|[Ss]ubtitles by")   # 声の無い所に出やすい決まり文句

# 道具の場所。ふつうは setup.sh が .tools/ に入れる。別の場所の物を使うなら config.local.json に書く（書いた項目だけ差し替わる）
TOOLS = {"separator": ".tools/separator/bin/audio-separator", "models": ".tools/models", "models_lead": ".tools/models",
         "whisper": ".tools/whisper/bin/python"}
if (ROOT / "config.local.json").exists():
    TOOLS.update(json.load(open(ROOT / "config.local.json")))
TOOLS = {k: ROOT / Path(v).expanduser() for k, v in TOOLS.items()}


def check():
    """足りない物の一覧を返す"""
    bad = [f"{c} がありません（brew install {c}）" for c in ("ffmpeg",) if not shutil.which(c)]
    bad += [f"{TOOLS[k]} がありません（./setup.sh を流す）" for k in ("separator", "whisper") if not TOOLS[k].exists()]
    if not (ROOT / "web/piano.wav").exists():
        bad.append("web/piano.wav がありません（.venv/bin/python make_piano.py）")
    return bad


def run(cmd, log=None, **kw):
    print("＞", " ".join(str(c) for c in cmd)[:160], flush=True)
    if not log:
        return subprocess.run(cmd, check=True, **kw)
    with open(log, "w") as f:
        if subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw).returncode:
            sys.exit(f"失敗しました。記録: {log}\n" + "".join(open(log, errors="replace").readlines()[-15:]))


def split(work, src, model, models, names):
    """src を model で2つに分け、names=(声, それ以外) の名前で置く"""
    if not (models / model).exists():
        print(f"初回だけ、声を分けるモデルをダウンロードします: {model}", flush=True)
    models.mkdir(parents=True, exist_ok=True)
    run([str(TOOLS["separator"]), src, "--model_filename", model, "--model_file_dir", str(models), "--output_format", "wav", "--output_dir", "."],
        log=work / f"{Path(src).stem}_split.log", cwd=work)
    for f in work.glob(f"{Path(src).stem}_(*"):
        f.rename(work / (names[0] if "Vocals" in f.name else names[1]))
    if not (work / names[0]).exists():
        sys.exit(f"声を分けた結果が見つかりません。記録: {work / f'{Path(src).stem}_split.log'}")


def level(path):
    """平均の音量（dB）"""
    return 20 * np.log10(np.sqrt(np.mean(sf.read(path)[0] ** 2)) + 1e-9)


def title_of(src):
    """ファイルに入っている曲名。無ければファイル名"""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=title", "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    return r.stdout.strip().strip('"') or src.stem


def id_of(src, a):
    """ファイル名から id を作る。日本語の名前でもぶつからないよう、短い記号を付ける"""
    s = re.sub(r"[^A-Za-z0-9]+", "_", src.stem).strip("_").lower()[:24]
    part = f"_{a.start:g}_{a.dur or 0:g}".replace(".", "p") if a.start or a.dur else ""
    return (s or "song") + "_" + hashlib.sha1(src.stem.encode()).hexdigest()[:6] + part


def register(sid, title=None, artist=None):
    """曲の一覧（web/songs.json）に登録する。曲を選ぶ一覧に出す長さと音域も書く。すでにある曲は、渡した項目だけを書きかえる"""
    idx = ROOT / "web/songs.json"
    songs = json.load(open(idx)) if idx.exists() else []
    old = next((s for s in songs if s["id"] == sid), {})
    d = json.load(open(ROOT / "web/songs" / sid / "song.json"))
    ms = [n["midi"] for n in d["notes"] if not n.get("low") and n["t1"] - n["t0"] >= 0.1]      # 0.1秒以上の、確かな音符だけ
    new = {"id": sid, "title": title or old.get("title", sid), **({"artist": artist or old.get("artist")} if artist or old.get("artist") else {}),
           "duration": round(d["duration"], 1), **({"range": [round(min(ms)), round(max(ms))]} if ms else {})}
    songs = [new if s["id"] == sid else s for s in songs] if old else songs + [new]
    json.dump(songs, open(idx, "w"), ensure_ascii=False, indent=1)


def artist_of(src):
    """ファイルに入っている歌手名。無ければ空"""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=artist", "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    return r.stdout.strip().strip('"')


def lyrics_json(work, out):
    """聞き取った歌詞（work/vocals.json）から、画面用の lyrics.json を作る。声が鳴っている所の歌詞だけを残す"""
    d = json.load(open(work / "vocals.json"))
    sing = json.load(open(out / "song.json"))["sing"]
    def real(s):
        a, b = s["words"][0]["start"], s["words"][-1]["end"]
        on = sum(max(0, min(b, y) - max(a, x)) for x, y in sing)
        return on >= (b - a) * 0.2 and not STOCK.search("".join(w["word"] for w in s["words"]))
    segs = [s for s in d["segments"] if s.get("words") and real(s)]
    words = [{"t0": round(w["start"], 2), "t1": round(w["end"], 2), "w": w["word"].strip()} for s in segs for w in s["words"] if w["word"].strip()]
    phrases = [{"t0": round(s["words"][0]["start"], 2), "t1": round(s["words"][-1]["end"], 2)} for s in segs]
    json.dump({"words": words, "phrases": phrases}, open(out / "lyrics.json", "w"), ensure_ascii=False, indent=0)
    (out / "lyrics.heard.json").unlink(missing_ok=True)      # fit_lyrics.py の控え。聞き取りが変わったら作り直す
    return d, words, phrases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", help="音声ファイル")
    ap.add_argument("--title"), ap.add_argument("--id"), ap.add_argument("--artist")
    ap.add_argument("--register", metavar="ID", help="足してある曲を、一覧に登録し直す（長さと音域を書く。--title・--artist で名前も直せる）")
    ap.add_argument("--start", type=float, default=0), ap.add_argument("--dur", type=float)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--relyrics", metavar="ID", help="足してある曲の歌詞だけを、聞き取り直す")
    a = ap.parse_args()
    bad = check()
    if bad:
        sys.exit("準備が足りません:\n- " + "\n- ".join(bad))
    if a.check:
        return print("準備はできています")
    if a.register:
        register(a.register, a.title, a.artist)
        return print(f"登録し直しました: {a.register}")
    if a.relyrics:
        work, out = ROOT / "data" / a.relyrics, ROOT / "web/songs" / a.relyrics
        run([str(TOOLS["whisper"]), str(ROOT / "lyrics.py"), str(work / "vocals.wav"), str(work / "vocals.json")], log=work / "whisper.log")
        d, words, phrases = lyrics_json(work, out)
        return print(f"歌詞を聞き取り直しました: {a.relyrics} / 単語 {len(words)} / フレーズ {len(phrases)}")
    if not a.src or not Path(a.src).expanduser().is_file():
        ap.error(f"音声ファイルがありません: {a.src or '（指定なし）'}")
    src = Path(a.src).expanduser()
    a.title, a.id = a.title or title_of(src), a.id or id_of(src, a)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.id):
        ap.error("id は半角の英数字と _ - だけにしてください")
    print(f"曲名: {a.title} / id: {a.id}", flush=True)

    work, out = ROOT / "data" / a.id, ROOT / "web/songs" / a.id
    work.mkdir(parents=True, exist_ok=True), out.mkdir(parents=True, exist_ok=True)
    cut = ["-ss", str(a.start)] + (["-t", str(a.dur)] if a.dur else [])
    run(["ffmpeg", "-v", "error", "-y", *cut, "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", str(work / "mix.wav")])

    # 1. 声と伴奏に分け、声を主役とコーラスに分ける
    split(work, "mix.wav", MODEL, TOOLS["models"], ("vocals.wav", "inst.wav"))
    split(work, "vocals.wav", LEAD, TOOLS["models_lead"], ("lead.wav", "chorus.wav"))
    if level(work / "lead.wav") < level(work / "vocals.wav") - 20:      # 主役までコーラスと見なされた曲は、分ける前の声を主役として使う
        print("主役とコーラスを分けられなかったので、声をまとめて使います", flush=True)
        shutil.copy(work / "vocals.wav", work / "lead.wav")

    # 2. 画面用の音声 / 3. 音程と音符 / 4. 歌詞（同時に走らせる）
    jobs = [subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", str(work / f"{n}.wav"), "-c:a", "aac", "-b:a", "192k", str(out / f"{n}.m4a")])
            for n in ("vocals", "lead", "mix")]
    jobs.append(subprocess.Popen([sys.executable, str(ROOT / "analyze.py"), str(work / "vocals.wav"), str(out / "song.json"), str(work / "lead.wav")]))
    wlog = open(work / "whisper.log", "w")
    jobs.append(subprocess.Popen([str(TOOLS["whisper"]), str(ROOT / "lyrics.py"), str(work / "vocals.wav"), str(work / "vocals.json")],
                                 stdout=wlog, stderr=subprocess.STDOUT))
    bad = [Path(j.args[1] if "python" in j.args[0] else j.args[0]).name for j in jobs if j.wait() != 0]
    if bad:
        sys.exit(f"失敗しました: {bad}（歌詞の記録は {work / 'whisper.log'}）")

    d, words, phrases = lyrics_json(work, out)

    register(a.id, a.title, a.artist or artist_of(src))
    print(f"取り込みました: {a.title}（{a.id}） / 歌詞の言葉 {d['language']} / 単語 {len(words)} / フレーズ {len(phrases)}")


if __name__ == "__main__":
    main()
