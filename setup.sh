#!/bin/bash
# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
# 最初に1回だけ流す準備。何度流してもよい（済んだ所は飛ばす）。
set -euo pipefail
cd "$(dirname "$0")"

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "Apple シリコンの Mac で使ってください"; exit 1; }
miss=()
for c in uv ffmpeg fluidsynth; do command -v "$c" >/dev/null || miss+=("$c"); done
if [ ${#miss[@]} -gt 0 ]; then
  command -v brew >/dev/null || { echo "Homebrew がありません。https://brew.sh の手順で入れてから、もう一度流してください"; exit 1; }
  echo "足りない物を入れます: ${miss[*]}"; brew install "${miss[@]}"
fi

prepare() {   # $1 置き場  $2 部品の一覧
  [ -x "$1/bin/python" ] || uv venv -q -p 3.11 "$1"
  uv pip install -q -p "$1/bin/python" -r "$2"
}
echo "1/4 音程を調べる部品";   prepare .venv requirements.txt
own() { [ -f config.local.json ] && grep -q "\"$1\"" config.local.json; }   # 自分で場所を書いた道具は入れない
if own separator; then echo "2/4 声を分ける部品：config.local.json の物を使います"
else echo "2/4 声を分ける部品";   prepare .tools/separator requirements-separator.txt; fi
if own whisper; then echo "3/4 歌詞を起こす部品：config.local.json の物を使います"
else echo "3/4 歌詞を起こす部品"; prepare .tools/whisper requirements-whisper.txt; fi
echo "4/4 ピアノの音";         [ -f web/piano.wav ] || .venv/bin/python make_piano.py
.venv/bin/python add_song.py --check
