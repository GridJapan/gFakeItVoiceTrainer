#!/bin/bash
# gFakeItVoiceTrainer  Copyright (C) 2026 Ryosuke Izumi, GridJapan
# SPDX-License-Identifier: AGPL-3.0-only
# 曲のパック（別のリポジトリ）を、画面と add_song.py の置き場につなぐ。
# 使い方: ./use_pack.sh [パックのフォルダ]   付けなければ、となりの gFakeItVoiceTrainer_DataPack
# パックの形: songs.json（曲の一覧）と songs/<id>/（song.json・lyrics.json・vocals.m4a・lead.m4a・mix.m4a）
set -euo pipefail
cd "$(dirname "$0")"
pack="${1:-../gFakeItVoiceTrainer_DataPack}"
[ -d "$pack" ] || { echo "パックがありません: $pack"; exit 1; }
pack="$(cd "$pack" && pwd)"
mkdir -p "$pack/songs"
[ -f "$pack/songs.json" ] || echo "[]" > "$pack/songs.json"
for n in songs songs.json; do
  if [ -e "web/$n" ] && [ ! -L "web/$n" ]; then
    echo "web/$n に、つなぐ前のデータがあります。パックへ移すか消してから、もう一度流してください"; exit 1
  fi
  ln -sfn "$pack/$n" "web/$n"
done
echo "つなぎました: $pack（曲 $(grep -c '"id"' "$pack/songs.json" || true)）"
