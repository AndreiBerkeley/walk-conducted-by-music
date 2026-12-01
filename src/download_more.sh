#!/bin/zsh
# Second batch of footage: more of three cities, plus two with canals and waterfronts.
# Bangkok is left out because YouTube shows no Creative Commons license on that tour.
# Run from final_project/.
FF=$(.venv/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")

fetch() {
  local folder=$1 id=$2 start=$3 end=$4
  mkdir -p data/raw/$folder
  .venv/bin/python -m yt_dlp --ffmpeg-location "$FF" -f 299 --no-warnings --no-playlist \
    --download-sections "*${start}-${end}" \
    --print-to-file "%(title)s | %(license)s | %(uploader)s | %(webpage_url)s" data/raw/$folder/source.txt \
    -o "data/raw/$folder/clip.%(ext)s" "https://www.youtube.com/watch?v=$id"
}

fetch venice-b fGX0Te6pFvk 1800 3000 &
fetch stockholm-b Jr9x-RB4E1U 1800 3000 &
fetch istanbul-b mA9lYWyXMYU 1800 3000 &
fetch amsterdam E07rTPgIvn0 1200 2400 &
fetch zurich _NmYvuEILw4 1200 2400 &
wait
cat data/raw/*-b/source.txt data/raw/amsterdam/source.txt data/raw/zurich/source.txt
