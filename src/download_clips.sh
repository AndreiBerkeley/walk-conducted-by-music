#!/bin/zsh
# Downloads a 10-minute 1080p60 H.264 section of each walking tour into its own folder.
# Video IDs come from WTour.txt in the Walking Tours dataset. Run from final_project/.
FF=$(.venv/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
START=1200
END=1800

fetch() {
  local city=$1 id=$2
  mkdir -p data/raw/$city
  .venv/bin/python -m yt_dlp --ffmpeg-location "$FF" -f 299 --no-warnings --no-playlist \
    --download-sections "*${START}-${END}" \
    --print-to-file "%(title)s | %(license)s | %(uploader)s | %(webpage_url)s" data/raw/$city/source.txt \
    -o "data/raw/$city/clip.%(ext)s" "https://www.youtube.com/watch?v=$id"
}

fetch venice fGX0Te6pFvk &
fetch bangkok hUGcHvN4mME &
fetch istanbul mA9lYWyXMYU &
fetch stockholm Jr9x-RB4E1U &
wait
ls -la data/raw/*/
cat data/raw/*/source.txt
