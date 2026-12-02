cd "$(dirname "$0")/.."; PY=../d2/venv/bin/python
for v in bf09 bf11 bf12 bf16 bf19 bf20; do
  $PY deploy/run_site.py --video ../d2/fa_videos/$v.webm --zone configs/zone_full.json --camera $v --store ../d2/site_store --stride 2 > ../d2/fa_$v.log 2>&1; echo "done $v $(tail -1 ../d2/fa_$v.log)"
done; echo FA_DONE
