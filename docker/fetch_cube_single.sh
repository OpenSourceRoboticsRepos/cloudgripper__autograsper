#!/bin/bash
# Download a random subset of CloudGripper-Push-1K Cube/Single (public HTTP index, no login):
#   docker/fetch_cube_single.sh <out_dir> [n_train=4000] [n_test=600]
# Writes <out_dir>/Cube/Single/<date>/robot5/{Video,Position,Test/Video,Test/Position}. ~3 MB per clip.
# The server delivers ~3 MB/s in total, so 4600 clips take ~75 min.
set -e
OUT=${1:?out dir}; NTR=${2:-4000}; NTE=${3:-600}
B=https://cloudgripper.eecs.kth.se:8443/dataset/cloudgripper-push-1k/Cube/Single
mkdir -p "$OUT/lists"; L="$OUT/lists"
: > "$L/train_all.txt"; : > "$L/test_all.txt"
for d in 20230815_1 20230815_3 20230817_1; do
  curl -s $B/$d/robot5/Video/ | grep -oE 'href="video_[0-9]+\.mp4"' | sed 's/href="//;s/"//' | sed "s|^|$d/robot5/Video/|" >> "$L/train_all.txt"
  curl -s $B/$d/robot5/Test/Video/ | grep -oE 'href="video_[0-9]+\.mp4"' | sed 's/href="//;s/"//' | sed "s|^|$d/robot5/Test/Video/|" >> "$L/test_all.txt"
done
python3 - "$L" "$NTR" "$NTE" <<'PY'
import random, sys
L, ntr, nte = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
r = random.Random(0)
tr = [l.strip() for l in open(L + '/train_all.txt') if l.strip()]; r.shuffle(tr); tr = tr[:ntr]
te = [l.strip() for l in open(L + '/test_all.txt') if l.strip()]; r.shuffle(te); te = sorted(te[:nte])
open(L + '/train.txt', 'w').write('\n'.join(sorted(tr)) + '\n'); open(L + '/test.txt', 'w').write('\n'.join(te) + '\n')
with open(L + '/files.txt', 'w') as f:
    for v in te + tr:
        f.write(v + '\n' + v.replace('/Video/', '/Position/').replace('.mp4', '.txt') + '\n')
PY
xargs -P 12 -I{} sh -c 'o="$2/$1"; [ -s "$o" ] && exit 0; mkdir -p "$(dirname "$o")"; curl -sf --retry 5 -m 300 -o "$o.part" "$3/$1" && mv "$o.part" "$o" || echo "FAIL $1"' _ {} "$OUT/Cube/Single" $B < "$L/files.txt"
echo "[fetch] done: $(grep -c . "$L/train.txt") train, $(grep -c . "$L/test.txt") test clips listed"
