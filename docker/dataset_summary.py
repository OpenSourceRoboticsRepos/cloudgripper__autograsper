"""Validate / summarise the public Autograsper sample dataset.

The archive (Autograsper_sample_dataset.zip, ~2.38 GB) is larger than the
2 GB download budget of this replication, so it is NOT downloaded whole:
HTTP Range requests (remote_zip.HTTPRangeFile) read the zip central
directory (all 206 episodes), the small per-episode JSON/text members
(status, states, orders, actions) of every episode, and fully extract only
--extract N episodes (~12 MB each), whose videos are decoded with OpenCV and
cross-checked against states.json.

Prints `[dataset] RESULT: PASS|FAIL`.
"""
import argparse
import collections
import json
import os
import re
import sys
import time
import zipfile

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_zip import DATASET_URL, HTTPRangeFile  # noqa: E402


def video_frames(path):
    cap = cv2.VideoCapture(path)
    n, shape = 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        shape = fr.shape
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, shape, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DATASET_URL)
    ap.add_argument("--extract", type=int, default=3, help="episodes to extract fully")
    ap.add_argument("--meta-episodes", type=int, default=0, help="episodes whose JSON is read (0 = all)")
    ap.add_argument("--out", default="/data/autograsper_sample")
    args = ap.parse_args()

    t0 = time.time()
    f = HTTPRangeFile(args.url, block=64 << 10)
    print(f"[dataset] {args.url}\n[dataset] archive size {f.size / 1e9:.2f} GB "
          f"({'> 2 GB: streaming members with HTTP Range requests, not downloading whole' if f.size > 2e9 else 'ok'})")
    z = zipfile.ZipFile(f)
    infos = z.infolist()
    names = {i.filename: i for i in infos}
    eps = sorted({int(n.split("/")[0]) for n in names if re.match(r"^\d+/", n)})
    print(f"[dataset] central directory: {len(infos)} entries, {len(eps)} episodes "
          f"(ids {eps[0]}..{eps[-1]}), uncompressed {sum(i.file_size for i in infos) / 1e9:.2f} GB")

    kinds = collections.Counter(re.sub(r"\d+", "N", n.split("/", 1)[1]) for n in names if "/" in n and not n.endswith("/"))
    for k, c in sorted(kinds.items()):
        print(f"[dataset]   {c:4d} x {k}")

    def read_json(n):
        return json.loads(z.read(n)) if n in names else None

    meta_eps = eps if args.meta_episodes <= 0 else eps[:args.meta_episodes]
    status = collections.Counter()
    n_states, n_orders, n_actions, order_types, state_keys, action_keys = [], [], [], collections.Counter(), set(), set()
    missing = []
    for e in meta_eps:
        st = z.read(f"{e}/status.txt").decode().strip() if f"{e}/status.txt" in names else "missing"
        status[st] += 1
        s = read_json(f"{e}/task/states.json") or []
        o = read_json(f"{e}/task/orders.json") or []
        a = read_json(f"{e}/task/actions.json") or []
        rs = read_json(f"{e}/restore/states.json") or []
        n_states.append(len(s) + len(rs))
        n_orders.append(len(o))
        n_actions.append(len(a))
        order_types.update(x.get("order_type") for x in o)
        if s:
            state_keys |= set(s[0])
        if a:
            action_keys |= set(a[0]) if isinstance(a[0], dict) else {type(a[0]).__name__}
        if not s or not o:
            missing.append(e)
    tot = lambda v: f"total {sum(v)}, mean {sum(v) / max(len(v), 1):.1f}/episode"
    print(f"[dataset] metadata of {len(meta_eps)} episodes read in {time.time() - t0:.0f}s "
          f"({f.bytes_fetched / 1e6:.1f} MB fetched)")
    print(f"[dataset] status.txt: {dict(status)}")
    print(f"[dataset] states (task+restore): {tot(n_states)}; keys {sorted(state_keys)}")
    print(f"[dataset] task orders: {tot(n_orders)}; types {dict(order_types)}")
    print(f"[dataset] task actions: {tot(n_actions)}; keys {sorted(action_keys)}")
    if missing:
        print(f"[dataset] episodes with empty/missing task states or orders: {missing}")

    # ---------------- full extraction + video decoding of a few episodes
    os.makedirs(args.out, exist_ok=True)
    ok_eps = 0
    sel = eps[:args.extract]
    f.block = 8 << 20   # big sequential reads for whole members (videos)
    for e in sel:
        members = [n for n in names if n.startswith(f"{e}/")]
        for n in members:
            z.extract(n, args.out)
        ep_ok = True
        for part in ("task", "restore"):
            d = os.path.join(args.out, str(e), part)
            states = json.load(open(os.path.join(d, "states.json"))) if os.path.exists(os.path.join(d, "states.json")) else []
            tf = bf = 0
            shapes = set()
            for sub, counter in (("Video", "top"), ("Bottom_Video", "bottom")):
                vd = os.path.join(d, sub)
                for v in sorted(os.listdir(vd)) if os.path.isdir(vd) else []:
                    n, shape, fps = video_frames(os.path.join(vd, v))
                    if shape:
                        shapes.add((sub, shape[1], shape[0], round(fps, 1)))
                    if counter == "top":
                        tf += n
                    else:
                        bf += n
            fin = os.listdir(os.path.join(d, "Final_Image")) if os.path.isdir(os.path.join(d, "Final_Image")) else []
            img_ok = all(cv2.imread(os.path.join(d, "Final_Image", x)) is not None for x in fin)
            print(f"[dataset] episode {e}/{part}: top frames {tf}, bottom frames {bf}, states {len(states)}, "
                  f"final images {len(fin)} (decodable={img_ok}), streams {sorted(shapes)}")
            if tf == 0 or bf == 0 or not states or not img_ok:
                ep_ok = False
        ok_eps += ep_ok
    print(f"[dataset] extracted {len(sel)} episodes to {args.out}; total fetched "
          f"{f.bytes_fetched / 1e6:.1f} MB of {f.size / 1e6:.0f} MB in {time.time() - t0:.0f}s")

    ok = len(eps) >= 200 and ok_eps == len(sel) and len(missing) <= 0.05 * len(meta_eps)
    print(f"[dataset] SUMMARY: {len(eps)} episodes, status {dict(status)}, {sum(n_states)} states, "
          f"{sum(n_orders)} orders, {sum(n_actions)} actions; {ok_eps}/{len(sel)} extracted episodes decoded")
    print(f"[dataset] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
