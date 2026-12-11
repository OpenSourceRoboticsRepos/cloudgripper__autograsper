#!/usr/bin/env python3
"""Single-GPU, resumable re-implementation of cloudgripper-push-1k/train.py for the OSRR replication.

Model, preprocessing, loss and metric are those of the upstream code (imported unchanged from
/opt/push1k):
  * VOT-MaxViT built with the exact hyper-parameters of train.py (--vit_architecture maxvit) or
    VOT-Swin-T (--arch swin);
  * clip = top-camera video, every 2nd frame (50 -> 25), cv2.resize to 224x224, BGR uint8, fed as raw
    0..255 floats (as upstream);
  * target = data_loader.map_generator over every 2nd line of Position/*.txt (16x12 binary map);
  * loss and Prediction Error (PE) = MSE(out*255, map*255) (train.py's train_batch/evaluate_model).
Differences (stated in the log): one GPU instead of DDP on 2-8 GPUs, no wandb, decoded clips cached
in a uint8 memmap instead of RAM, optional bf16 autocast, a subset of the data, fewer epochs.
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn
import cv2

sys.path.insert(0, os.environ.get("PUSH1K", "/opt/push1k"))
from VOT import MaxViT, VTN, SwinTransformer, VTN_Swin  # noqa: E402
from data_loader import map_generator  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="Cube/Single root (dates/robot5/{Video,Position,Test})")
p.add_argument("--work", required=True)
p.add_argument("--train_list", default=None, help="file with relative Video paths (default: all)")
p.add_argument("--test_list", default=None)
p.add_argument("--max_train", type=int, default=0)
p.add_argument("--max_test", type=int, default=0)
p.add_argument("--arch", default="maxvit", choices=["maxvit", "swin"])
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--eval_every", type=int, default=1)
p.add_argument("--amp", default="bf16", choices=["bf16", "none"])
p.add_argument("--time_limit_h", type=float, default=0, help="stop (after checkpoint) past this wall time")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--pass_rule", default="baseline", choices=["baseline", "finite"])
args = p.parse_args()
os.makedirs(args.work, exist_ok=True)
torch.manual_seed(args.seed)
T0 = time.time()


def list_split(split, list_file, cap):
    if list_file:
        vids = [l.strip() for l in open(list_file) if l.strip()]
    else:
        vids = []
        for date in sorted(os.listdir(args.data)):
            for rob in sorted(os.listdir(os.path.join(args.data, date))):
                base = os.path.join(date, rob, "Test" if split == "test" else "", "Video")
                d = os.path.join(args.data, base)
                if os.path.isdir(d):
                    vids += [os.path.join(base, f) for f in sorted(os.listdir(d)) if f.endswith(".mp4")]
    ok = []
    for v in vids:
        pv = os.path.join(args.data, v)
        pp = os.path.join(args.data, v.replace("/Video/", "/Position/").replace(".mp4", ".txt"))
        if os.path.isfile(pv) and os.path.isfile(pp):
            ok.append(v)
    return ok[:cap] if cap else ok


def decode(v):
    cap = cv2.VideoCapture(os.path.join(args.data, v))
    frames, i = [], 0
    while cap.isOpened():
        ret, fr = cap.read()
        if not ret:
            break
        if i % 2 == 0:
            frames.append(cv2.resize(fr, (224, 224)))
        i += 1
    cap.release()
    pos = []
    with open(os.path.join(args.data, v.replace("/Video/", "/Position/").replace(".mp4", ".txt"))) as f:
        for k, line in enumerate(f):
            if k % 2 == 0:
                vals = [float(x) for x in line.strip()[1:-1].split()]
                vals[0] /= 480; vals[1] /= 640
                pos.append(torch.tensor(vals))
    return frames, map_generator(pos).numpy()


def build_cache(split, vids):
    """Decode clips once into <work>/<split>_{video.u8,maps.npy,names.json}; resumable."""
    names_f = os.path.join(args.work, f"{split}_names.json")
    if os.path.exists(names_f) and json.load(open(names_f)) == vids:
        n = len(vids)
        return (np.memmap(os.path.join(args.work, f"{split}_video.u8"), np.uint8, "r", shape=(n, 25, 224, 224, 3)),
                np.load(os.path.join(args.work, f"{split}_maps.npy")))
    n = len(vids)
    mm = np.memmap(os.path.join(args.work, f"{split}_video.u8"), np.uint8, "w+", shape=(n, 25, 224, 224, 3))
    maps = np.zeros((n, 16, 12), np.float32)
    bad = 0
    for i, v in enumerate(vids):
        frames, m = decode(v)
        if len(frames) != 25:
            bad += 1
            frames = (frames + [frames[-1]] * 25)[:25]
        mm[i] = np.stack(frames)
        maps[i] = m
        if i % 500 == 0:
            print(f"[cache] {split} {i}/{n}", flush=True)
    mm.flush()
    np.save(os.path.join(args.work, f"{split}_maps.npy"), maps)
    json.dump(vids, open(names_f, "w"))
    print(f"[cache] {split}: {n} clips ({bad} not 50 frames, padded/truncated)", flush=True)
    return np.memmap(os.path.join(args.work, f"{split}_video.u8"), np.uint8, "r", shape=(n, 25, 224, 224, 3)), maps


class DS(torch.utils.data.Dataset):
    def __init__(self, mm, maps):
        self.mm, self.maps = mm, maps

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.mm[i])), torch.from_numpy(self.maps[i])


def make_model():
    if args.arch == "maxvit":
        vit = MaxViT(num_classes=1000, dim_conv_stem=64, dim=96, dim_head=32, depth=(1, 1, 1, 1),
                     window_size=7, mbconv_expansion_rate=4, mbconv_shrinkage_rate=0.25, dropout=0.1)
        return VTN(vit=vit, depth=2, heads=8, dim_head=64, min_match_ratio=0.9, max_distance=0.5)
    vit = SwinTransformer(hidden_dim=96, layers=(2, 2, 6, 2), heads=(3, 6, 12, 24), channels=3, num_classes=1000,
                          head_dim=32, window_size=7, downscaling_factors=(4, 2, 2, 2), relative_pos_embedding=True)
    return VTN_Swin(vit=vit, depth=2, heads=8, dim_head=64, min_match_ratio=0.9, max_distance=0.5)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16")


def evaluate(model, dl):
    model.eval()
    crit = nn.MSELoss()
    tot, nb = 0.0, 0
    with torch.no_grad():
        for v, m in dl:
            v, m = v.cuda(non_blocking=True), m.cuda(non_blocking=True)
            with autocast():
                out = model(v)
            tot += crit(out.float() * 255, m * 255).item(); nb += 1
    model.train()
    return tot / max(nb, 1)


def main():
    tr_v = list_split("train", args.train_list, args.max_train)
    te_v = list_split("test", args.test_list, args.max_test)
    print(f"[data] train clips {len(tr_v)}, test clips {len(te_v)}", flush=True)
    tr_mm, tr_maps = build_cache("train", tr_v)
    te_mm, te_maps = build_cache("test", te_v)
    # Reference PEs of trivial predictors (context for the learned PE).
    zero_pe = float(((te_maps * 255) ** 2).mean())
    mean_map = tr_maps.mean(0, keepdims=True)
    mean_pe = float((((te_maps - mean_map) * 255) ** 2).mean())
    print(f"[baseline] test PE all-zeros {zero_pe:.1f}; train-mean map {mean_pe:.1f}", flush=True)

    dl_tr = torch.utils.data.DataLoader(DS(tr_mm, tr_maps), args.batch_size, shuffle=True, num_workers=4,
                                        pin_memory=True, drop_last=False, persistent_workers=True)
    dl_te = torch.utils.data.DataLoader(DS(te_mm, te_maps), args.batch_size, shuffle=False, num_workers=4,
                                        pin_memory=True)
    model = make_model().cuda()
    print(f"[model] VOT-{args.arch}: {sum(p.numel() for p in model.parameters())/1e6:.1f} M params", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.MSELoss()
    ck = os.path.join(args.work, "last.ckpt")
    start, hist = 0, []
    if os.path.exists(ck):
        s = torch.load(ck, map_location="cuda")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["epoch"] + 1; hist = s["hist"]
        print(f"[resume] from epoch {start}", flush=True)
    for ep in range(start, args.epochs):
        t, run, nb = time.time(), 0.0, 0
        for v, m in dl_tr:
            v, m = v.cuda(non_blocking=True), m.cuda(non_blocking=True)
            with autocast():
                out = model(v)
            loss = crit(out.float() * 255, m * 255)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run += loss.item(); nb += 1
            if nb % 200 == 0:
                print(f"  ep {ep} it {nb}/{len(dl_tr)} loss {run/nb:.1f} ({(time.time()-t)/nb:.2f} s/it)", flush=True)
        rec = {"epoch": ep, "train_loss": run / nb, "epoch_min": (time.time() - t) / 60}
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            rec["test_pe"] = evaluate(model, dl_te)
        hist.append(rec)
        print(f"[epoch] {json.dumps(rec)}", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "hist": hist}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        if args.time_limit_h and time.time() - T0 > args.time_limit_h * 3600:
            print("[stop] time limit reached", flush=True)
            break
    pes = [h["test_pe"] for h in hist if "test_pe" in h]
    final = pes[-1] if pes else float("nan")
    best = min(pes) if pes else float("nan")
    print(f"[demo] final test PE {final:.1f} (best {best:.1f}); baselines zeros {zero_pe:.1f}, mean-map {mean_pe:.1f}")
    if args.pass_rule == "finite":
        ok = bool(np.isfinite(final)) and hist[-1]["train_loss"] < hist[0]["train_loss"] * 1.0001 + 1e-9
        rule = "pipeline ran, finite PE, train loss not increasing"
    else:
        ok = bool(np.isfinite(final)) and final < mean_pe
        rule = "learned PE below the train-mean-map baseline"
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} ({rule})")
    json.dump({"hist": hist, "zero_pe": zero_pe, "mean_pe": mean_pe, "final_pe": final, "best_pe": best},
              open(os.path.join(args.work, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
