"""Build a comparison figure from already finished runs (needs the
``features/*.npz`` files that train.py saves).

    python compare.py result_lam0 result_lam001 result_lam01 result_lam1 \
        --split test --epoch 20 --out comparison.png
"""
import argparse
import glob
import os
import re

import plotting


def pick_epoch(run_dir, split, epoch):
    files = glob.glob(os.path.join(run_dir, "features", "%s_ep*.npz" % split))
    epochs = sorted(int(re.search(r"ep(\d+)\.npz$", f).group(1)) for f in files)
    if not epochs:
        raise SystemExit("no features/%s_ep*.npz in %s" % (split, run_dir))
    if epoch is None:
        return epochs[-1]
    if epoch not in epochs:
        raise SystemExit("%s has no epoch %d, available: %s" % (run_dir, epoch, epochs))
    return epoch


def main():
    p = argparse.ArgumentParser(description="comparison figure of several runs")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--epoch", type=int, default=None, help="default: last saved epoch")
    p.add_argument("--out", default=None)
    p.add_argument("--shared-axes", action="store_true",
                   help="same axis limits in all panels (real sizes comparable); "
                        "default: every panel scaled to its own data")
    p.add_argument("--independent-axes", action="store_true",
                   help="(default, kept for compatibility)")
    p.add_argument("--no-draw-centers", action="store_false",
                   help="whether to draw centroid points")
    p.add_argument("--cols", type=int, default=2)
    args = p.parse_args()

    entries = []
    for i, run_dir in enumerate(args.run_dirs):
        ep = pick_epoch(run_dir, args.split, args.epoch)
        d = plotting.load_npz(os.path.join(run_dir, "features", "%s_ep%d.npz" % (args.split, ep)))
        d["title"] = "(%s) lambda = %g  [%d ep, acc %.2f%%]" % (
            chr(ord("a") + i), d["lam"], d["epoch"], d["acc"])
        entries.append(d)
    out = args.out or "comparison_%s.png" % args.split
    plotting.comparison_figure(entries, out, shared_axes=args.shared_axes and not args.independent_axes,
                               cols=args.cols, draw_centers=args.no_draw_centers)
    print("saved", out)


if __name__ == "__main__":
    main()
