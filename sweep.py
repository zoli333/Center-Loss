"""Train one model per lambda and draw the 4-panel comparison figure of the
features and centers (like Fig. 3 of the Center Loss paper).

    python sweep.py                       # lambda = 0.001 0.01 0.1 1, 20 epochs
    python sweep.py --lams 0 0.01 1 --epochs 30 --center-update paper

Outputs in --out-dir: lam_<value>/ (per-run results, as train.py) and
comparison_<split>.png (every panel scaled on its own) and
comparison_<split>_shared.png (same axis limits in all panels).
"""
import argparse
import os

import plotting
import train


def build_parser():
    p = train.build_parser()
    p.add_argument("--lams", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0],
                   help="lambda values, one run (= one panel) each")
    p.add_argument("--independent-axes", action="store_true",
                   help="(kept for compatibility; both versions are always saved)")
    p.set_defaults(epochs=20, viz_every=5, out_dir="./result_sweep")
    return p


def main():
    args = build_parser().parse_args()
    if args.feat_dim != 2:
        raise SystemExit("the comparison figure needs --feat-dim 2")
    entries = {"test": [], "train": []}
    for i, lam in enumerate(args.lams):
        run_args = argparse.Namespace(**vars(args))
        run_args.lam = lam
        run_args.out_dir = os.path.join(args.out_dir, "lam_%g" % lam)
        print("=== lambda = %g ===" % lam)
        res = train.main(run_args)
        title = "(%s) lambda = %g  [%d ep, test acc %.2f%%]" % (
            chr(ord("a") + i), lam, res["epoch"], res["test_acc"])
        for split in entries:
            feats, labels = res[split]
            entries[split].append({"title": title, "features": feats, "labels": labels,
                                   "centers": res["centers"]})
    for split, e in entries.items():
        # every panel scaled to its own data (readable, like Fig. 3 of the paper)
        out = os.path.join(args.out_dir, "comparison_%s.png" % split)
        plotting.comparison_figure(e, out, shared_axes=False)
        print("saved", out)
        # same limits in all panels (real feature scale comparable)
        out = os.path.join(args.out_dir, "comparison_%s_shared.png" % split)
        plotting.comparison_figure(e, out, shared_axes=True)
        print("saved", out)


if __name__ == "__main__":
    main()
