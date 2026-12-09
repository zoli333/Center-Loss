import argparse
import os
import subprocess
import sys
import plotting

def create_comparison_images(args):
    out_dir = f"images"
    os.makedirs(out_dir, exist_ok=True)

    for split in ["train", "test"]:
        for mode in ["sgd", "paper"]:
            cmd = [
                sys.executable, "compare.py",
                f"result_sweep_{mode}/lam_0.001",
                f"result_sweep_{mode}/lam_0.01",
                f"result_sweep_{mode}/lam_0.1",
                f"result_sweep_{mode}/lam_1",
                "--split", split,
                "--epoch", args.epoch,
                "--out", f"{out_dir}/result_fig3_{mode}_{split}.png"
            ]
            print("Running Fig3:", " ".join(cmd))
            subprocess.run(cmd, check=True)

    tr = plotting.load_npz(f"result_sgd_lam0/features/train_ep{args.epoch}.npz")
    te = plotting.load_npz(f"result_sgd_lam0/features/test_ep{args.epoch}.npz")
    tr["title"] = f"(a) training set, epoch {args.epoch}"
    te["title"] = f"(b) testing set, epoch {args.epoch}"
    plotting.comparison_figure([tr, te], f"{out_dir}/result_fig2.png",
                               shared_axes=False, cols=2, draw_centers=False)

    tr = plotting.load_npz(f"result_sgd_lam0/features/train_ep{args.epoch}.npz")
    te = plotting.load_npz(f"result_paper_lam0/features/train_ep{args.epoch}.npz")
    tr["title"] = f"(a) training set (mode: sgd, lambda=0), epoch {args.epoch}"
    te["title"] = f"(b) testing set (mode: paper, lambda=0), epoch {args.epoch}"
    plotting.comparison_figure([tr, te], f"{out_dir}/result_fig2_modes.png",
                               shared_axes=False, cols=2, draw_centers=True)

def main():
    p = argparse.ArgumentParser(description="Create result images")
    p.add_argument("--epoch", type=str, default="50")
    args = p.parse_args()
    create_comparison_images(args)

if __name__ == "__main__":
    main()