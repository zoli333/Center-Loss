# Center Loss (PyTorch)

PyTorch implementation of the Center Loss article:

**A Discriminative Feature Learning Approach for Deep Face Recognition**
(Wen et al., ECCV 2016) – https://ydwen.github.io/papers/WenECCV16.pdf

LeNet++ with a 2D feature layer, trained on MNIST with softmax (NLL) loss + center loss.
The centers can be trained in two ways:

- `--center-update sgd` (default): the centers are a parameter trained by their own SGD optimizer.
- `--center-update paper`: the center update rule of the article (Eq. 4, division by `1 + n_j`).

## Files

- `center_loss.py` – the `CenterLoss` module (+ the update rule of Eq. 4)
- `model.py` – LeNet++
- `train.py` – training / evaluation / plots of one run
- `sweep.py` – one run per lambda + 4-panel comparison figure
- `compare.py` – comparison figure from finished runs (`--no-draw-centers` hides the centers)
- `plotting.py` – class-coloured plots, centers as white dots (`c0..c9`)
- `test_centerloss.py`, `test_plotting.py` – unit tests (`pytest`)

## Usage

```bash
pip install -r requirements.txt
pytest

python train.py                                   # 50 epochs, lambda = 1
python train.py --lam 0 --center-update paper     # other lambda / center update
python sweep.py --epochs 50 --out-dir result_sweep_sgd
python sweep.py --epochs 50 --center-update paper --out-dir result_sweep_paper
python compare.py result_a result_b --split test --epoch 50 --out cmp.png
python run_compare.py --epoch "50"                # create result images folder (epoch: 50)

# 4 panel training (lambda: 0.001, 0.01, 0.1, 1.0)
python -u sweep.py --epochs 50 --viz-every 5 --out-dir result_sweep_sgd | tee log_sweep_sgd.txt
python -u sweep.py --epochs 50 --viz-every 5 --center-update paper --out-dir result_sweep_paper | tee log_sweep_paper.txt
# lambda = 0 training separately
python -u train.py --lam 0 --center-update paper --viz-every 5 --out-dir result_paper_lam0 | tee log_paper_lam0.txt
python -u train.py --lam 0 --viz-every 5 --out-dir result_sgd_lam0 | tee log_sgd_lam0.txt
```

A run saves the plots (`viz_train/`, `viz_test/`) and the raw features
(`features/*.npz`, used by `compare.py`) into `--out-dir`. The test accuracy
stops improving after about 30–50 epochs, so 50 epochs are enough.

## Results

All runs: MNIST (60K train / 10K test), 2D features, 50 epochs, batch size 100, one seed.
The plots are scaled to their own data (the axis range is printed in the corner).
The figures marked "Article" are taken from the article and are shown only for comparison.

### Fig. 2 – softmax loss only (lambda = 0)

Article (50K/10K split):

![Fig. 2 of the article](images/paper_fig2.png)

This implementation:

![Fig. 2, this implementation](images/result_fig2.png)

The result is the same as in the article: with softmax alone the features of the classes are
separable, but they spread radially and large, and in the test set the classes overlap near the
origin.

### Fig. 3 – softmax + center loss, lambda = 0.001, 0.01, 0.1, 1

Article:

![Fig. 3 of the article](images/paper_fig3.png)

This implementation, `--center-update sgd` (training set):

![Fig. 3, this implementation, sgd](images/result_fig3_sgd_train.png)

This implementation, `--center-update paper` (training set):

![Fig. 3, this implementation, paper update](images/result_fig3_paper_train.png)

The **training set** plots: the clusters sit on a ring with an empty middle, the centers are in the middle of the
clusters, the clusters are elongated "drops" at small lambda and get rounder and tighter as lambda
grows. The same plots for the test set (`images/result_fig3_sgd_test.png`,
`images/result_fig3_paper_test.png`) have the same layout, but the clusters are rounder and some
points lie between them – these are the misclassified samples.

### sgd vs. paper center update

The two modes give the same pictures and the same accuracy (for lambda = 1: 98.48 % vs. 98.47 %),
so the choice of the center update does not matter here. Differences of a few tenths of a percent
are run-to-run noise (at lambda = 0 both modes train the same network and still differ by 0.24 %).
Only lambda = 1 stands out, with about 98.5 % test accuracy against about 97.3–97.9 % for the
smaller lambdas.

The only real difference is at lambda = 0: in `sgd` mode the centers get no gradient and stay at their
random start, in `paper` mode they follow the class means.

![Fig. 2, this implementation, mode difference](images/result_fig2_modes.png)


## Notes

- `--reduction` applies to both the softmax and the center loss (the article uses sums for both;
  `mean` + `mean` with the same `--lam` gives the same ratio between the two terms).
- Train and test plots are made from the model at the end of the same epoch (eval mode).
- The test set uses the same normalisation (train mean/std) as the train set.
