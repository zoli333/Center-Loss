import torch
import torch.nn as nn


class CenterLoss(nn.Module):
    """Center loss from "A Discriminative Feature Learning Approach for Deep
    Face Recognition" (Wen et al., ECCV 2016).

    L_C = 1/2 * sum_i ||x_i - c_{y_i}||^2

    Args:
        num_classes: number of classes (= number of centers).
        feat_dim: dimension of the feature vectors.
        reduction: "mean" (default) divides the loss by the batch size,
            "sum" is the center loss formula exactly as written in the paper.
            In the paper the softmax loss is also a sum over the batch, so
            lambda only keeps its meaning if both loss terms use the SAME
            reduction (mean+mean is equivalent to sum+sum with the same
            lambda, up to a factor of the batch size in the learning rates).

    The centers can be trained in two ways (see ``train.py``):

    * ``sgd``   - the centers are an ordinary ``nn.Parameter`` trained by their
      own optimizer (gradient of the loss w.r.t. the centers).
    * ``paper`` - the centers are NOT trained by an optimizer, instead
      ``paper_update`` is called after every batch, which implements the update
      rule of Eq. 4 of the paper (``requires_grad_(False)`` on the centers).
    """

    def __init__(self, num_classes=10, feat_dim=2, reduction="mean"):
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum', got %r" % reduction)
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.reduction = reduction
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, x, labels):
        """x: [batch, feat_dim] float tensor, labels: [batch] int64 tensor."""
        if x.dim() != 2 or x.size(1) != self.feat_dim:
            raise ValueError("expected features of shape [batch, %d], got %s"
                             % (self.feat_dim, tuple(x.shape)))
        if labels.dim() != 1 or labels.size(0) != x.size(0):
            raise ValueError("expected labels of shape [%d], got %s"
                             % (x.size(0), tuple(labels.shape)))
        centers_batch = self.centers[labels.long()]  # [batch, feat_dim]
        loss = (x - centers_batch).pow(2).sum() / 2.0
        if self.reduction == "mean":
            loss = loss / x.size(0)
        return loss

    @torch.no_grad()
    def paper_update(self, features, labels, alpha=0.5):
        """Center update of the paper (Eq. 4), computed on one mini-batch:

            delta_c_j = sum_i [y_i == j] * (c_j - x_i) / (1 + sum_i [y_i == j])
            c_j       = c_j - alpha * delta_c_j

        Classes that do not occur in the batch are left unchanged. ``features``
        must not require grad (pass ``fc1.detach()``).
        """
        labels = labels.long()
        counts = torch.bincount(labels, minlength=self.num_classes).to(self.centers.dtype)
        diff = torch.zeros_like(self.centers)
        diff.index_add_(0, labels, self.centers[labels] - features.to(self.centers.dtype))
        delta = diff / (1.0 + counts).unsqueeze(1)
        self.centers.sub_(alpha * delta)
