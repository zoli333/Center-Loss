"""Unit tests for CenterLoss. Run with `pytest` or `python test_centerloss.py`."""
import torch

from center_loss import CenterLoss


def _make(reduction="mean", num_classes=10, feat_dim=2):
    torch.manual_seed(0)
    return CenterLoss(num_classes, feat_dim, reduction)


def _reference_loss(x, centers, labels):
    """Naive per-sample loop, independent of the vectorised implementation."""
    total = 0.0
    for i in range(x.size(0)):
        total += 0.5 * ((x[i] - centers[labels[i]]) ** 2).sum()
    return total


def test_mean_reduction_matches_reference():
    cl = _make("mean")
    x = torch.randn(100, 2)
    labels = torch.randint(0, 10, (100,))
    expected = _reference_loss(x, cl.centers.detach(), labels) / 100
    assert torch.allclose(cl(x, labels), expected, atol=1e-5)


def test_sum_reduction_matches_paper_formula():
    cl = _make("sum")
    x = torch.randn(100, 2)
    labels = torch.randint(0, 10, (100,))
    expected = _reference_loss(x, cl.centers.detach(), labels)
    assert torch.allclose(cl(x, labels), expected, atol=1e-4)


def test_zero_loss_when_features_equal_centers():
    cl = _make()
    labels = torch.randint(0, 10, (50,))
    x = cl.centers.detach()[labels].clone()
    assert cl(x, labels).item() < 1e-10


def test_center_gradient_only_for_present_classes():
    cl = _make("mean")
    x = torch.randn(20, 2)
    labels = torch.tensor([0, 1, 2, 3] * 5)  # classes 4..9 never appear
    cl(x, labels).backward()
    grad = cl.centers.grad
    assert grad[4:].abs().sum().item() == 0.0
    assert grad[:4].abs().sum().item() > 0.0


def test_center_gradient_value():
    # dL/dc_j = -(1/B) * sum_{i: y_i=j} (x_i - c_j)
    cl = _make("mean")
    x = torch.randn(30, 2)
    labels = torch.randint(0, 10, (30,))
    cl(x, labels).backward()
    c = cl.centers.detach()
    expected = torch.zeros_like(c)
    for i in range(30):
        expected[labels[i]] -= (x[i] - c[labels[i]]) / 30
    assert torch.allclose(cl.centers.grad, expected, atol=1e-5)


def test_feature_gradient_flows():
    cl = _make("mean")
    x = torch.randn(10, 2, requires_grad=True)
    labels = torch.randint(0, 10, (10,))
    cl(x, labels).backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0


def test_invalid_inputs_raise():
    cl = _make()
    for bad_x, bad_labels in [
        (torch.randn(5, 3), torch.zeros(5, dtype=torch.long)),   # wrong feat dim
        (torch.randn(5, 2), torch.zeros(5, 1, dtype=torch.long)),  # labels not 1D
        (torch.randn(5, 2), torch.zeros(4, dtype=torch.long)),   # batch mismatch
    ]:
        try:
            cl(bad_x, bad_labels)
        except ValueError:
            continue
        raise AssertionError("ValueError expected")


def test_paper_update_matches_equation():
    # Eq. 4: delta_c_j = sum_i [y_i=j](c_j - x_i) / (1 + n_j),  c_j -= alpha * delta_c_j
    cl = _make()
    cl.centers.data.zero_()
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    labels = torch.tensor([2, 2, 2])
    cl.paper_update(x, labels, alpha=0.5)
    # sum(c - x) = (-9, -12), n_2 = 3 -> delta = (-2.25, -3.0) -> c = (1.125, 1.5)
    assert torch.allclose(cl.centers[2], torch.tensor([1.125, 1.5]), atol=1e-6)
    # classes that do not occur in the batch stay unchanged
    mask = torch.arange(10) != 2
    assert cl.centers[mask].abs().sum().item() == 0.0


def test_paper_update_two_classes_in_one_batch():
    cl = _make()
    cl.centers.data.zero_()
    x = torch.tensor([[2.0, 0.0], [0.0, 4.0], [4.0, 0.0]])
    labels = torch.tensor([0, 1, 0])
    cl.paper_update(x, labels, alpha=1.0)
    # class 0: sum(c - x) = (-6, 0), n = 2 -> delta = (-2, 0) -> c0 = (2, 0)
    # class 1: sum(c - x) = (0, -4), n = 1 -> delta = (0, -2) -> c1 = (0, 2)
    assert torch.allclose(cl.centers[0], torch.tensor([2.0, 0.0]), atol=1e-6)
    assert torch.allclose(cl.centers[1], torch.tensor([0.0, 2.0]), atol=1e-6)


def test_paper_update_converges_to_class_mean():
    cl = _make()
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    labels = torch.tensor([2, 2, 2])
    for _ in range(200):
        cl.paper_update(x, labels, alpha=0.5)
    assert torch.allclose(cl.centers[2], x.mean(dim=0), atol=1e-4)


def test_paper_update_needs_no_grad_on_centers():
    cl = _make()
    cl.centers.requires_grad_(False)
    x = torch.randn(10, 2, requires_grad=True)
    labels = torch.randint(0, 10, (10,))
    cl(x, labels).backward()          # the loss still works, only x gets a gradient
    assert cl.centers.grad is None and x.grad is not None
    cl.paper_update(x.detach(), labels)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
