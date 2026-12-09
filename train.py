import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torchvision
import torchvision.transforms as transforms

import plotting
from center_loss import CenterLoss
from model import ConvNet

# MNIST statistics computed on the TRAIN set. They are used for the test set
# as well, so that both sets get exactly the same preprocessing.
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_loaders(batch_size, data_root="./data"):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MNIST_MEAN, std=MNIST_STD),
    ])
    train_dataset = torchvision.datasets.MNIST(root=data_root, train=True,
                                               transform=transform, download=True)
    test_dataset = torchvision.datasets.MNIST(root=data_root, train=False,
                                              transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size,
                                               shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size,
                                              shuffle=False)
    return train_loader, test_loader


def evaluate(model, loader, device):
    """Eval-mode pass over a loader: accuracy (%), features and labels (numpy)."""
    model.eval()
    feats, labs = [], []
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs, features = model(images)
            feats.append(features.cpu())
            labs.append(labels.cpu())
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    model.train()
    return 100.0 * correct / total, torch.cat(feats).numpy(), torch.cat(labs).numpy()


def visualize(args, split, epoch, features, labels, centers, acc):
    """Save the class-coloured feature plot and the raw data (npz) of one split."""
    if features.shape[1] != 2:
        return  # only 2D features can be plotted
    lim = args.axis_limit if args.axis_limit > 0 else None
    title = "%s set, lambda=%g, epoch %d (acc %.2f%%)" % (split, args.lam, epoch, acc)
    plotting.save_plot(os.path.join(args.out_dir, "viz_" + split, "result_%d.png" % epoch),
                       features, labels, centers, lim, title)
    plotting.save_npz(os.path.join(args.out_dir, "features", "%s_ep%d.npz" % (split, epoch)),
                      features, labels, centers, args.lam, epoch, acc)


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_loaders(args.batch_size, args.data_root)
    total_step = len(train_loader)

    model = ConvNet(args.num_classes, args.feat_dim).to(device)
    centerloss = CenterLoss(args.num_classes, args.feat_dim, args.reduction).to(device)
    # The same reduction is used for both loss terms, so lambda keeps the
    # meaning it has in the paper (where both terms are sums over the batch).
    nllloss = nn.NLLLoss(reduction=args.reduction)

    optimizer4nn = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                             weight_decay=5e-4)
    scheduler = lr_scheduler.StepLR(optimizer4nn, step_size=args.lr_step, gamma=0.1)
    if args.center_update == "sgd":
        optimizer4center = optim.SGD(centerloss.parameters(), lr=args.lr_center)
    else:  # "paper": centers are updated by CenterLoss.paper_update (Eq. 4)
        centerloss.centers.requires_grad_(False)
        optimizer4center = None

    result = {}
    model.train()
    for epoch in range(args.epochs):
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs, fc1 = model(images)
            cross_entropy_loss = nllloss(outputs, labels)
            center_loss = centerloss(fc1, labels)
            loss = cross_entropy_loss + args.lam * center_loss

            # Backward and optimize
            optimizer4nn.zero_grad()
            if optimizer4center is not None:
                optimizer4center.zero_grad()
            loss.backward()

            if optimizer4center is not None and args.lam > 0:
                # The center gradients are scaled by lam through the total loss.
                # Divide it out so the centers' update speed (lr_center) does
                # not depend on the chosen lambda.
                for param in centerloss.parameters():
                    param.grad.mul_(1.0 / args.lam)

            optimizer4nn.step()
            if optimizer4center is not None:
                optimizer4center.step()
            else:
                centerloss.paper_update(fc1.detach(), labels, args.lr_center)

            if (i + 1) % total_step == 0:
                print("Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}"
                      .format(epoch + 1, args.epochs, i + 1, total_step, loss.item()))

        step = epoch + 1
        if step % args.viz_every == 0 or step == args.epochs:
            # Both splits are evaluated with the model as it is at the END of
            # this epoch, so the train and test plots are directly comparable.
            test_acc, test_f, test_l = evaluate(model, test_loader, device)
            train_acc, train_f, train_l = evaluate(model, train_loader, device)
            print("Accuracy of the network on the %d test images: %s %%"
                  % (len(test_l), test_acc))
            print("Train accuracy (eval mode, %d images): %s %%" % (len(train_l), train_acc))
            centers = centerloss.centers.detach().cpu().numpy()
            visualize(args, "test", step, test_f, test_l, centers, test_acc)
            visualize(args, "train", step, train_f, train_l, centers, train_acc)
            result = {"epoch": step, "lam": args.lam, "test_acc": test_acc,
                      "train_acc": train_acc, "centers": centers,
                      "test": (test_f, test_l), "train": (train_f, train_l)}

        scheduler.step()
    return result


def build_parser():
    p = argparse.ArgumentParser(description="Center loss on MNIST (LeNet++)")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--epochs", type=int, default=50,
                   help="the test accuracy has plateaued by ~30-50 epochs")
    p.add_argument("--lr", type=float, default=0.001, help="lr of the network")
    p.add_argument("--lr-step", type=int, default=100,
                   help="StepLR step (epochs); with the default there is no lr "
                        "decay in a run of <= 100 epochs")
    p.add_argument("--lr-center", type=float, default=0.5,
                   help="lr of the centers (--center-update sgd) or alpha of "
                        "Eq. 4 (--center-update paper)")
    p.add_argument("--center-update", choices=["sgd", "paper"], default="sgd",
                   help="'sgd': centers trained by an SGD optimizer; 'paper': the "
                        "update rule of Eq. 4 of the paper (division by 1 + n_j)")
    p.add_argument("--lam", type=float, default=1.0, help="center loss weight")
    p.add_argument("--reduction", choices=["mean", "sum"], default="mean",
                   help="reduction of BOTH the softmax and the center loss. "
                        "'sum' (as in the paper) makes the gradients ~batch-size "
                        "times larger, so --lr and --lr-center must be lowered "
                        "accordingly. 'mean' with the same lambda is equivalent "
                        "to the paper's ratio between the two terms.")
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--feat-dim", type=int, default=2)
    p.add_argument("--viz-every", type=int, default=10,
                   help="plot every N epochs (the last epoch is always plotted)")
    p.add_argument("--axis-limit", type=float, default=0.0,
                   help="fixed axis limit [-L, L] of the plots (0 = automatic); "
                        "use the same value in several runs to compare them")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out-dir", default="./result")
    return p


def parse_args():
    return build_parser().parse_args()


if __name__ == "__main__":
    main(parse_args())
