"""
train.py — A beginner-friendly neural network for MNIST digit recognition.

Architecture
------------
Input (784)  →  Hidden Layer 1 (128, ReLU)
             →  Hidden Layer 2 (64, ReLU)
             →  Output Layer  (10, log-softmax)

Run with:
    python train.py                  # train + evaluate
    python train.py --epochs 20      # run for more epochs
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── 1. Hyper-parameters ───────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(description="MNIST Neural Net — PyTorch")
    parser.add_argument("--epochs",     type=int,   default=10)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Learning rate for the Adam optimiser")
    parser.add_argument("--no-save",    action="store_true",
                        help="Skip saving the trained model to disk")
    return parser.parse_args()


# ── 2. Network definition ─────────────────────────────────────────────────────

class MNISTNet(nn.Module):
    """
    A simple fully-connected (dense) feed-forward network.

    Each 28×28 greyscale image is *flattened* into a 784-element vector before
    being fed into the network.  The final layer uses log-softmax so we can
    pair it with NLLLoss — mathematically equivalent to cross-entropy.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            # --- Hidden layer 1 ---
            nn.Linear(784, 128),   # 784 inputs  → 128 neurons
            nn.ReLU(),             # ReLU "activation": squash negatives to 0

            # --- Hidden layer 2 ---
            nn.Linear(128, 64),    # 128 → 64
            nn.ReLU(),

            # --- Output layer ---
            nn.Linear(64, 10),     # 64 → 10 classes (digits 0-9)
            nn.LogSoftmax(dim=1),  # turn raw scores into log-probabilities
        )

    def forward(self, x):
        # x shape: (batch_size, 1, 28, 28)  — flatten to (batch_size, 784)
        x = x.view(x.size(0), -1)
        return self.network(x)


# ── 3. Data loading ───────────────────────────────────────────────────────────

def get_loaders(batch_size: int):
    """
    Download MNIST (if not cached) and return DataLoader objects for train/test.

    The transform pipeline:
      1. ToTensor()    — converts PIL image (0-255) to float tensor (0.0-1.0)
      2. Normalize()   — shifts to roughly mean=0, std=1  (speeds up training)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),   # MNIST global mean & std
    ])

    train_dataset = datasets.MNIST(
        root="./data", train=True,  download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


# ── 4. Training loop ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimiser, loss_fn, device, epoch):
    model.train()          # puts layers like Dropout into training mode
    total_loss   = 0.0
    correct      = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # --- Forward pass ---
        optimiser.zero_grad()          # clear gradients from the last step
        predictions = model(images)    # shape: (batch, 10)
        loss = loss_fn(predictions, labels)

        # --- Backward pass (backpropagation) ---
        loss.backward()                # compute ∂loss/∂weight for every weight
        optimiser.step()               # update weights: w = w - lr * ∂loss/∂w

        # --- Bookkeeping ---
        total_loss += loss.item()
        predicted_classes = predictions.argmax(dim=1)   # pick highest log-prob
        correct += (predicted_classes == labels).sum().item()

        if (batch_idx + 1) % 200 == 0:
            running_acc = 100.0 * correct / ((batch_idx + 1) * loader.batch_size)
            print(f"  Epoch {epoch}  step {batch_idx+1:4d}/{len(loader)}"
                  f"  loss={loss.item():.4f}  running_acc={running_acc:.1f}%")

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / len(loader.dataset)
    return avg_loss, accuracy


# ── 5. Evaluation ─────────────────────────────────────────────────────────────

def evaluate(model, loader, loss_fn, device):
    model.eval()           # turns off training-only behaviour
    total_loss = 0.0
    correct    = 0

    with torch.no_grad():  # no need to track gradients during inference
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)
            total_loss += loss_fn(predictions, labels).item()
            correct    += (predictions.argmax(dim=1) == labels).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / len(loader.dataset)
    return avg_loss, accuracy


# ── 6. Entry point ────────────────────────────────────────────────────────────

def main():
    args = get_args()

    # Use GPU if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    train_loader, test_loader = get_loaders(args.batch_size)

    model     = MNISTNet().to(device)
    optimiser = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn   = nn.NLLLoss()   # negative log-likelihood; pairs with LogSoftmax

    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {total_params:,}\n")

    # ── Training ──────────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimiser, loss_fn, device, epoch
        )
        test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)

        print(
            f"\nEpoch {epoch:2d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"test_loss={test_loss:.4f}  test_acc={test_acc:.2f}%\n"
        )

    # ── Save model ────────────────────────────────────────────────────────────
    if not args.no_save:
        path = "mnist_model.pth"
        torch.save(model.state_dict(), path)
        print(f"Model saved to {path}")
        print("Reload later with:")
        print("  model = MNISTNet()")
        print("  model.load_state_dict(torch.load('mnist_model.pth'))")


if __name__ == "__main__":
    main()
