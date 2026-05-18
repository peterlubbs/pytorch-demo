# MNIST Neural Net — Vagrant + PyTorch

A self-contained learning environment for training your first neural network on the classic MNIST handwritten-digit dataset.

---

## Prerequisites

| Tool | Version |
|------|---------|
| [VirtualBox](https://www.virtualbox.org/) | 6.1+ |
| [Vagrant](https://www.vagrantup.com/) | 2.3+ |

---

## Quick start

```bash
# 1. Clone / copy this folder, then:
vagrant up          # creates the VM and installs PyTorch (~5-10 min first time)

# 2. SSH in
vagrant ssh

# 3. Run training
python /vagrant/train.py
```

Default run: **10 epochs**, batch size 64, learning rate 0.001.  
Typical final test accuracy: **~98 %**.

---

## Command-line options

```bash
python /vagrant/train.py --epochs 20          # train longer
python /vagrant/train.py --lr 0.0005          # slower learning rate
python /vagrant/train.py --batch-size 128     # larger batches
python /vagrant/train.py --no-save            # skip saving the .pth file
```

---

## Project structure

```
vagrant-mnist/
├── Vagrantfile       ← VM definition + provisioning script
├── train.py          ← Neural network + training loop
└── README.md         ← This file

# Created at runtime (inside the VM, synced back to your host):
├── data/             ← MNIST dataset downloaded here automatically
└── mnist_model.pth   ← Saved model weights after training
```

---

## What the network learns

```
Input image (28×28 pixels)
        │
        ▼
   Flatten → 784 numbers
        │
        ▼
 Linear(784 → 128) + ReLU      ← Hidden layer 1
        │
        ▼
  Linear(128 → 64) + ReLU      ← Hidden layer 2
        │
        ▼
  Linear(64 → 10) + LogSoftmax ← Output: one score per digit (0-9)
        │
        ▼
   Predicted digit = argmax of scores
```

**Loss function:** Negative Log-Likelihood (NLLLoss)  
**Optimiser:** Adam

---

## Things to try next

- **Add Dropout** (`nn.Dropout(0.2)`) between hidden layers to reduce overfitting.
- **Go deeper** — add a third hidden layer and see if accuracy improves.
- **Switch to a CNN** — replace `nn.Linear` layers with `nn.Conv2d` for much better accuracy on image data.
- **Plot training curves** — log `train_loss` and `test_loss` per epoch and visualise with `matplotlib`.
- **Inspect failures** — after training, load the model and find the images it gets wrong.

---

## Vagrant cheatsheet

```bash
vagrant up        # start (and provision if first time)
vagrant ssh       # open a shell inside the VM
vagrant halt      # shut the VM down
vagrant destroy   # delete the VM entirely
vagrant reload    # restart the VM (picks up Vagrantfile changes)
```
