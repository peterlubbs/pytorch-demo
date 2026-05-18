# -*- mode: ruby -*-
# vi: set ft=ruby :

Vagrant.configure("2") do |config|

  config.vm.box = "ubuntu/jammy64"   # Ubuntu 22.04 LTS
  config.vm.hostname = "mnist-pytorch"

  # ── Resources ────────────────────────────────────────────────────────────────
  config.vm.provider "virtualbox" do |vb|
    vb.name   = "mnist-pytorch"
    vb.memory = "4096"   # PyTorch + MNIST dataset fits comfortably in 4 GB
    vb.cpus   = 2
  end

  # ── Synced folder ─────────────────────────────────────────────────────────────
  # Your host project directory is mounted at /vagrant inside the VM.
  # Edit files on your host; run them inside the VM.
  config.vm.synced_folder ".", "/vagrant"

  # ── Provisioning ─────────────────────────────────────────────────────────────
  config.vm.provision "shell", inline: <<-SHELL
    set -e
    echo ">>> Updating packages..."
    apt-get update -qq
    apt-get install -y -qq python3 python3-pip python3-venv git curl

    echo ">>> Creating Python virtual environment at /opt/pytorch-env ..."
    python3 -m venv /opt/pytorch-env
    source /opt/pytorch-env/bin/activate

    echo ">>> Installing PyTorch (CPU-only) + torchvision ..."
    pip install --quiet --upgrade pip
    # CPU-only wheel keeps the download small (~200 MB); swap the index URL
    # for https://download.pytorch.org/whl/cu118 if you add a GPU later.
    pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu

    echo ">>> Installing extra tools ..."
    pip install --quiet matplotlib

    # Make the venv activate automatically for the vagrant user
    echo "source /opt/pytorch-env/bin/activate" >> /home/vagrant/.bashrc

    echo ""
    echo "============================================================"
    echo "  Provisioning complete!"
    echo "  SSH in with:  vagrant ssh"
    echo "  Then run:     python /vagrant/train.py"
    echo "============================================================"
  SHELL

end
