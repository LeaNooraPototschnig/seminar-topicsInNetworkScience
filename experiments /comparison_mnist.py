import os
import sys

import torch

from torch.utils.data import DataLoader

import torchvision.transforms as transforms
from torchvision import datasets

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.ff import FF
from models.lsm import LSM
from utils.visualisations import plot_acc_vs_time, plot_spike_per_classification
from utils.encoding import rate_encode, ttfs_encode
import utils.metrics as metrics


batch_size = 64
time_points = [5, 10, 15, 20, 25]
spike_count_steps = 25
max_time = max(max(time_points), spike_count_steps)


# data
transform = transforms.Compose([transforms.ToTensor()])

test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)



# Load models
lsm_model = LSM(input_size=784)
lsm_path = "models/lsm_model.pth"
lsm_model.load_state_dict(torch.load(lsm_path))
lsm_model.eval()

ff_model = FF(input_size=784)
ff_path = "models/ff_model.pth"
ff_model.load_state_dict(torch.load(ff_path))
ff_model.eval()


def _per_sample_total_spikes(spike_record):
    spike_counts = spike_record.sum(dim=0)

    if spike_counts.dim() > 1:
        spike_counts = spike_counts.flatten(start_dim=1).sum(dim=1)

    return spike_counts


@torch.no_grad()
def evaluate_model(model, model_type, num_steps):
    correct = 0
    total = 0

    for images, labels in test_loader:
        images = images.float()
        labels = labels.long()

        images = images.view(images.size(0), -1)

        if model_type == "lsm":
            spike_data = rate_encode(images, num_steps=num_steps)
            output = model(spike_data)

        elif model_type == "ff":
            spike_data = ttfs_encode(images, num_steps=num_steps)
            spk_rec, mem_rec = model(spike_data)
            output = mem_rec[-1]

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        predicted = output.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return correct / total if total > 0 else 0.0


@torch.no_grad()
def collect_spike_counts(model, model_type, num_steps):
    all_labels = []
    all_counts = []

    for images, labels in test_loader:
        images = images.float()
        labels = labels.long()

        images = images.view(images.size(0), -1)

        if model_type == "lsm":
            spike_data = rate_encode(images, num_steps=num_steps)
            _, spike_record = model(spike_data, return_spikes=True)

        elif model_type == "ff":
            spike_data = ttfs_encode(images, num_steps=num_steps)
            spk_rec, mem_rec, spike_record = model(spike_data, return_spikes=True)

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        all_labels.append(labels.cpu())
        all_counts.append(_per_sample_total_spikes(spike_record).cpu())

    return torch.cat(all_labels), torch.cat(all_counts)


@torch.no_grad()
def evaluate_model_over_time(model, model_type, max_time):
    # returns list of accuracies for timesteps 1..max_time computed as correct/total
    correct = [0] * max_time
    total = [0] * max_time

    for images, labels in test_loader:
        images = images.float()
        labels = labels.long()

        images = images.view(images.size(0), -1)

        # prepare both encodings once per batch
        lsm_spike_full = rate_encode(images, num_steps=max_time)
        ff_spike_full = ttfs_encode(images, num_steps=max_time)

        for t in range(1, max_time + 1):
            if model_type == "lsm":
                spike_slice = lsm_spike_full[:t]
                output = model(spike_slice)

            elif model_type == "ff":
                spike_slice = ff_spike_full[:t]
                spk_rec, mem_rec = model(spike_slice)
                output = mem_rec[-1]

            else:
                raise ValueError(f"Unknown model_type: {model_type}")

            predicted = output.argmax(dim=1)
            correct[t - 1] += (predicted == labels).sum().item()
            total[t - 1] += labels.size(0)

    accs = [correct[i] / total[i] if total[i] > 0 else 0.0 for i in range(max_time)]
    return accs


def main():
    # Evaluate accuracy at every timestep across the full simulation
    lsm_acc_vals = evaluate_model_over_time(lsm_model, "lsm", max_time)
    ff_acc_vals = evaluate_model_over_time(ff_model, "ff", max_time)
    time_axis = list(range(1, max_time + 1))

    spike_labels, lsm_spike_data = collect_spike_counts(lsm_model, "lsm", spike_count_steps)
    _, ff_spike_data = collect_spike_counts(ff_model, "ff", spike_count_steps)

    plot_acc_vs_time(time_axis, lsm_acc_vals, ff_acc_vals)
    plot_spike_per_classification(spike_labels, lsm_spike_data, ff_spike_data)


if __name__ == "__main__":
    main()
