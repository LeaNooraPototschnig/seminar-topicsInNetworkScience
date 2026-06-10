import matplotlib.pyplot as plt
import numpy as np
import torch

def plot_loss(loss_values):
    # plot loss during training 
    plt.plot(loss_values)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

def plot_acc_vs_noise(noise_levels, lsm_acc, ff_acc):
    # for comparing influence of noise 
    plt.plot(noise_levels, lsm_acc, label="LSM Accuracy")
    plt.plot(noise_levels, ff_acc, label="FF Accuracy")
    plt.title("Model Accuracy vs Noise Level")
    plt.xlabel("Noise (Std Dev)")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.show()

def plot_acc_vs_time(time_points, lsm_acc, ff_acc):
    plt.plot(time_points, lsm_acc, label="LSM Accuracy")
    plt.plot(time_points, ff_acc, label="FF Accuracy")
    plt.title("Model Accuracy vs Time")
    plt.xlabel("Time (ms)")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()

    

def per_sample_spike_count(spike_data):
    # for counting spikes per sample for plot_spike_per_classification
    if not isinstance(spike_data, torch.Tensor):
        spike_data = torch.as_tensor(spike_data)

    spike_data = spike_data.detach().cpu()

    if spike_data.dim() <= 1:
        return spike_data.float()

    if spike_data.dim() == 2:
        return spike_data.sum(dim=1).float()

    reduced = spike_data.sum(dim=0)

    if reduced.dim() > 1:
        reduced = reduced.flatten(start_dim=1).sum(dim=1)

    return reduced.float()


def class_average_spike_count(labels, spike_data, num_classes=None):
# calc avg spike count 
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels)

    labels = labels.detach().cpu().long()
    spike_counts = per_sample_spike_count(spike_data)

    if num_classes is None:
        num_classes = int(labels.max().item()) + 1

    class_means = []

    for class_index in range(num_classes):
        class_mask = labels == class_index

        if class_mask.any():
            class_means.append(spike_counts[class_mask].mean().item())
        else:
            class_means.append(np.nan)

    return np.asarray(class_means)


def plot_spike_per_classification(labels, lsm_spike_data, ff_spike_data, class_names=None):
    labels = torch.as_tensor(labels).detach().cpu()

    num_classes = int(labels.max().item()) + 1

    lsm_class_counts = class_average_spike_count(labels, lsm_spike_data, num_classes)
    ff_class_counts = class_average_spike_count(labels, ff_spike_data, num_classes)

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    x = np.arange(num_classes)
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, lsm_class_counts, width, label="LSM")
    plt.bar(x + width / 2, ff_class_counts, width, label="FF")
    plt.title("Average Spike Count per Class")
    plt.xlabel("Class")
    plt.ylabel("Average Spike Count")
    plt.xticks(x, class_names)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
