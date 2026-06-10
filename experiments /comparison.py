import os
import sys

import torch
from torch.utils.data import DataLoader

import tonic
import tonic.transforms as transforms

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.ff import FF
from models.lsm import LSM
from utils import metrics
from utils.visualisations import plot_acc_vs_time, plot_spike_per_classification



batch_size = 64
spike_count_steps = 25
# evaluate across the full simulation time: 1..max_time (inclusive)
max_time = spike_count_steps
time_points = list(range(1, max_time + 1))


# Dataset
frame_transform = transforms.Compose([
	transforms.Denoise(filter_time=10000),
	transforms.ToFrame(
		sensor_size=tonic.datasets.NMNIST.sensor_size,
		n_time_bins=max_time,
	),
])

test_dataset = tonic.datasets.NMNIST(
	save_to="./data",
	train=False,
	transform=frame_transform,
)

test_loader = DataLoader(
	test_dataset,
	batch_size=batch_size,
	shuffle=False,
)



# Load models

lsm_model = LSM(input_size=2 * 34 * 34)
lsm_path = "models/lsm_nmnist_model.pth"
lsm_model.load_state_dict(torch.load(lsm_path))
lsm_model.eval()

ff_model = FF(input_size=2 * 34 * 34)
ff_path = "models/ff_nmnist_model.pth"
ff_model.load_state_dict(torch.load(ff_path))
ff_model.eval()


def _per_sample_total_spikes(spike_record):
	spike_counts = spike_record.sum(dim=0)

	if spike_counts.dim() > 1:
		spike_counts = spike_counts.flatten(start_dim=1).sum(dim=1)

	return spike_counts


@torch.no_grad()
def evaluate_model(model, model_type, num_steps):
	weighted_correct = 0.0
	total = 0

	for frames, labels in test_loader:
		# frames: [B, T, 2, 34, 34]
		frames = frames.float()
		labels = labels.long()

		# optionally slice time dimension to evaluate shorter time windows
		frames_sliced = frames[:, :num_steps]

		# convert to [T, B, ...]
		spike_data = frames_sliced.permute(1, 0, 2, 3, 4)

		if model_type == "lsm":
			output = model(spike_data)

		elif model_type == "ff":
			# flatten spatial dims per timestep
			spike_data = spike_data.reshape(spike_data.size(0), spike_data.size(1), -1)
			spk_rec, mem_rec = model(spike_data)
			output = mem_rec[-1]

		else:
			raise ValueError(f"Unknown model_type: {model_type}")

		batch_accuracy = metrics.accuracy(output, labels)
		weighted_correct += batch_accuracy * labels.size(0)
		total += labels.size(0)

	return weighted_correct / total if total > 0 else 0.0


@torch.no_grad()
def collect_spike_counts(model, model_type, num_steps):
	all_labels = []
	all_counts = []

	for frames, labels in test_loader:
		frames = frames.float()
		labels = labels.long()

		frames_sliced = frames[:, :num_steps]
		spike_data = frames_sliced.permute(1, 0, 2, 3, 4)

		if model_type == "lsm":
			_, spike_record = model(spike_data, return_spikes=True)

		elif model_type == "ff":
			spike_data = spike_data.reshape(spike_data.size(0), spike_data.size(1), -1)
			_, _, spike_record = model(spike_data, return_spikes=True)

		else:
			raise ValueError(f"Unknown model_type: {model_type}")

		all_labels.append(labels.cpu())
		all_counts.append(_per_sample_total_spikes(spike_record).cpu())

	return torch.cat(all_labels), torch.cat(all_counts)


def main():
	lsm_acc_vals = []
	ff_acc_vals = []

	for num_steps in time_points:
		lsm_acc_vals.append(evaluate_model(lsm_model, "lsm", num_steps))
		ff_acc_vals.append(evaluate_model(ff_model, "ff", num_steps))

	spike_labels, lsm_spike_data = collect_spike_counts(
		lsm_model,
		"lsm",
		spike_count_steps,
	)
	_, ff_spike_data = collect_spike_counts(
		ff_model,
		"ff",
		spike_count_steps,
	)

	plot_acc_vs_time(time_points, lsm_acc_vals, ff_acc_vals)
	plot_spike_per_classification(
		spike_labels,
		lsm_spike_data,
		ff_spike_data,
		class_names=None,
	)


if __name__ == "__main__":
	main()
