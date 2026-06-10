import os
import sys
from xml.parsers.expat import model

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

import snntorch as snn

import tonic
import tonic.transforms as transforms

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.lsm import LSM
from utils.visualisations import plot_loss
from utils import metrics

class Trainer:

	def __init__(self):
	
		self.batch_size = 64
		self.num_steps = 25
		self.learning_rate = 1e-3
		self.epochs = 10

		self.input_size = 2 * 34 * 34


	def get_dataset(self):
		frame_transform = transforms.Compose([
			transforms.Denoise(filter_time=10000),
			transforms.ToFrame(
				sensor_size=tonic.datasets.NMNIST.sensor_size,
				n_time_bins=self.num_steps,
			),
		])

		self.train_dataset = tonic.datasets.NMNIST(save_to="./data", train=True, transform=frame_transform)
		self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,)
		
		self.test_dataset = tonic.datasets.NMNIST(save_to="./data", train=False, transform=frame_transform)
		self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

		# sample_data, sample_target = self.train_dataset[0]

		# print("\nSample shape BEFORE batching:")
		# print(sample_data.shape)


	def model(self):
		model = LSM(input_size=self.input_size)

		for param in model.input.parameters():
			param.requires_grad = False

		for param in model.lif.parameters():
			param.requires_grad = False

		self.criterion = nn.CrossEntropyLoss()
		self.optimizer = torch.optim.Adam(model.readout.parameters(), lr=self.learning_rate)

	def train(self):

		self.loss_values = []

		for epoch in range(self.epochs):
			model.train()

			for batch_idx, (spike_data, labels) in enumerate(self.train_loader):
				spike_data = spike_data.float()
				labels = labels.long()

				# [B, T, 2, 34, 34] -> [T, B, 2, 34, 34]
				spike_data = spike_data.permute(1, 0, 2, 3, 4)

				output = model(spike_data)
				loss = self.criterion(output, labels)

				self.optimizer.zero_grad()
				loss.backward()
				self.optimizer.step()

			print(f"Epoch {epoch} Loss: {loss.item()}")
			self.loss_values.append(loss.item())



	def evaluate(self):
		model.eval()
		total_acc = 0

		with torch.no_grad():
			for spike_data, labels in self.test_loader:
				spike_data = spike_data.float()
				labels = labels.long()

				# [B, T, 2, 34, 34] -> [T, B, 2, 34, 34]
				spike_data = spike_data.permute(1, 0, 2, 3, 4)

				output = model(spike_data)
				acc = metrics.accuracy(output, labels)
				total_acc += acc
				
		avg_acc = total_acc / len(self.test_loader)
		print(f"Test Accuracy: {avg_acc}")
		# self.model.eval()


if __name__ == "__main__":
	trainer = Trainer()
	trainer.get_dataset()
	trainer.model()
	trainer.train()
	trainer.evaluate()
	plot_loss(trainer.loss_values)
	torch.save(trainer.model.state_dict(), "models/lsm_nmnist_model.pth")

