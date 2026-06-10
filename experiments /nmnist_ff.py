import os
from pyexpat import model
import sys

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

import tonic
import tonic.transforms as transforms

from utils import metrics

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.ff import FF
from utils.visualisations import plot_loss
from utils.metrics import accuracy


class Trainer: 
	def __init__(self):
		self.batch_size = 64
		self.num_steps = 25
		self.learning_rate = 1e-3
		self.epochs = 10
		self.input_size = 2 * 34 * 34


	def get_dataset(self, num_steps):
		frame_transform = transforms.Compose([transforms.Denoise(filter_time=10000), transforms.ToFrame(sensor_size=tonic.datasets.NMNIST.sensor_size, n_time_bins=num_steps)])

		train_dataset = tonic.datasets.NMNIST(save_to="./data", train=True, transform=frame_transform)
		self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

		test_dataset = tonic.datasets.NMNIST(save_to="./data", train=False, transform=frame_transform)
		self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

		# sample_data, sample_target = train_dataset[0]


	def model(self):

		model = FF(input_size=self.input_size).to(self.device)
		self.criterion = nn.CrossEntropyLoss()
		self.optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)


	def train(self):

		self.loss_values = []

		for epoch in range(self.epochs):
			model.train()
			running_loss = 0.0

			for batch_idx, (spike_data, labels) in enumerate(self.train_loader):
				spike_data = spike_data.to(self.device).float()
				labels = labels.to(self.device).long()

				# [B, T, 2, 34, 34] -> [T, B, 2, 34, 34]
				spike_data = spike_data.permute(1, 0, 2, 3, 4)

				# Flatten each time step to match the FF linear input.
				spike_data = spike_data.reshape(spike_data.size(0), spike_data.size(1), -1)

				spk_rec, mem_rec = model(spike_data)

				# Use the final membrane state for classification.
				output = mem_rec[-1]
				loss = self.criterion(output, labels)

				self.optimizer.zero_grad()
				loss.backward()
				self.optimizer.step()

			
			print(f"Epoch {epoch} Loss: {loss.item()}")
			self.loss_values.append(loss.item())


	def evaluate(self):

		self.model.eval()
		total_acc = 0

		with torch.no_grad():
			for spike_data, labels in self.test_loader:
				spike_data = spike_data.float()
				labels = labels.long()

				# [B, T, 2, 34, 34] -> [T, B, 2, 34, 34]
				spike_data = spike_data.permute(1, 0, 2, 3, 4)
				spike_data = spike_data.reshape(spike_data.size(0), spike_data.size(1), -1)

				spk_rec, mem_rec = self.model(spike_data)
				output = mem_rec[-1]

				acc = metrics.accuracy(output, labels)
				total_acc += acc
				
		avg_acc = total_acc / len(self.test_loader)
		print(f"Test Accuracy: {avg_acc}")



if __name__ == "__main__":
	trainer = Trainer()
	trainer.get_dataset(trainer.num_steps)
	trainer.model()
	trainer.train()
	trainer.evaluate()
	plot_loss(trainer.loss_values)
	torch.save(trainer.model.state_dict(), "models/ff_nmnist_model.pth")

