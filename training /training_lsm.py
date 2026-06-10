from pyexpat import model

import snntorch as snn
from snntorch.spikevision import spikedata
import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.lsm import LSM

from utils.encoding import rate_encode
import utils.metrics as metrics

from utils.visualisations import plot_loss

class Trainer:
    def __init__(self):
        # Hyperparameters
        self.batch_size = 64
        self.num_steps = 25
        self.learning_rate = 1e-3
        self.epochs = 10

        # not hyperparameters
        self.loss_values = []

    def get_data(self):
        transform = transforms.Compose([transforms.ToTensor()])
        # Training data
        train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        # Test data 
        test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size)

        self.train_loader = train_loader
        self.test_loader = test_loader

    def model(self):
        self.model = LSM()

        # make sure that only the readout layer is trained
        for param in self.model.input.parameters():
            param.requires_grad = False

        for param in self.model.lif.parameters():
            param.requires_grad = False

        self.model.criterion = nn.CrossEntropyLoss()

        self.model.optimizer = torch.optim.Adam(self.model.readout.parameters(), lr=self.learning_rate)
        
    def train(self):

        for epoch in range(self.epochs):
            self.model.train()

            for images, labels in self.train_loader:
                images = images.view(images.size(0), -1)
                
                spike_data = rate_encode(images, num_steps=self.num_steps)
                output = self.model(spike_data)
                loss = self.model.criterion(output, labels)
                self.model.optimizer.zero_grad()
                loss.backward()
                self.model.optimizer.step()


            print(f"Epoch {epoch} Loss: {loss.item()}")
            self.loss_values.append(loss.item())

    def evaluate(self):
    
        self.model.eval()
        total_acc = 0

        with torch.no_grad():
            for images, labels in self.test_loader:

                images = images.view(images.size(0), -1)
                spike_data = rate_encode(images, num_steps=self.num_steps)
                output = self.model(spike_data)

                acc = metrics.accuracy(output, labels)
                total_acc += acc

        avg_acc = total_acc / len(self.test_loader)
        print(f"Test Accuracy: {avg_acc:.4f}")

        self.model.eval()

if __name__ == "__main__":
    trainer = Trainer()
    trainer.get_data()
    trainer.model()
    trainer.train()
    trainer.evaluate()
    plot_loss(trainer.loss_values)

    torch.save(trainer.model.state_dict(), "models/lsm_model.pth")


