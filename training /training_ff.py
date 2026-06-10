import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from snntorch import spikegen

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.ff import FF
from utils.visualisations import plot_loss
from utils import metrics

class Trainer:
    def __init__(self):
        # Hyperparameters
        self.batch_size = 64
        self.num_steps = 25
        self.learning_rate = 1e-3
        self.epochs = 10

        # not hyperparameters
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loss_values = []

    def get_data(self):
        transform = transforms.Compose([transforms.ToTensor()])
        # training data 
        train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        # test data 
        test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)


    def model(self):

        model = FF()
        self.model = model

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def train(self):

        for epoch in range(self.epochs):

            self.model.train()
            running_loss = 0

            for batch_idx, (images, labels) in enumerate(self.train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                images = images.view(images.size(0), -1)
            
                spike_data = spikegen.latency(images, num_steps=self.num_steps, normalize=True)
                # Forward pass
                spk_rec, mem_rec = self.model(spike_data)

                # output = mem_rec[-1]
                output = spk_rec[-1]
                # output = self.model(spike_data)
                loss = self.criterion(output, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                # running_loss += loss.item()

            
            print(f"Epoch {epoch} Loss: {loss.item()}")
            self.loss_values.append(loss.item())


    def evaluate(self):
        self.model.eval()

        total_acc = 0

        with torch.no_grad():

            for images, labels in self.test_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                images = images.view(images.size(0), -1)

                spike_data = spikegen.latency(images, num_steps=self.num_steps, normalize=True)

                spk_rec, mem_rec = self.model(spike_data)
                output = mem_rec[-1]
                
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

    torch.save(trainer.model.state_dict(), "models/ff_model.pth")