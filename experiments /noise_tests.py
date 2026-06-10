import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from snntorch import spikegen

import os, sys

from utils import metrics
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.lsm import LSM
from models.ff import FF

from utils.noise import add_gaussian_noise
from utils.visualisations import plot_acc_vs_noise


class noise_tests:
    def __init__(self):
        self.batch_size = 128
        self.num_steps = 25

        self.noise_levels = [0.0, 0.1, 0.2, 0.3]


    def get_data(self):
        transform = transforms.Compose([transforms.ToTensor()])

        test_dataset = datasets.MNIST(root="./data",train=False, download=True, transform=transform)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)


    def models(self):
        self.lsm_model = LSM()
        self.lsm_model.load_state_dict(torch.load("models/lsm_model.pth"))

        self.lsm_model.eval()


        self.ff_model = FF()
        self.ff_model.load_state_dict(torch.load("models/ff_model.pth"))

        self.ff_model.eval()


    def evaluate_model(self, model, model_type, noise_std):

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in self.test_loader:

                images = images
                labels = labels

                # Add noise
                images = add_gaussian_noise(images, noise_std=noise_std)

                # Flatten images
                images = images.view(images.size(0), -1)

                # LSM
                if model_type == "lsm":

                    spike_data = spikegen.rate(images, num_steps=self.num_steps)
                    output = model(spike_data)

                
                # FF
                elif model_type == "ff":

                    spike_data = spikegen.latency(images, num_steps=self.num_steps, normalize=True)
                    spk_rec, mem_rec = model(spike_data)
                    output = spk_rec[-1]

                
                # Accuracy
                acc = metrics.accuracy(output, labels)
                total_acc += acc

        acc = total_acc / len(self.test_loader)
       
        return acc


    def run_tests(self):
        lsm_acc_vals = []
        ff_acc_vals = []

        for noise_std in self.noise_levels:

            lsm_acc = self.evaluate_model(self.lsm_model, "lsm", noise_std)
            lsm_acc_vals.append(lsm_acc)

            ff_acc = self.evaluate_model(self.ff_model, "ff", noise_std)
            ff_acc_vals.append(ff_acc)

            print(f"Noise STD: {noise_std}")
            print(f"LSM Accuracy: {lsm_acc}%")
            print(f"FF Accuracy:  {ff_acc}%")
            print("-----------------------------")

if __name__ == "__main__":
    noise_tester = noise_tests()
    noise_tester.get_data()
    noise_tester.models()
    noise_tester.evaluate_model()
    noise_tester.run_tests()
    
    plot_acc_vs_noise(noise_tester.noise_levels, noise_tester.lsm_acc_vals, noise_tester.ff_acc_vals)