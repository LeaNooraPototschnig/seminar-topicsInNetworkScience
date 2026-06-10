import torch
import torch.nn as nn

import snntorch as snn


class LSM(nn.Module):

    def __init__(self, input_size=784, reservoir_size=500, num_classes=10, beta=0.9):
        super().__init__()

        # init layers 
        self.input = nn.Linear(input_size, reservoir_size)
        self.reservoir = snn.RLeaky(beta=beta, linear_features=reservoir_size)
        self.readout = nn.Linear(reservoir_size, num_classes)

    def forward(self, spike_data, return_spikes=False):
        # forward pass 

        spk, membrane_state = self.reservoir.init_rleaky()
        spike_record = []

        for t in range(spike_data.size(0)):
            current_input = spike_data[t]

            if current_input.dim() > 2:
                current_input = current_input.flatten(start_dim=1)

            current = self.input(current_input)
            spk, membrane_state = self.reservoir(current, spk=spk, mem=membrane_state)
            spike_record.append(spk)

        spike_record = torch.stack(spike_record)

        # final membrane state for readout (preserves temporal dynamics hopefully)
        reservoir_state = membrane_state
        output = self.readout(reservoir_state)

        if return_spikes:
            return output, spike_record

        return output