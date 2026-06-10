import torch
import torch.nn as nn

import snntorch as snn

class FF(nn.Module):

    def __init__(self, input_size=784, hidden_size=500, num_classes=10, beta=0.99):
        super().__init__()

        # Surrogate gradient
        spike_grad = snn.surrogate.fast_sigmoid()

        # Input layer
        self.input = nn.Linear(input_size, hidden_size)
        self.lif_in = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # Output layer
        self.output = nn.Linear(hidden_size, num_classes)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, spike_data, return_spikes=False):
        #forward pass 

        mem_in = self.lif_in.init_leaky()
        mem_out = self.lif_out.init_leaky()

        spk_out_rec = []
        mem_out_rec = []

        for t in range(spike_data.size(0)):

            cur_in = self.input(spike_data[t])
            spk_in, mem_in = self.lif_in(cur_in, mem_in)
            
            cur_out = self.output(spk_in)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)

            spk_out_rec.append(spk_out)
            mem_out_rec.append(mem_out)

        spk_out_rec = torch.stack(spk_out_rec)
        mem_out_rec = torch.stack(mem_out_rec)

        if return_spikes:
            return spk_out_rec, mem_out_rec, spk_out_rec

        return spk_out_rec, mem_out_rec



        