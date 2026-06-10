import torch
from snntorch import spikegen


def rate_encode(images, num_steps=25):
    spike_data = spikegen.rate(images, num_steps=num_steps)
    return spike_data

def ttfs_encode(images, num_steps=25):
    spike_data = spikegen.latency(images, num_steps=num_steps, normalize=True)
    return spike_data