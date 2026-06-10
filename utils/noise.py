import torch


def add_gaussian_noise(images, noise_std=0.2):
    #add noise to input images 
    noise = torch.randn_like(images) * noise_std
    noisy_images = images + noise
    noisy_images = torch.clamp(noisy_images, 0.0, 1.0)

    return noisy_images