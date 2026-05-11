import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.model import ParrotVAE

TEMPERATURE = 0.2

def generate_samples(csv_path, v_min, v_max, beta=1.0, num_samples=1, seq_len=400, latent_dim=5):
    model = ParrotVAE(sequence_length=seq_len, feature_dim=1, latent_dim=latent_dim)
    model.load_state_dict(torch.load("weights/parrot_weights.pth"))
    model.eval()

    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim) * TEMPERATURE
        synth = model.decoder(model.decoder_input(z).view(-1, 32, seq_len // 4)).squeeze(1).cpu().numpy()

    # Rescale and Compare
    unnormalized_synth = ((synth + 1) / 2) * (v_max - v_min) + v_min
    real_raw = pd.read_csv(csv_path)['Voltage_measured'].values[:seq_len]
    
    plot_comparison(real_raw, unnormalized_synth[0], beta)

def plot_comparison(real_seq, synthetic_seq, beta):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(synthetic_seq, color='#2563eb', label=f'Parroted (Beta={beta})')
    axes[1].plot(real_seq, color='#059669', label='Actual Trace')
    for ax in axes:
        ax.set_ylim(2.0, 4.5); ax.grid(True, alpha=0.3); ax.legend()
    plt.savefig(f"img/data_comparison_beta_{beta}.png")
    # print(f"Global comparison saved to img/data_comparison_beta_{beta}.png") # TODO add to logging output