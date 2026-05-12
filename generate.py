import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.model import ParrotVAE

TEMPERATURE = 0.2

def generate_samples(csv_path, v_min, v_max, history, beta=1.0, num_samples=1, seq_len=400, latent_dim=5):
    model = ParrotVAE(sequence_length=seq_len, feature_dim=1, latent_dim=latent_dim)
    model.load_state_dict(torch.load("weights/parrot_weights.pth"))
    model.eval()

    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim) * TEMPERATURE
        synth = model.decoder(model.decoder_input(z).view(-1, 32, seq_len // 4)).squeeze(1).cpu().numpy()

    # Rescale and Compare
    unnormalized_synth = ((synth + 1) / 2) * (v_max - v_min) + v_min
    real_raw = pd.read_csv(csv_path)['Voltage_measured'].values[:seq_len]
    
    plot_comparison(real_raw, unnormalized_synth[0], beta, history)

def plot_comparison(real_seq, synthetic_seq, beta, history):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Voltage Comparison
    ax_synth = axes[0, 0]
    ax_real = axes[0, 1]
    
    ax_synth.plot(synthetic_seq, color='#2563eb', label=f'Parroted (Beta={beta})')
    ax_synth.set_title("Synthetic Output")
    
    ax_real.plot(real_seq, color='#059669', label='Actual Trace')
    ax_real.set_title("Empirical Ground Truth")

    for ax in [ax_synth, ax_real]:
        ax.set_ylim(2.0, 4.5)
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Add the Stats Box to the Synthetic plot
    final_mse = history["mse"][-1]
    final_mmd = history["mmd"][-1]
    stats_text = (f"Beta: {beta}\n"
                  f"Final MSE: {final_mse:.4f}\n"
                  f"Final MMD: {final_mmd:.6f}")
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    ax_synth.text(0.95, 0.05, stats_text, transform=ax_synth.transAxes, fontsize=9,
                 verticalalignment='bottom', horizontalalignment='right', bbox=props, family='monospace')

    # Convergence Curves
    axes[1, 0].plot(history["mse"], color='#2563eb', label="MSE (Mimicry)")
    axes[1, 0].set_title("Reconstruction Loss")
    axes[1, 0].set_xlabel("Epochs")
    
    axes[1, 1].plot(history["mmd"], color='orange', label="MMD (Fidelity)")
    axes[1, 1].set_title("Distribution Alignment")
    axes[1, 1].set_xlabel("Epochs")

    for ax in [axes[1, 0], axes[1, 1]]:
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(f"img/report_beta_{beta}.png", dpi=300)
    plt.close()