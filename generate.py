import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.model import ParrotVAE

def plot_comparison(real_seq, synthetic_seq, beta):
    """
    Plots a side-by-side (or top-to-bottom) comparison of a single 
    real sequence vs. a generated synthetic sequence.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Top Plot: Parroted Data
    axes[0].plot(synthetic_seq, color='#2563eb', linewidth=2, label=f'Parroted (Beta={beta})')
    axes[0].set_title(f"Voltage_Parroted (Beta of {beta}) vs. Time Step")
    axes[0].set_ylabel("Voltage_Parroted (V)")
    axes[0].set_ylim(2.0, 4.5)  # Keeps the y-axis consistent with battery bounds
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend(loc="upper right")
    
    # Bottom Plot: Actual Data
    axes[1].plot(real_seq, color='#059669', linewidth=2, label='Actual Data')
    axes[1].set_title("Voltage_measured vs. Time Step")
    axes[1].set_xlabel("Time Step (Sequence Index)")
    axes[1].set_ylabel("Voltage_measured (V)")
    axes[1].set_ylim(2.0, 4.5)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig("img/data_comparison.png", dpi=300) # TODO verify image can be saved here
    plt.close()
    print("📊 Saved 'data_comparison.png'")

def generate_samples(csv_path, v_min, v_max, beta=1.0, num_samples=330, seq_len=100, latent_dim=5):
    # 1. Setup the architecture and load the weights
    model = ParrotVAE(sequence_length=seq_len, feature_dim=1, latent_dim=latent_dim)
    model.load_state_dict(torch.load("weights/parrot_weights.pth"))
    model.eval()

    # 2. Grab random coordinates in the latent space
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim)
        dec_in = model.decoder_input(z)
        dec_in = dec_in.view(-1, 32, seq_len // 4)
        synthetic_data = model.decoder(dec_in)
        
        # Squeeze out the channel dim -> shape becomes [num_samples, seq_len]
        synthetic_data = synthetic_data.squeeze(1).cpu().numpy()

    # 3. Dynamic Inverse Scaling (Uses passed variables, NO hardcoding!)
    unnormalized_data = ((synthetic_data + 1) / 2) * (v_max - v_min) + v_min

    # 4. Extract comparison sequences for the plot
    # We select the very first sequence [100 steps] of real and synthetic data
    real_df = pd.read_csv(csv_path)
    real_raw = real_df['Voltage_measured'].values
    
    # Get a single real window of sequence_length
    real_seq = real_raw[:seq_len]
    synthetic_seq = unnormalized_data[0] # The first generated sequence of sequence_length

    # 5. Format into a CSV for the user
    # Flattening sequences sequentially preserves chronological trace data
    flattened_stream = unnormalized_data.flatten()
    df_output = pd.DataFrame({'Voltage_Parroted': flattened_stream})
    
    output_path = "data/synthetic_battery_data.csv"
    df_output.to_csv(output_path, index=False)
    print(f"Success! Generated {len(flattened_stream)} data points to {output_path}")

    # Plot the comparison of the 100-step windows
    plot_comparison(real_seq, synthetic_seq, beta)

if __name__ == "__main__":
    # Test execution fallback
    generate_samples("data/B0005_discharge.csv", v_min=2.48, v_max=4.19)