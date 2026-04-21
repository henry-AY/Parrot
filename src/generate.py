import torch
import pandas as pd
import numpy as np
from model import ParrotVAE

def generate_samples(num_samples=100, seq_len=100, latent_dim=5):
    # 1. Setup the architecture and load the "Brain"
    model = ParrotVAE(sequence_length=seq_len, feature_dim=1, latent_dim=latent_dim)
    model.load_state_dict(torch.load("weights/parrot_weights.pth"))
    model.eval()

    # 2. THE MAGIC: Sampling from the Latent Space
    # Instead of encoding data, we just grab random points from a Normal Distribution
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim)
        
        # Pass Z through the Decoder only
        dec_in = model.decoder_input(z)
        dec_in = dec_in.view(-1, 32, seq_len // 4)
        synthetic_data = model.decoder(dec_in)
        
        # Result shape: [num_samples, 1, seq_len]
        synthetic_data = synthetic_data.squeeze(1).cpu().numpy()

    # 3. Dynamic Inverse Scaling (The "Anti-Lying" Math)
    # FOR YOUR PAPER: We must use the exact bounds from the training set
    # Let's assume these were your detected bounds from the NASA set:
    v_min, v_max = 2.48, 4.19 
    
    # Scale from [-1, 1] back to [v_min, v_max]
    unnormalized_data = ((synthetic_data + 1) / 2) * (v_max - v_min) + v_min
    
    # 4. Format into a CSV
    # We'll flatten the windows into a long stream for the user
    flattened_stream = unnormalized_data.flatten()
    df_output = pd.DataFrame({'Voltage_Parroted': flattened_stream})
    
    output_path = "data/synthetic_battery_data.csv"
    df_output.to_csv(output_path, index=False)
    print(f"Success! Generated {len(flattened_stream)} data points to {output_path}")

if __name__ == "__main__":
    generate_samples()