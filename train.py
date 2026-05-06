import torch
import torch.optim as optim
from src.model import ParrotVAE, parrot_loss
from eval.metrics import compute_mmd
from data.dataset import get_dataloader
import matplotlib.pyplot as plt

def train_parrot(csv_path="data/B0005_discharge.csv", epochs=20, beta=1.0):
    # Hyperparamaters
    EPOCHS = epochs
    BATCH_SIZE = 32
    SEQ_LEN = 100
    LATENT_DIM = 5
    BETA = beta
    LR = 0.001
    
    # Data and Model setup
    dataloader = get_dataloader(csv_path, batch_size=BATCH_SIZE, sequence_length=SEQ_LEN, feature_col='Voltage_measured') # TODO make this dynamic
    
    model = ParrotVAE(sequence_length=SEQ_LEN, feature_dim=1, latent_dim=LATENT_DIM)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Storage for Paper Plotting
    history = {"total_loss": [], "mse": [], "kld": [], "mmd": []}

    print(f"🚀 Training Phil: Parrot on {csv_path}")
    print(f"Parameters: Beta={BETA}, Latent_Dim={LATENT_DIM}")

    for epoch in range(EPOCHS):
        model.train()
        running_mse = 0
        running_kld = 0
        
        for batch in dataloader:
            optimizer.zero_grad()
            
            # Forward Pass
            recon_batch, mu, logvar = model(batch)
            
            # Loss calculation
            loss, mse, kld = parrot_loss(recon_batch, batch, mu, logvar, beta=BETA)
            
            loss.backward()
            optimizer.step()
            
            running_mse += mse.item()
            running_kld += kld.item()

        # Every epoch, let's see how well the 'Parrot' mimics a random batch
        model.eval()
        with torch.no_grad():
            # Sample from the Latent Space (Standard Normal)
            z_sample = torch.randn(BATCH_SIZE, LATENT_DIM)
            # Pass through Decoder only
            dec_in = model.decoder_input(z_sample)
            dec_in = dec_in.view(-1, 32, SEQ_LEN // 4)
            synthetic_samples = model.decoder(dec_in)
            
            # Pick a real batch for comparison
            real_sample = next(iter(dataloader))
            
            # Flatten for MMD calculation: [Batch, Seq_Len]
            mmd_val = compute_mmd(real_sample.squeeze(1), synthetic_samples.squeeze(1))
            
        # Logging
        avg_mse = running_mse / len(dataloader)
        avg_kld = running_kld / len(dataloader)
        history["mse"].append(avg_mse)
        history["kld"].append(avg_kld)
        history["mmd"].append(mmd_val.item())

        print(f"Epoch [{epoch+1}/{EPOCHS}] | MSE: {avg_mse:.2f} | KLD: {avg_kld:.2f} | MMD: {mmd_val.item():.6f}")

    torch.save(model.state_dict(), "weights/parrot_weights.pth")
    print("\nTraining Complete. Weights saved.")
    
    plot_convergence(history) # Convergence Plot

    return {"min": dataloader.dataset.min_val, "max": dataloader.dataset.max_val}

def plot_convergence(history):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["mse"], label="Reconstruction (MSE)")
    plt.title("Mimicry Error")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history["mmd"], label="MMD Score", color='orange')
    plt.title("Statistical Fidelity (MMD)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("img/research_convergence.png") # TODO verify folder exists / can be created
    print("Research plot saved as 'research_convergence.png'")

if __name__ == "__main__":
    train_parrot()