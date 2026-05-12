import torch
import torch.optim as optim
import os
import matplotlib.pyplot as plt
from src.model import ParrotVAE, parrot_loss
from eval.metrics import compute_mmd
from data.dataset import get_dataloader
from tqdm import tqdm

def train_parrot(csv_path="data/B0005_discharge.csv", epochs=20, beta=1.0):
    # Synchronized Hyperparameters
    EPOCHS, BATCH_SIZE, SEQ_LEN = epochs, 8, 400 
    LATENT_DIM, LR = 5, 0.001
    
    os.makedirs("img", exist_ok=True)
    dataloader = get_dataloader(csv_path, BATCH_SIZE, SEQ_LEN)
    model = ParrotVAE(sequence_length=SEQ_LEN, feature_dim=1, latent_dim=LATENT_DIM)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    history = {"mse": [], "kld": [], "mmd": []}

    with tqdm(range(EPOCHS), desc=f"Training (Beta={beta})", unit="epoch") as pbar:
        for epoch in pbar:
            model.train()
            running_mse, running_kld = 0.0, 0.0
            
            for batch in dataloader:
                optimizer.zero_grad()
                recon, mu, logvar = model(batch)
                loss, mse, kld = parrot_loss(recon, batch, mu, logvar, beta=beta)
                loss.backward()
                optimizer.step()
                running_mse += mse.item()
                running_kld += kld.item()

            # Define avg_mse here so pbar can see it
            avg_mse = running_mse / len(dataloader)

            # Evaluate Fidelity
            model.eval()
            with torch.no_grad():
                z = torch.randn(BATCH_SIZE, LATENT_DIM)
                # Ensure the view math matches your SEQ_LEN // 4 logic
                synth = model.decoder(model.decoder_input(z).view(-1, 32, SEQ_LEN // 4))
                real = next(iter(dataloader))
                mmd_val = compute_mmd(real.squeeze(1), synth.squeeze(1))
                
            history["mse"].append(avg_mse)
            history["mmd"].append(mmd_val.item())

            # Update progress bar
            pbar.set_postfix({
                "MSE": f"{avg_mse:.4f}",
                "MMD": f"{mmd_val.item():.6f}"
            })

    torch.save(model.state_dict(), "weights/parrot_weights.pth")
    plot_convergence(history)
    return {"min": dataloader.dataset.min_val, "max": dataloader.dataset.max_val, "history": history}

def plot_convergence(history):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot MSE (Reconstruction Loss)
    ax[0].plot(history["mse"], color='#2563eb', linewidth=2, label="MSE (Mimicry)")
    ax[0].set_title("Reconstruction Convergence", fontsize=12, fontweight='bold')
    ax[0].set_xlabel("Training Epochs")
    ax[0].set_ylabel("Mean Squared Error (Normalized)")
    ax[0].grid(True, linestyle='--', alpha=0.6)
    ax[0].legend()
    
    # Plot MMD (Statistical Distribution)
    ax[1].plot(history["mmd"], color='orange', linewidth=2, label="MMD Score")
    ax[1].set_title("Statistical Fidelity (MMD)", fontsize=12, fontweight='bold')
    ax[1].set_xlabel("Training Epochs")
    ax[1].set_ylabel("MMD Distance Score")
    ax[1].grid(True, linestyle='--', alpha=0.6)
    ax[1].legend()
    
    plt.tight_layout()
    plt.savefig("img/research_convergence.png", dpi=300)
    # print("Updated research_convergence.png with labeled axes.") # TODO add to logging output, also make sure that there's one for each beta.