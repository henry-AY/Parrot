import torch
import torch.optim as optim
import os
import matplotlib.pyplot as plt
from src.model import ParrotVAE, parrot_loss
from eval.metrics import compute_mmd
from data.dataset import get_dataloader

def train_parrot(csv_path="data/B0005_discharge.csv", epochs=20, beta=1.0):
    # Synchronized Hyperparameters
    EPOCHS, BATCH_SIZE, SEQ_LEN = epochs, 8, 400 
    LATENT_DIM, LR = 5, 0.001
    
    os.makedirs("img", exist_ok=True)
    dataloader = get_dataloader(csv_path, BATCH_SIZE, SEQ_LEN)
    model = ParrotVAE(sequence_length=SEQ_LEN, feature_dim=1, latent_dim=LATENT_DIM)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    history = {"mse": [], "kld": [], "mmd": []}

    for epoch in range(EPOCHS):
        model.train()
        running_mse, running_kld = 0.0, 0.0
        
        for batch in dataloader:
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, mse, kld = parrot_loss(recon, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            running_mse += mse.item(); running_kld += kld.item()

        # Evaluate Fidelity
        model.eval()
        with torch.no_grad():
            z = torch.randn(BATCH_SIZE, LATENT_DIM)
            synth = model.decoder(model.decoder_input(z).view(-1, 32, SEQ_LEN // 4))
            
            real = next(iter(dataloader))
            mmd_val = compute_mmd(real.squeeze(1), synth.squeeze(1))
            
        history["mse"].append(running_mse / len(dataloader))
        history["mmd"].append(mmd_val.item())
        print(f"Epoch [{epoch+1}/{EPOCHS}] | MSE: {history['mse'][-1]:.2f} | MMD: {mmd_val.item():.6f}")

    torch.save(model.state_dict(), "weights/parrot_weights.pth")
    plot_convergence(history)
    return {"min": dataloader.dataset.min_val, "max": dataloader.dataset.max_val}

def plot_convergence(history):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["mse"], label="MSE (Mimicry)"); ax[0].legend()
    ax[1].plot(history["mmd"], color='orange', label="MMD (Fidelity)"); ax[1].legend()
    plt.savefig("img/research_convergence.png")