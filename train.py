import torch
import torch.optim as optim
import os
import matplotlib.pyplot as plt
from src.model import ParrotVAE, parrot_loss
from eval.metrics import compute_mmd
from data.dataset import get_dataloader
from tqdm import tqdm

def train_parrot(csv_path, epochs, beta, batch_size, seq_len, latent_dim, lr, beta_warmup, show_pbar=True):
    dataloader = get_dataloader(csv_path, batch_size, seq_len)
    model = ParrotVAE(sequence_length=seq_len, feature_dim=1, latent_dim=latent_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    history = {"mse": [], "kld": [], "mmd": []}
    
    iterator = range(epochs)
    if show_pbar:
        iterator = tqdm(iterator, desc=f"Training", unit="epoch", leave=False)

    for epoch in iterator:
        current_beta = beta
        if beta_warmup > 0:
            current_beta = min(beta, beta * (epoch / beta_warmup))

        model.train()
        running_mse, running_kld = 0.0, 0.0
        
        for batch in dataloader:
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, mse, kld = parrot_loss(recon, batch, mu, logvar, beta=current_beta)
            loss.backward()
            optimizer.step()
            running_mse += mse.item()
            running_kld += kld.item()

        avg_mse = running_mse / len(dataloader)

        model.eval()
        with torch.no_grad():
            z = torch.randn(batch_size, latent_dim)
            synth = model.decoder(model.decoder_input(z).view(-1, 32, seq_len // 4))
            real = next(iter(dataloader))
            mmd_val = compute_mmd(real.squeeze(1), synth.squeeze(1))
            
        history["mse"].append(avg_mse)
        history["mmd"].append(mmd_val.item())

        if show_pbar:
            iterator.set_postfix({"MSE": f"{avg_mse:.4f}", "MMD": f"{mmd_val.item():.4f}", "Beta": f"{current_beta:.2f}"})

    torch.save(model.state_dict(), "weights/parrot_weights.pth")
    return {"min": dataloader.dataset.min_val, "max": dataloader.dataset.max_val, "history": history}