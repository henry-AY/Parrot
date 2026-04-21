import torch
import torch.nn as nn
import torch.nn.functional as F

class ParrotVAE(nn.Module):
    def __init__(self, sequence_length, feature_dim, latent_dim):
        """
        Initialize the Variational Autoencoder (VAE) used in this project.

        Define sequence length, feature, and latent dimensions to params. These are crucial, because they define the // TODO COMPLETE
        """
        super(ParrotVAE, self).__init__()

        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=feature_dim, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # Calculate the flattened size dynamitcally
        self.flattened_size = 32 * (sequence_length // 4)

        # The Latent Space outputs are Mean (mu) and Varianve (logvar)
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flattened_size, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flattened_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(in_channels=16, out_channels=feature_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
         enc_out = self.encoder(x)

         mu = self.fc_mu(enc_out)
         logvar = self.fc_logvar(enc_out)

         z = self.reparameterize(mu, logvar)

         dec_in = self.decoder_input(z)
         dec_in = dec_in.view(-1, 32, self.sequence_length // 4) # unflatten
         reconstruction = self.decoder(dec_in)

         return reconstruction, mu, logvar
    
def parrot_loss(recon_x, x, mu, logvar, beta=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')

    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + (beta * kld_loss), recon_loss, kld_loss