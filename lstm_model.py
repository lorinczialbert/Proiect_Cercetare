from torch import nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, latent_size=16):
        super().__init__()

        self.encoder = nn.LSTM(
            n_features,
            latent_size,
            batch_first=True
        )

        self.decoder = nn.LSTM(
            latent_size,
            32,
            batch_first=True
        )

        self.output_layer = nn.Linear(32, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)

        compressed = hidden[-1].unsqueeze(1)
        repeated = compressed.repeat(1, x.shape[1], 1)

        decoded, _ = self.decoder(repeated)

        return self.output_layer(decoded)