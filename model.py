import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """SRCNN (Dong et al., TPAMI 2016).

    Patch extraction  : conv 9x9, 64 filters, ReLU
    Non-linear mapping: conv 5x5, 32 filters, ReLU  (paper: 9-5-5; f2=1 for 9-1-5)
    Reconstruction    : conv 5x5, 1 filter, linear
    Convolutions are valid (no padding): a 33x33 input yields a
    (33 - 16)^2 output for 9-5-5, matching the paper's training setup.
    """

    def __init__(self, n1=64, n2=32, f1=9, f2=5, f3=5, c=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(c, n1, f1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n1, n2, f2),
            nn.ReLU(inplace=True),
            nn.Conv2d(n2, c, f3),
        )
        self.init_weights()

    def init_weights(self):
        # Paper: Gaussian(0, 0.001) for weights, zero for biases
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.001)
                nn.init.zeros_(m.bias)

    @property
    def border(self):
        fs = [m.kernel_size[0] for m in self.modules() if isinstance(m, nn.Conv2d)]
        return (sum(fs) - len(fs)) // 2

    def forward(self, x):
        return self.features(x)

    def forward_padded(self, x):
        """Full-image inference: reflect-pad by the receptive-field radius."""
        b = self.border
        y = F.pad(x, (b, b, b, b), mode="reflect")
        return self.features(y)


if __name__ == "__main__":
    for (f1, f2, f3) in [(9, 5, 5), (9, 1, 5)]:
        m = SRCNN(64, 32, f1, f2, f3)
        n_params = sum(p.numel() for p in m.parameters())
        n_weights = sum(p.numel() for p in m.parameters() if p.dim() > 1)
        x = torch.randn(1, 1, 33, 33)
        print(f"{f1}-{f2}-{f3}: out {tuple(m(x).shape)}, weights={n_weights}, total={n_params}")
