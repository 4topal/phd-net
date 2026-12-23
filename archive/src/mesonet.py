from __future__ import annotations

import torch
import torch.nn as nn

from phasefreq_net import count_parameters


class Meso4(nn.Module):

    def __init__(self, image_size: int = 224, num_classes: int = 1, dropout: float = 0.5) -> None:
        super().__init__()
        if image_size % 32 != 0:
            raise ValueError(f"image_size 32'nin tam katı olmalıdır (verilen={image_size}).")
        self.image_size = image_size

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(8),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 8, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(8),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=4, stride=4),
        )

        feat_hw = image_size // 32
        flat_dim = 16 * feat_hw * feat_hw
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat_dim, 16),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return self.classifier(x)


if __name__ == "__main__":
    print("=== mesonet.py (Meso-4 Baseline) Model Doğrulama ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_test = Meso4(image_size=224).to(dev)
    x_test = torch.rand(4, 3, 224, 224, device=dev)
    y_test = torch.tensor([[0.0], [1.0], [0.0], [1.0]], device=dev)
    logits = m_test(x_test)
    loss = nn.BCEWithLogitsLoss()(logits, y_test)
    loss.backward()
    assert m_test.conv1[0].weight.grad is not None, "Meso-4 conv1 gradyan almadı!"
    print(f"[OK] Meso-4 ileri/geri yayılım: çıktı={tuple(logits.shape)} | BCE={loss.item():.4f}")

    total_params, trainable_params = count_parameters(m_test)
    ref_params, _ = count_parameters(Meso4(image_size=256))
    print(f"[OK] count_parameters: 224x224={total_params:,} | eğitilebilir={trainable_params:,} | 256x256 referans={ref_params:,}")
    assert total_params > 0 and trainable_params > 0, "count_parameters pozitif değer döndürmeli!"

    del m_test, x_test, logits
    if dev.type == "cuda":
        torch.cuda.empty_cache()
