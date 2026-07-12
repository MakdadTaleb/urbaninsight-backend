import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2D + BN + ReLU blocks"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net Architecture — FR-5
    Shadow Detection & Height Estimation
    مدرب على AISD + S-EO datasets
    """
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        # Encoder
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature * 2, feature, 2, 2))
            self.decoder.append(DoubleConv(feature * 2, feature))

        # Output
        self.output = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skip_connections = []

        # Encoder pass
        for layer in self.encoder:
            x = layer(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Decoder pass
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)
            skip = skip_connections[i // 2]

            # إذا الأبعاد مش متطابقة
            if x.shape != skip.shape:
                x = torch.nn.functional.interpolate(
                    x, size=skip.shape[2:]
                )

            x = torch.cat([skip, x], dim=1)
            x = self.decoder[i + 1](x)

        return torch.sigmoid(self.output(x))


def load_unet(weights_path: str = "ml/weights/unet_shadow.pth") -> UNet:
    """
    تحميل الموديل مع الـ weights
    TODO: حط الـ weights بـ ml/weights/ لما تكون جاهزة
    """
    model = UNet()
    try:
        model.load_state_dict(
            torch.load(weights_path, map_location="cpu")
        )
        model.eval()
        print("✅ U-Net loaded successfully")
    except FileNotFoundError:
        print("⚠️ U-Net weights not found — using untrained model")
    return model


def predict_shadow_mask(model: UNet, image_tensor: torch.Tensor) -> torch.Tensor:
    """
    تشغيل الموديل على صورة وإرجاع shadow mask
    Input:  [1, 3, H, W] tensor
    Output: [1, 1, H, W] mask (0.0 to 1.0)
    """
    with torch.no_grad():
        mask = model(image_tensor)
    return mask


def calculate_height_from_shadow(
    shadow_length: float,
    sun_elevation: float
) -> float:
    """
    حساب الارتفاع من طول الظل وزاوية الشمس — FR-5
    الارتفاع = طول الظل × tan(زاوية ارتفاع الشمس)
    """
    import math
    if sun_elevation <= 15:
        return 0.0  # زاوية صغيرة جداً — FR-5
    return shadow_length * math.tan(math.radians(sun_elevation))


def calculate_floors(height: float) -> int:
    """
    عدد الطوابق = الارتفاع ÷ 3م — FR-5
    """
    if height <= 0:
        return 0
    return max(1, round(height / 3))


def get_confidence_level(shadow_quality: float) -> str:
    """
    مستوى الثقة بناءً على جودة الظل — FR-5
    """
    if shadow_quality >= 0.80:
        return "high"
    elif shadow_quality >= 0.50:
        return "medium"
    return "low"