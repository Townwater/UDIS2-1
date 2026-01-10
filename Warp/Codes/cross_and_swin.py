import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ResNet50Encoder(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()

        # 載入 ImageNet Pretrained 模型
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        # 移除 avgpool + fc，只保留 CNN 主體
        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,   # → (B, 2048, H/32, W/32)
        )

        # 將 2048-D channel 壓到 embed_dim
        self.fc = nn.Linear(2048, embed_dim)

    def forward(self, x, mask):
        # CNN 特徵
        feat = self.backbone(x)              # (B, 2048, H/32, W/32)
        _,_,h,w = feat.shape
        if mask is not None:
            mask = mask.to('cuda')
            mask_feat = F.interpolate(
                mask,   
                size=(h, w),
                mode='nearest'
            )
            feat = (feat * mask_feat).sum(dim=(2,3)) / mask_feat.sum(dim=(2,3))
        else:
            feat = F.adaptive_avg_pool2d(feat, 1)  # (B, 2048, 1, 1)
            feat = feat.view(feat.size(0), -1)     # (B, 2048)

        # 映射到 embedding
        feat = self.fc(feat)                  # (B, embed_dim)

        # Normalize 做 cosine-friendly
        feat = F.normalize(feat, dim=1)

        return feat
