"""Segmentation model: pretrained ViT for scene-level semantics + full-resolution detail decoder.

Why this shape (see docs/research-log.md, section 1):
  * Some classes are specific object instances, so the semantic branch must see the whole
    image with global attention -> a self-supervised ViT (DINOv3, Simeoni et al. 2025;
    weights via timm) run on the full frame.
  * The labels are pixel-exact (a 1-px shift of the ground truth already costs 0.19 mIoU),
    so the output is produced at stride 1 by a U-Net style decoder that fuses the ViT
    features with a convolutional pyramid computed directly on the full-resolution image.

Outputs: full-resolution logits [B, 16, H, W] and auxiliary logits for 8x8-pixel cells.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NUM_CLASSES = 16


def conv_bn_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(conv_bn_relu(cin, cout, stride), conv_bn_relu(cout, cout))


class ResBlock(nn.Module):
    """Residual block of two 3x3 convolutions at constant width (optionally dilated)."""

    def __init__(self, ch, dilation=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
                                  nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return F.relu(x + self.body(x))


class UAVSegNet(nn.Module):
    def __init__(self, backbone="vit_base_patch16_dinov3.lvd1689m", pretrained=True, drop_path=0.1,
                 vit_scale=1.0, widths=(32, 64, 128, 192), dec=(256, 160, 96, 64), vit_dim=256,
                 cnn="", cnn_scale=2.0, cnn_level=2, refine=0, refine_width=64, freeze_base=False):
        super().__init__()
        self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0, dynamic_img_size=True, drop_path_rate=drop_path)
        n = len(self.vit.blocks)
        self.idx = [n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 1]
        self.patch = self.vit.patch_embed.patch_size[0]
        self.vit_scale = vit_scale
        d = self.vit.embed_dim
        self.vit_proj = nn.Sequential(nn.Conv2d(4 * d, vit_dim, 1, bias=False), nn.BatchNorm2d(vit_dim), nn.ReLU(inplace=True),
                                      conv_bn_relu(vit_dim, vit_dim))
        # optional pretrained CNN on the up-scaled image: with cnn_scale = 2 its stride 4 / 8 / 16 features
        # sit at stride 2 / 4 / 8 of the original image and feed the decoder next to the from-scratch pyramid
        # (cnn_level = 2).  With cnn_scale = 4 and cnn_level = 1 they sit at stride 1 / 2 / 4, so the last fusion
        # step - the one that decides the pixel-exact labels - also receives pretrained features.
        self.cnn, self.cnn_scale, self.cnn_level, c1, c2, c4, c8 = None, cnn_scale, cnn_level, 0, 0, 0, 0
        if cnn:
            self.cnn = timm.create_model(cnn, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2), drop_path_rate=drop_path)
            if cnn_level == 1:
                c1, c2, c4 = self.cnn.feature_info.channels()
            else:
                c2, c4, c8 = self.cnn.feature_info.channels()
        w1, w2, w4, w8 = widths
        self.s1 = Block(3, w1)
        self.s2 = Block(w1, w2, stride=2)
        self.s4 = Block(w2, w4, stride=2)
        self.s8 = Block(w4, w8, stride=2)
        d8, d4, d2, d1 = dec
        self.d8 = Block(vit_dim + w8 + c8, d8)
        self.d4 = Block(d8 + w4 + c4, d4)
        self.d2 = Block(d4 + w2 + c2, d2)
        self.d1 = Block(d2 + w1 + c1, d1)
        self.head = nn.Conv2d(d1, NUM_CLASSES, 1)
        self.aux = nn.Conv2d(d8, NUM_CLASSES, 1)
        # optional full-resolution refinement: `refine` residual blocks on [decoder features, stride-1 features,
        # image, first-pass probabilities]; it predicts a correction to the logits and starts as the identity
        # (zero-initialised last layer), so a trained model can be extended with --init.
        self.refine, self.freeze_base = None, freeze_base
        if refine > 0:
            blocks = [conv_bn_relu(d1 + w1 + 3 + NUM_CLASSES, refine_width)]
            blocks += [ResBlock(refine_width, dilation=(1, 2)[k % 2]) for k in range(refine)]
            self.refine = nn.Sequential(*blocks, nn.Conv2d(refine_width, NUM_CLASSES, 1))
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_base and self.refine is not None:              # frozen base: keep its BatchNorm / drop-path in eval mode
            for name, m in self.named_children():
                if name != "refine":
                    m.eval()
        return self

    def backbone_parameters(self):
        return self.vit.parameters()

    def forward(self, x):
        """x: normalised image [B, 3, H, W] with H, W multiples of 8."""
        if self.refine is None:
            return self.forward_base(x)[:2]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_base):
            logits, aux, d1, s1 = self.forward_base(x)
        r = torch.cat([d1, s1, x, logits.float().softmax(1).to(d1.dtype)], 1)
        for block in self.refine:                                     # full-resolution blocks: checkpoint each one to bound the memory
            r = checkpoint(block, r, use_reentrant=False) if self.training and r.requires_grad else block(r)
        return logits + r, aux

    def forward_base(self, x):
        h, w = x.shape[-2:]
        p = self.patch
        vh, vw = round(h * self.vit_scale / p) * p, round(w * self.vit_scale / p) * p
        xv = x if (vh, vw) == (h, w) else F.interpolate(x, size=(vh, vw), mode="bilinear", align_corners=False)
        feats = self.vit.forward_intermediates(xv, indices=self.idx, norm=True, output_fmt="NCHW", intermediates_only=True)
        v = self.vit_proj(torch.cat(feats, 1))
        s1 = self.s1(x)
        s2 = self.s2(s1)
        s4 = self.s4(s2)
        s8 = self.s8(s4)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        f1, f2, f4, f8 = [s1], [s2], [s4], [s8]
        if self.cnn is not None:
            xc = F.interpolate(x, scale_factor=self.cnn_scale, mode="bilinear", align_corners=False)
            ca, cb, cc = self.cnn(xc)
            if self.cnn_level == 1:
                f1.append(up(ca, s1)), f2.append(up(cb, s2)), f4.append(up(cc, s4))
            else:
                f2.append(up(ca, s2)), f4.append(up(cb, s4)), f8.append(up(cc, s8))
        d8 = self.d8(torch.cat([up(v, s8)] + f8, 1))
        d4 = self.d4(torch.cat([up(d8, s4)] + f4, 1))
        d2 = self.d2(torch.cat([up(d4, s2)] + f2, 1))
        d1 = self.d1(torch.cat([up(d2, s1)] + f1, 1))
        return self.head(d1), self.aux(d8), d1, s1


def build_model(a, pretrained=True, train=True):
    """Model from an argument dict (the `args` saved in every checkpoint)."""
    return UAVSegNet(a["backbone"], pretrained=pretrained, drop_path=a.get("drop_path", 0.1) if train else 0.0,
                     vit_scale=a.get("vit_scale", 1.0), cnn=a.get("cnn", ""), cnn_scale=a.get("cnn_scale", 2.0),
                     cnn_level=a.get("cnn_level", 2),
                     refine=a.get("refine", 0), refine_width=a.get("refine_width", 64),
                     freeze_base=bool(a.get("freeze_base", False)) and train)


def pad_to_multiple(x, m=16):
    """Replicate-pad bottom / right so that H and W are multiples of m; returns (padded, (H, W))."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w)


def predict_logits(model, x, flip=False):
    """Full-resolution logits for a normalised batch; with flip=True the log of the mean probability of x and its mirror."""
    def run(t):
        tp, (h, w) = pad_to_multiple(t)
        return model(tp)[0][..., :h, :w].float()
    out = run(x)
    if not flip:
        return out
    out2 = torch.flip(run(torch.flip(x, dims=[-1])), dims=[-1])
    return torch.log((out.softmax(1) + out2.softmax(1)) / 2 + 1e-8)
