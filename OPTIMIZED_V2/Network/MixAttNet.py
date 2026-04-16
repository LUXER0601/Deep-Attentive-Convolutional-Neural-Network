"""
MixAttNet - Arquitectura original del paper Dou et al. 2021
"3D Attention-Guided Multi-Scale Residual Network for Brain MRI Segmentation"
Adaptada para segmentación multiclase (5 regiones).

NOTA: Esta es una copia del archivo original Network/MixAttNet.py
      para mantener la estructura del proyecto optimizado independiente.
"""
import torch
from torch import nn
from torch.nn import functional as F


def convolution_block(in_chan, out_chan, ksize=3, pad=1, stride=1, bias=False):
    """
    Convolution Block: Conv3D + BatchNorm + PReLU
    Arquitectura original sin group convolutions.
    """
    return nn.Sequential(
        nn.Conv3d(in_chan, out_chan, kernel_size=ksize, padding=pad, stride=stride, bias=bias),
        nn.BatchNorm3d(out_chan),
        nn.PReLU()
    )


def up_sample3d(x, t, mode="trilinear"):
    """
    3D Up Sampling
    """
    return F.interpolate(x, t.size()[2:], mode=mode, align_corners=False)


class ResStage(nn.Module):
    """
    3D Residual Stage - Arquitectura original sin group convolutions.
    """
    def __init__(self, in_chan, out_chan, stride=1):
        super(ResStage, self).__init__()
        self.conv1 = convolution_block(in_chan, out_chan, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_chan, out_chan, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_chan)
        )
        self.non_linear = nn.PReLU()
        self.down_sample = nn.Sequential(
            nn.Conv3d(in_chan, out_chan, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm3d(out_chan)
        )

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        shortcut = self.down_sample(x)
        out = self.non_linear(out + shortcut)

        return out


def down_stage(in_chan, out_chan):
    """
    Downsampling stage: 1x1 conv + BN + PReLU
    """
    return nn.Sequential(
        nn.Conv3d(in_chan, out_chan, kernel_size=1, bias=False),
        nn.BatchNorm3d(out_chan),
        nn.PReLU()
    )


class MixBlock(nn.Module):
    def __init__(self, in_chan, out_chan):
        super(MixBlock, self).__init__()
        self.conv1 = nn.Conv3d(in_chan, out_chan // 4, 3, padding=1, bias=False)
        self.conv3 = nn.Conv3d(in_chan, out_chan // 4, 5, padding=2, bias=False)
        self.conv5 = nn.Conv3d(in_chan, out_chan // 4, 7, padding=3, bias=False)
        self.conv7 = nn.Conv3d(in_chan, out_chan // 4, 9, padding=4, bias=False)
        self.bn1 = nn.BatchNorm3d(out_chan // 4)
        self.bn3 = nn.BatchNorm3d(out_chan // 4)
        self.bn5 = nn.BatchNorm3d(out_chan // 4)
        self.bn7 = nn.BatchNorm3d(out_chan // 4)
        self.nonlinear = nn.PReLU()

    def forward(self, x):
        k1 = self.bn1(self.conv1(x))
        k3 = self.bn3(self.conv3(x))
        k5 = self.bn5(self.conv5(x))
        k7 = self.bn7(self.conv7(x))
        return self.nonlinear(torch.cat((k1, k3, k5, k7), dim=1))


def _SplitChannels(channels, num_groups):
    split_channels = [channels//num_groups for _ in range(num_groups)]
    split_channels[0] += channels - sum(split_channels)
    return split_channels


class FastMixBlock(nn.Module):
    """
    modified from https://github.com/romulus0914/MixNet-PyTorch/blob/master/mixnet.py
    """
    def __init__(self, in_chan, out_chan):
        super(FastMixBlock, self).__init__()
        kernel_size = [1, 3, 5, 7]
        self.num_groups = len(kernel_size)
        self.split_in_channels = _SplitChannels(in_chan, self.num_groups)
        self.split_out_channels = _SplitChannels(out_chan, self.num_groups)

        self.grouped_conv = nn.ModuleList()
        for i in range(self.num_groups):
            self.grouped_conv.append(
                nn.Sequential(
                    nn.Conv3d(
                        self.split_in_channels[i],
                        self.split_out_channels[i],
                        kernel_size[i],
                        stride=1,
                        padding=(kernel_size[i] - 1) // 2,
                        bias=True
                    ),
                    nn.BatchNorm3d(self.split_out_channels[i]),
                    nn.PReLU()
                )
            )

    def forward(self, x):
        if self.num_groups == 1:
            return self.grouped_conv[0](x)

        x_split = torch.split(x, self.split_in_channels, dim=1)
        x = [conv(t) for conv, t in zip(self.grouped_conv, x_split)]
        x = torch.cat(x, dim=1)

        return x
    

class Attention(nn.Module):
    """
    Attention module con FastMixBlock - Arquitectura original sin group convolutions.
    """
    def __init__(self, in_chan, out_chan):
        super(Attention, self).__init__()
        self.mix1 = FastMixBlock(in_chan, out_chan)
        self.conv1 = nn.Conv3d(out_chan, out_chan, kernel_size=1)
        self.mix2 = FastMixBlock(out_chan, out_chan)
        self.conv2 = nn.Conv3d(out_chan, out_chan, kernel_size=1)
        self.norm1 = nn.BatchNorm3d(out_chan)
        self.norm2 = nn.BatchNorm3d(out_chan)
        self.relu = nn.PReLU()

    def forward(self, x):
        shortcut = x
        mix1 = self.conv1(self.mix1(x))
        mix2 = self.mix2(mix1)
        att_map = torch.sigmoid(self.conv2(mix2))
        out = self.norm1(x*att_map) + self.norm2(shortcut)
        return self.relu(out), att_map


def out_stage(in_chan, out_chan, num_outputs=1):
    """
    Output stage - Arquitectura original sin group convolutions.
    """
    return nn.Sequential(
        nn.Conv3d(in_chan, out_chan, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_chan),
        nn.PReLU(),
        nn.Conv3d(out_chan, num_outputs, kernel_size=1)
    )


class MixAttNet(nn.Module):
    """
    MixAttNet - Arquitectura ORIGINAL del paper Dou et al. 2021
    
    Canales originales: 16 -> 32 -> 64 -> 128
    Sin group convolutions (como en el paper).
    Adaptada para num_outputs clases (default=5 para segmentación multiclase).
    
    Parámetros:
        in_ch: canales de entrada (default=1 para IRM)
        base_ch: canales base (default=16)
        num_classes: número de clases de salida (default=5)
        num_outputs: alias para num_classes (compatibilidad)
    """
    def __init__(self, in_ch=1, base_ch=16, num_classes=5, num_outputs=None):
        super(MixAttNet, self).__init__()
        
        # Compatibilidad con ambos nombres de parámetro
        if num_outputs is not None:
            num_classes = num_outputs
        
        self.num_classes = num_classes

        # Canales ORIGINALES del paper
        c1 = base_ch       # 16
        c2 = base_ch * 2   # 32
        c3 = base_ch * 4   # 64
        c4 = base_ch * 8   # 128

        self.init_block = convolution_block(in_ch, c1)

        # Encoder
        self.enc1 = ResStage(c1, c1, 1)
        self.enc2 = ResStage(c1, c2, 2)
        self.enc3 = ResStage(c2, c3, 2)
        self.enc4 = ResStage(c3, c4, 2)
        self.enc5 = ResStage(c4, c4, 2)

        # Decoder (out channels mapped to c3,c2,c1)
        self.dec4 = ResStage(c4 + c4, c3)
        self.dec3 = ResStage(c3 + c3, c2)
        self.dec2 = ResStage(c2 + c2, c1)
        self.dec1 = ResStage(c1 + c1, c1)

        # Skip connections downsamples
        self.down4 = down_stage(c3, c1)
        self.down3 = down_stage(c2, c1)
        self.down2 = down_stage(c1, c1)
        self.down1 = down_stage(c1, c1)

        # Attention/mix blocks (operate at c1 channels)
        self.mix1 = Attention(c1, c1)
        self.mix2 = Attention(c1, c1)
        self.mix3 = Attention(c1, c1)
        self.mix4 = Attention(c1, c1)

        # auxiliary outputs: produce num_classes channels each
        self.mix_out1 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.mix_out2 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.mix_out3 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.mix_out4 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.down_out1 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.down_out2 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.down_out3 = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.down_out4 = nn.Conv3d(c1, num_classes, kernel_size=1)

        # main output: in_chan = c1*4 (concatenation), choose out_chan = c3
        self.out = out_stage(c1*4, c3, num_outputs=num_classes)

    def forward(self, x):
        # Encoder path
        x = self.init_block(x)
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)
        enc5 = self.enc5(enc4)

        # Decoder path with skip connections
        dec4 = self.dec4(torch.cat((enc4, up_sample3d(enc5, enc4)), dim=1))
        dec3 = self.dec3(torch.cat((enc3, up_sample3d(dec4, enc3)), dim=1))
        dec2 = self.dec2(torch.cat((enc2, up_sample3d(dec3, enc2)), dim=1))
        dec1 = self.dec1(torch.cat((enc1, up_sample3d(dec2, enc1)), dim=1))

        # Multi-scale feature extraction (upsample all to original resolution)
        down1 = up_sample3d(self.down1(dec1), x)
        down2 = up_sample3d(self.down2(dec2), x)
        down3 = up_sample3d(self.down3(dec3), x)
        down4 = up_sample3d(self.down4(dec4), x)

        # Deep supervision outputs from downsampled features
        down_out1 = self.down_out1(down1)
        down_out2 = self.down_out2(down2)
        down_out3 = self.down_out3(down3)
        down_out4 = self.down_out4(down4)

        # Attention refinement
        mix1, att1 = self.mix1(down1)
        mix2, att2 = self.mix2(down2)
        mix3, att3 = self.mix3(down3)
        mix4, att4 = self.mix4(down4)

        # Deep supervision outputs from attention modules
        mix_out1 = self.mix_out1(mix1)
        mix_out2 = self.mix_out2(mix2)
        mix_out3 = self.mix_out3(mix3)
        mix_out4 = self.mix_out4(mix4)

        # Final output (concatenation of all attention features)
        out = self.out(torch.cat((mix1, mix2, mix3, mix4), dim=1))

        if self.training:
            # Durante entrenamiento: devolver todas las salidas para deep supervision
            # Orden: [out, mix_out1-4, down_out1-4] = 9 salidas
            return [out, mix_out1, mix_out2, mix_out3, mix_out4, 
                    down_out1, down_out2, down_out3, down_out4]
        else:
            # Durante inferencia: devolver lista con salida principal
            return [out]


if __name__ == '__main__':
    # Test del modelo
    net = MixAttNet(in_ch=1, base_ch=16, num_classes=5).cuda()
    
    # Contar parámetros
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass con patch anisotrópico
    x = torch.randn(2, 1, 64, 64, 24).cuda()  # Patch anisotrópico
    net.train()
    outputs = net(x)
    print(f"Training mode - Number of outputs: {len(outputs)}")
    print(f"Main output shape: {outputs[0].shape}")
    
    net.eval()
    with torch.no_grad():
        out = net(x)
    print(f"Eval mode - Output shape: {out[0].shape}")
