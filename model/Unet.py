import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super(ConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i == 0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv2d(input_channel, n_filters_out, 3, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm2d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm2d(n_filters_out))
            elif normalization != 'none':
                assert False
            ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class DownsamplingConvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(DownsamplingConvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.Conv2d(n_filters_in, n_filters_out, kernel_size=3, stride=stride, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm2d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm2d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.Conv2d(n_filters_in, n_filters_out, kernel_size=3, stride=stride, padding=1))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Upsampling_function(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none', mode_upsampling=1):
        super(Upsampling_function, self).__init__()

        ops = []
        if mode_upsampling == 0:
            ops.append(nn.ConvTranspose2d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
        elif mode_upsampling == 1:
            ops.append(nn.Upsample(scale_factor=stride, mode="bilinear", align_corners=True))
            ops.append(nn.Conv2d(n_filters_in, n_filters_out, kernel_size=3, padding=1))
        elif mode_upsampling == 2:
            ops.append(nn.Upsample(scale_factor=stride, mode="nearest"))
            ops.append(nn.Conv2d(n_filters_in, n_filters_out, kernel_size=3, padding=1))

        if normalization == 'batchnorm':
            ops.append(nn.BatchNorm2d(n_filters_out))
        elif normalization == 'groupnorm':
            ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
        elif normalization == 'instancenorm':
            ops.append(nn.InstanceNorm2d(n_filters_out))
        elif normalization != 'none':
            assert False
        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(self, n_channels=1, n_classes=9, n_filters=16, normalization='none', has_dropout=False):
        super(Encoder, self).__init__()
        self.has_dropout = has_dropout
        convBlock = ConvBlock

        self.block_one = convBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(n_filters, 2 * n_filters, normalization=normalization)

        self.block_two = convBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(n_filters * 2, n_filters * 4, normalization=normalization)

        self.block_three = convBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(n_filters * 4, n_filters * 8, normalization=normalization)

        self.block_four = convBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(n_filters * 8, n_filters * 16, normalization=normalization)

        self.block_five = convBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)

        self.dropout = nn.Dropout2d(p=0.5, inplace=False)

    def forward(self, input):
        x1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5 = self.block_five(x4_dw)

        if self.has_dropout:
            x5 = self.dropout(x5)

        res = [x1, x2, x3, x4, x5]
        return res

# class TextGuidedAttention2D(nn.Module):
#     """
#     2D 图像 token 查询九类文本 token。
#
#     image_feature: [B,C,H,W]
#     txt_embed:     [1,9,512] 或 [B,9,512]
#     """
#
#     def __init__(self,in_channels=256,text_dim=512,d_model=512,nhead=8,dropout=0.1 ):
#         super().__init__()
#
#         self.image_projection = nn.Conv2d(in_channels,d_model,kernel_size=1)
#         self.text_projection = nn.Linear(text_dim, d_model)
#
#         self.image_norm = nn.LayerNorm(d_model)
#         self.text_norm = nn.LayerNorm(d_model)
#
#         self.cross_attention = nn.MultiheadAttention(embed_dim=d_model,num_heads=nhead,dropout=dropout,batch_first=True)
#
#         self.ffn_norm = nn.LayerNorm(d_model)
#         self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4),nn.GELU(), nn.Dropout(dropout),nn.Linear(d_model * 4, d_model),nn.Dropout(dropout))
#
#         self.output_projection = nn.Conv2d(d_model,in_channels,kernel_size=1)
#
#         # 初始为普通 UNet，训练过程中自行学习文本贡献。
#         self.gamma = nn.Parameter(torch.zeros(1))
#
#     def forward(self, image_feature, txt_embed):
#         batch_size, _, height, width = image_feature.shape
#
#         if txt_embed.shape[0] == 1 and batch_size > 1:
#             txt_embed = txt_embed.expand(batch_size, -1, -1)
#         elif txt_embed.shape[0] != batch_size:
#             raise ValueError(
#                 f"txt_embed batch={txt_embed.shape[0]}，"
#                 f"但图像 batch={batch_size}"
#             )
#
#         image_tokens = self.image_projection(
#             image_feature
#         ).flatten(2).transpose(1, 2)
#
#         txt_embed = txt_embed.to(self.text_projection.weight.dtype)
#         text_tokens = self.text_projection(txt_embed)
#
#         attended, attention_map = self.cross_attention(query=self.image_norm(image_tokens),key=self.text_norm(text_tokens),value=self.text_norm(text_tokens), need_weights=True, average_attn_weights=True,)
#
#         image_tokens = image_tokens + attended
#         image_tokens = image_tokens + self.ffn(
#             self.ffn_norm(image_tokens)
#         )
#         guided_feature = image_tokens.transpose(1, 2).reshape(
#             batch_size, -1, height, width
#         )
#         guided_feature = self.output_projection(guided_feature)
#
#         enhanced = image_feature + self.gamma * guided_feature
#         return enhanced, attention_map


class Decoder(nn.Module):
    def __init__(self,num_classes=9,n_filters=16,normalization='none',has_dropout=False,up_type=0):
        super().__init__()
        self.has_dropout = has_dropout

        # self.text_attention = TextGuidedAttention2D(in_channels=n_filters * 16,text_dim=512, d_model=512, nhead=8,dropout=0.1,)

        # 用于 COG loss，输出 [B,512,H5,W5]。
        # self.projection_head = nn.Conv2d(n_filters * 16,512,kernel_size=1,)
        self.up5 = Upsampling_function(n_filters * 16, n_filters * 8, mode_upsampling=0)
        self.conv6 = ConvBlock(3, n_filters * 8, n_filters * 8)
        self.up6 = Upsampling_function(n_filters * 8, n_filters * 4, mode_upsampling=0)

        self.conv7 = ConvBlock(3, n_filters * 4, n_filters * 4)
        self.up7 = Upsampling_function(n_filters * 4, n_filters * 2, mode_upsampling=0)

        self.conv8 = ConvBlock(2, n_filters * 2, n_filters * 2)
        self.up8 = Upsampling_function(n_filters * 2, n_filters, mode_upsampling=0)

        self.conv9 = ConvBlock(1, n_filters, n_filters)
        self.out_conv = nn.Conv2d(n_filters, num_classes, 1, padding=0)
        self.dropout = nn.Dropout2d(p=0.5, inplace=False)



    def forward(self, features, txt_embed):
        x1, x2, x3, x4, x5 = features
        # x5, attention_map = self.text_attention(x5, txt_embed)
        # feats_x5 = self.projection_head(x5)
        x5_up = self.up5(x5)
        x6 = self.conv6(x5_up + x4)
        x6_up = self.up6(x6)

        x7 = self.conv7(x6_up + x3)
        x7_up = self.up7(x7)

        x8 = self.conv8(x7_up + x2)
        x8_up = self.up8(x8)

        x9 = self.conv9(x8_up + x1)
        if self.has_dropout:
            x9 = self.dropout(x9)
        out = self.out_conv(x9)

        return out




class Unet(nn.Module):
    """
    一个共享 Encoder + 两个 Decoder，与上传的 MC_Clip_3D 接口保持一致。

    forward 返回：
        outputs = [out_seg1, out_seg2]
        feats   = [feats_1, feats_2]
        attention_maps = [attn_1, attn_2]
    """

    def __init__(self,args,in_channels=1,num_classes=9, n_filters=16, normalization="batchnorm",has_dropout=False):
        super().__init__()

        self.encoder = Encoder(in_channels=in_channels,n_classes=num_classes,n_filters=n_filters,normalization=normalization,has_dropout=has_dropout)
        self.decoder1 = Decoder(num_classes=num_classes,n_filters=n_filters,normalization='none',has_dropout=has_dropout,up_type=0)
        # self.decoder2 = Decoder(num_classes=num_classes,n_filters=n_filters,normalization='none',has_dropout=has_dropout,up_type=1)

    def forward(self, image):
        features = self.encoder(image)
        out_seg1 = self.decoder1(features)
        # out_seg2, feats_2, attn_2 = self.decoder2(features)

        return out_seg1
