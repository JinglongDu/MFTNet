import common as common
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

def make_model(args, parent=False):
    return EMTN(args)


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


## Residual Channel Attention Block (RCAB)
class RCAB(nn.Module):
    def __init__(
            self, conv, n_feat, kernel_size, reduction,
            bias=True, bn=False, act=nn.ReLU(True), res_scale=1):

        super(RCAB, self).__init__()
        modules_body = []
        for i in range(2):
            modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: modules_body.append(nn.BatchNorm2d(n_feat))  # 未使用BN
            if i == 0: modules_body.append(act)  # 两个conv之间使用relu
        modules_body.append(CALayer(n_feat, reduction))  # 添加CA
        self.body = nn.Sequential(*modules_body)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        # res = self.body(x).mul(self.res_scale)
        res += x
        return res


## Residual Group (RG)
class ResidualGroup(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction, act, res_scale, n_rcabs):
        super(ResidualGroup, self).__init__()
        modules_body = []
        modules_body = [
            RCAB(
                conv, n_feat, kernel_size, reduction, bias=True, bn=False, act=nn.ReLU(True), res_scale=1) \
            for _ in range(n_rcabs)]
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias,drop):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.attn_drop = nn.Dropout(drop)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.proj_drop = nn.Dropout(drop)
    def forward(self, v,k,q):
        b, c, h, w = q.shape

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        out = self.proj_drop(out)
        return out



class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type,drop=0.1):
        super(TransformerBlock, self).__init__()

        self.norm1 = common.LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias,drop)
        self.norm2 = common.LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.ffn_drop = nn.Dropout(drop)
    def forward(self, v,k,q):
        v0 = self.norm1(v)
        k0 = self.norm1(k)
        q0 = self.norm1(q)

        x = q + self.attn(v0,k0,q0)

        x = x + self.ffn_drop(self.ffn(self.norm2(x)))
        return x


class FTSN(nn.Module):
    def __init__(self,n_feats,kernel_size,n_rcabs,num_heads):
        super(FTSN, self).__init__()
        reduction = 16
        res_scale = 1
        bias =True
        ffn_expansion_factor=2.66
        LayerNorm_type = 'WithBias',  ## Other option 'BiasFree'
        act = nn.ReLU(True)
        conv = common.default_conv

        self.head = conv(in_channels=1, out_channels=n_feats, kernel_size=kernel_size)

        self.rg = ResidualGroup(conv, n_feats, kernel_size, reduction, act=act, res_scale=res_scale, n_rcabs=n_rcabs)

        self.RB1 = common.ResBlock(conv,n_feats,kernel_size)
        self.TB1 = TransformerBlock(dim=n_feats, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias,
                                    LayerNorm_type=LayerNorm_type)

        self.RB2 = common.ResBlock(conv,n_feats,kernel_size)
        self.TB2 = TransformerBlock(dim=n_feats, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias,
                                    LayerNorm_type=LayerNorm_type)

        self.RB3 = common.ResBlock(conv,n_feats,kernel_size)
        self.TB3 = TransformerBlock(dim=n_feats, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias,
                                    LayerNorm_type=LayerNorm_type)

        self.RB4 = common.ResBlock(conv,n_feats,kernel_size)
        self.TB4 = TransformerBlock(dim=n_feats, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias,
                                    LayerNorm_type=LayerNorm_type)

        self.RB5 = common.ResBlock(conv,n_feats,kernel_size)
        self.TB5 = TransformerBlock(dim=n_feats, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias,
                                    LayerNorm_type=LayerNorm_type)


    def forward(self, V, K, Q):#ref:V,K rec:Q


        V0 = self.head(V)
        K0 = self.head(K)
        Q0 = self.head(Q)

        rg_V = self.rg(V0)
        rg_K = self.rg(K0)
        rg_Q = self.rg(Q0)

        V1 = self.RB1(rg_V)
        K1 = self.RB1(rg_K)
        Q1 = self.RB1(rg_Q)
        grad_trans1 = self.TB1(V1, K1, Q1)

        V2 = self.RB2(V1)
        K2 = self.RB2(K1)
        Q2 = self.RB2(Q1)
        grad_trans2 = self.TB2(V2, K2, Q2)

        V3 = self.RB3(V2)
        K3 = self.RB3(K2)
        Q3 = self.RB3(Q2)
        grad_trans3 = self.TB3(V3, K3, Q3)

        V4 = self.RB4(V3)
        K4 = self.RB4(K3)
        Q4 = self.RB4(Q3)
        grad_trans4 = self.TB4(V4, K4, Q4)

        V5 = self.RB5(V4)
        K5 = self.RB5(K4)
        Q5 = self.RB5(Q4)
        grad_trans5 = self.TB5(V5, K5, Q5)

        return grad_trans1,grad_trans2,grad_trans3,grad_trans4, grad_trans5


class MFTNet(nn.Module):
    def __init__(self):
        super(MFTNet, self).__init__()
        n_feats = 32
        kernel_size = 3
        n_rcabs = 4
        num_heads = 2
        conv = common.default_conv


        self.gtsn = FTSN(n_feats=n_feats, kernel_size=kernel_size, n_rcabs=n_rcabs, num_heads=num_heads)


        self.head = conv(in_channels=1, out_channels=n_feats, kernel_size=kernel_size)

        self.RB1 = common.ResBlock(conv,n_feats,kernel_size)
        self.cat_conv1 = conv(in_channels=2*n_feats, out_channels=n_feats, kernel_size=kernel_size)
        self.RB2 = common.ResBlock(conv,n_feats,kernel_size)
        self.cat_conv2 = conv(in_channels=2*n_feats, out_channels=n_feats, kernel_size=kernel_size)
        self.RB3 = common.ResBlock(conv,n_feats,kernel_size)
        self.cat_conv3 = conv(in_channels=2*n_feats, out_channels=n_feats, kernel_size=kernel_size)
        self.RB4 = common.ResBlock(conv,n_feats,kernel_size)
        self.cat_conv4 = conv(in_channels=2*n_feats, out_channels=n_feats, kernel_size=kernel_size)
        self.RB5 = common.ResBlock(conv,n_feats,kernel_size)
        self.cat_conv5 = conv(in_channels=2*n_feats, out_channels=n_feats, kernel_size=kernel_size)

        self.tail = conv(in_channels=n_feats, out_channels=1, kernel_size=kernel_size, bias=True)

    def forward(self, ref, ref_downup, rec):

        grad_trans1, grad_trans2, grad_trans3, grad_trans4, grad_trans5= self.gtsn(ref, ref_downup, rec)

        head = self.head(rec)

        rb1 = self.RB1(head)
        cat1 = self.cat_conv1( torch.cat([rb1, grad_trans1], 1) )

        rb2 = self.RB2(cat1)
        cat2 = self.cat_conv2( torch.cat([rb2, grad_trans2], 1) )

        rb3 = self.RB3(cat2)
        cat3 = self.cat_conv3( torch.cat([rb3, grad_trans3], 1) )

        rb4 = self.RB4(cat3)
        cat4 = self.cat_conv4( torch.cat([rb4, grad_trans4], 1) )

        rb5 = self.RB5(cat4)
        cat5 = self.cat_conv5( torch.cat([rb5, grad_trans5], 1) )

        sr = self.tail(cat5)+rec
        return sr
