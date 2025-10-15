import torch
from torch import nn
import common as common

class SCSR(nn.Module):
    def __init__(self,conv,input_feats,hidden_feats,kernel_size, n_resblocks,scale):
        super(SCSR, self).__init__()
        # define head module
        m_head = [conv(input_feats, hidden_feats, kernel_size)]

        # define body module
        m_body = [
            common.ResBlock(
                conv, hidden_feats, kernel_size, act=nn.ReLU(True), res_scale=1
            ) for _ in range(n_resblocks)
        ]
        m_body.append(conv(hidden_feats, hidden_feats, kernel_size))

        # define tail module
        m_tail = [
            #conv(hidden_feats, hidden_feats, kernel_size),
            #common.Upsampler(conv, scale, hidden_feats, act=False),
            conv(hidden_feats, input_feats, kernel_size)
        ]

        self.head = nn.Sequential(*m_head)
        self.body = nn.Sequential(*m_body)
        self.tail = nn.Sequential(*m_tail)


    def forward(self, x):
        x = self.head(x)

        res = self.body(x)
        res += x

        out = self.tail(res)
        return out


class MCSR(nn.Module):
    def __init__(self):  ##play attention the upscales
        super(MCSR, self).__init__()
        conv = common.default_conv
        input_feats=1
        hidden_feats=64
        kernel_size=3
        n_resblocks=8
        scale=1#With pre-interpolation, the scale is 1.

        self.scsr = SCSR(conv,input_feats,hidden_feats,kernel_size,n_resblocks,scale)
        self.ms_conv1 = nn.Conv2d(in_channels=2, out_channels=hidden_feats, kernel_size=kernel_size,padding=1,bias=True)

        m_body = [
            common.ResBlock(
                conv, hidden_feats, kernel_size, act=nn.ReLU(True), res_scale=1
            ) for _ in range(n_resblocks)
        ]
        m_body.append(conv(hidden_feats, hidden_feats, kernel_size))
        self.body = nn.Sequential(*m_body)

        self.ms_conv2 = nn.Conv2d(in_channels=hidden_feats, out_channels=input_feats, kernel_size=kernel_size,padding=1,bias=True)

    def forward(self, LR_x, HR_y):
        scsr_x = self.scsr(LR_x)
        mc_xy = torch.cat([scsr_x, HR_y],1)
        mc_xy = self.ms_conv1(mc_xy)

        res = self.body(mc_xy)
        res += mc_xy

        mcsr = self.ms_conv2(res)
        return scsr_x,mcsr

