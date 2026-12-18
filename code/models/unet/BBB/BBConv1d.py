import sys
sys.path.append('../..')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from .utils import calculate_kl as KL_DIV

class BBBConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1,priors=None, bias=True, device=None, dtype=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias
        self.device = device
        self.dtype = dtype
        if priors is None:
            priors = {
                'prior_mu': 0,
                'prior_sigma': 0.1,
                'posterior_mu_initial': (0, 0.1),
                'posterior_rho_initial': (-3, 0.1),
            }
        self.prior_mu = priors['prior_mu']
        self.prior_sigma = priors['prior_sigma']
        self.posterior_mu_initial = priors['posterior_mu_initial']
        self.posterior_rho_initial = priors['posterior_rho_initial']

        # 权重参数（均值和标准差）
        self.W_mu = Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))
        self.W_rho = Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))
        if self.use_bias:
            # 偏置参数（均值和标准差）
            self.bias_mu = Parameter(torch.Tensor(out_channels))
            self.bias_rho = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)
        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        # 初始化权重参数
        nn.init.normal_(self.W_mu, *self.posterior_mu_initial)
        nn.init.normal_(self.W_rho, *self.posterior_rho_initial)  # 初始小方差

        if self.use_bias:
            self.bias_mu.data.normal_(*self.posterior_mu_initial)
            self.bias_rho.data.normal_(*self.posterior_rho_initial)

    def sample_parameters(self, sample=True):
        if self.training or sample:
            W_eps = torch.randn_like(self.W_mu)
            self.W_sigma = torch.log1p(torch.exp(self.W_rho))
            weight = self.W_mu + W_eps * self.W_sigma
            if self.use_bias:
                bias_eps = torch.randn_like(self.bias_mu)
                self.bias_sigma = torch.log1p(torch.exp(self.bias_rho))
                bias = self.bias_mu + bias_eps * self.bias_sigma
            else:
                bias = None
        else:
            weight = self.W_mu
            if self.use_bias:
                bias = self.bias_mu
            else:
                bias = None
        return weight, bias

    def kl_loss(self):
        kl = 0.0
        kl += KL_DIV(self.W_mu, self.W_sigma, self.prior_mu, self.prior_sigma)
        if self.use_bias:
            kl += KL_DIV(self.bias_mu, self.bias_sigma, self.prior_mu, self.prior_sigma)
        # print("conv1d", kl)
        return kl
    def forward(self, x, sample=True):
        weight, bias = self.sample_parameters(sample)
        return F.conv1d(x, weight, bias, self.stride, self.padding)

