import sys
sys.path.append('../..')

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter


class BBBLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, priors=None, device=None, dtype=None):
        super(BBBLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        # self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

        self.W_mu = Parameter(torch.empty((out_features, in_features), device=self.device))
        self.W_rho = Parameter(torch.empty((out_features, in_features), device=self.device))

        if self.use_bias:
            self.bias_mu = Parameter(torch.empty((out_features), device=self.device))
            self.bias_rho = Parameter(torch.empty((out_features), device=self.device))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

        self.reset_parameters()

    def reset_parameters(self):
        self.W_mu.data.normal_(*self.posterior_mu_initial)
        self.W_rho.data.normal_(*self.posterior_rho_initial)

        if self.use_bias:
            self.bias_mu.data.normal_(*self.posterior_mu_initial)
            self.bias_rho.data.normal_(*self.posterior_rho_initial)

    def set_weight_mu(self, value):
        self.W_mu.data = value

    def set_bias_mu(self, value):
        if self.use_bias:
            self.bias_mu.data = value
    def sample_params(self,sample=True):
        # print(sample)
        if self.training or sample:
            W_eps = torch.randn_like(self.W_mu)
            # print(self.device)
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
            bias = self.bias_mu if self.use_bias else None
        return weight, bias
    def forward(self, input, sample=True):
        weight, bias = self.sample_params(sample)
        return F.linear(input, weight, bias)

