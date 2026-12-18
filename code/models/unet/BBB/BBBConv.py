import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter


class BBBConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, bias=True, priors=None):
        super(BBBConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = 1
        self.use_bias = bias
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if priors is None:
            priors = {
                'prior_mu': 0.0,
                'prior_sigma': 0.1,  # 默认先验标准差（收紧以增强正则化，放大 CrossPrior 与 Gaussian prior 的差距）
                'posterior_mu_initial': (0.0, 0.1),
                'posterior_rho_initial': (-3.0, 0.1),
            }
        self.default_prior_mu = float(priors['prior_mu'])
        self.default_prior_sigma = float(priors['prior_sigma'])
        self.posterior_mu_initial = priors['posterior_mu_initial']
        self.posterior_rho_initial = priors['posterior_rho_initial']

        # 后验参数（可学习）
        self.W_mu = Parameter(torch.empty((out_channels, in_channels, *self.kernel_size), device=self.device))
        self.W_rho = Parameter(torch.empty((out_channels, in_channels, *self.kernel_size), device=self.device))

        if self.use_bias:
            self.bias_mu = Parameter(torch.empty((out_channels,), device=self.device))
            self.bias_rho = Parameter(torch.empty((out_channels,), device=self.device))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

        # === 基准先验 p0（锚点）===
        self.p0_W_mu = None
        self.p0_W_sigma = None
        self.p0_bias_mu = None
        self.p0_bias_sigma = None
        self.has_p0 = False

        # === 当前用于 KL 的先验（可动态更新）===
        # 如果 has_current_prior 为 False，则使用默认先验 (0, 0.1)
        self.prior_W_mu = None
        self.prior_W_sigma = None
        self.prior_bias_mu = None
        self.prior_bias_sigma = None
        self.has_current_prior = False

        self.reset_parameters()

    def reset_parameters(self):
        self.W_mu.data.normal_(*self.posterior_mu_initial)
        self.W_rho.data.normal_(*self.posterior_rho_initial)
        if self.use_bias:
            self.bias_mu.data.normal_(*self.posterior_mu_initial)
            self.bias_rho.data.normal_(*self.posterior_rho_initial)
        self._reset_priors()

    def _reset_priors(self):
        self.p0_W_mu = None
        self.p0_W_sigma = None
        self.p0_bias_mu = None
        self.p0_bias_sigma = None
        self.has_p0 = False

        self.prior_W_mu = None
        self.prior_W_sigma = None
        self.prior_bias_mu = None
        self.prior_bias_sigma = None
        self.has_current_prior = False

    # def set_base_prior_from_bbb(self, other_bbb_conv):
    #     """
    #     模式1: 初始化 p0 和 prior
    #     - mu: 来自 other_bbb
    #     - sigma: 固定为 default_prior_sigma (0.1)
    #     """
    #     assert isinstance(other_bbb_conv, BBBConv2d)
    #     assert other_bbb_conv.in_channels == self.in_channels
    #     assert other_bbb_conv.out_channels == self.out_channels
    #     assert other_bbb_conv.kernel_size == self.kernel_size
    #     assert other_bbb_conv.use_bias == self.use_bias
    #
    #     with torch.no_grad():
    #         # 1. 设置 Mu
    #         self.p0_W_mu = other_bbb_conv.W_mu.clone().detach().to(self.W_mu.device)
    #         self.prior_W_mu = self.p0_W_mu.clone()
    #
    #         # 2. 设置 Sigma (固定为 0.1)
    #         sigma_val = torch.full_like(self.W_mu, self.default_prior_sigma)
    #         self.p0_W_sigma = sigma_val.clone()
    #         self.prior_W_sigma = sigma_val.clone()
    #
    #         if self.use_bias:
    #             self.p0_bias_mu = other_bbb_conv.bias_mu.clone().detach().to(self.bias_mu.device)
    #             self.prior_bias_mu = self.p0_bias_mu.clone()
    #
    #             bias_sigma_val = torch.full_like(self.bias_mu, self.default_prior_sigma)
    #             self.p0_bias_sigma = bias_sigma_val.clone()
    #             self.prior_bias_sigma = bias_sigma_val.clone()
    #         else:
    #             self.p0_bias_mu = None
    #             self.p0_bias_sigma = None
    #             self.prior_bias_mu = None
    #             self.prior_bias_sigma = None
    #
    #         self.has_p0 = True
    #         self.has_current_prior = True  # 激活交叉先验模式
    #
    #     print(f"BBBConv2d: 已设置交叉先验。Mu来自对方，Sigma固定为{self.default_prior_sigma}")

    def set_base_prior_from_bbb(self, other_bbb_conv, copy_sigma=False):
        """
        模式1: 初始化基础先验 p0 (基准锚点)
        - p0_W_mu / p0_bias_mu: 始终来自 other_bbb 的后验均值
        - p0_W_sigma / p0_bias_sigma:
            * 如果 copy_posterior_sigma=True: 来自 other_bbb 的后验方差 (W_sigma)
            * 如果 False: 固定为 self.default_prior_sigma (0.1)

        注意: 该方法同时会将 current prior 初始化为 p0 的值。
        """
        assert isinstance(other_bbb_conv, BBBConv2d)
        assert other_bbb_conv.in_channels == self.in_channels
        assert other_bbb_conv.out_channels == self.out_channels
        assert other_bbb_conv.kernel_size == self.kernel_size
        assert other_bbb_conv.use_bias == self.use_bias

        with torch.no_grad():
            # 1. 设置 p0 和 prior 的 Mu (始终拷贝对方的 Mu)
            self.p0_W_mu = other_bbb_conv.W_mu.clone().detach().to(self.W_mu.device)
            self.prior_W_mu = self.p0_W_mu.clone()  # current prior 同步

            if self.use_bias:
                self.p0_bias_mu = other_bbb_conv.bias_mu.clone().detach().to(self.bias_mu.device)
                self.prior_bias_mu = self.p0_bias_mu.clone()
            else:
                self.p0_bias_mu = None
                self.prior_bias_mu = None

            # 2. 设置 p0 和 prior 的 Sigma (根据参数决定)
            # 计算对方的后验 Sigma
            source_W_sigma = torch.log1p(torch.exp(other_bbb_conv.W_rho))

            if copy_sigma:
                # 选项 A: 拷贝对方的后验方差作为 p0 的方差
                self.p0_W_sigma = source_W_sigma.clone()
                self.prior_W_sigma = self.p0_W_sigma.clone()  # current prior 同步
                sigma_log_info = f"Sigma(来自对方后验)"
            else:
                # 选项 B: 强制设置为默认先验值 (0.1)
                default_sigma = torch.full_like(self.W_mu, self.default_prior_sigma)
                self.p0_W_sigma = default_sigma.clone()
                self.prior_W_sigma = default_sigma.clone()  # current prior 同步
                sigma_log_info = f"Sigma(固定为{self.default_prior_sigma})"

            if self.use_bias:
                source_bias_sigma = torch.log1p(torch.exp(other_bbb_conv.bias_rho))
                if copy_sigma:
                    self.p0_bias_sigma = source_bias_sigma.clone()
                    self.prior_bias_sigma = self.p0_bias_sigma.clone()
                else:
                    default_bias_sigma = torch.full_like(self.bias_mu, self.default_prior_sigma)
                    self.p0_bias_sigma = default_bias_sigma.clone()
                    self.prior_bias_sigma = default_bias_sigma.clone()
            else:
                self.p0_bias_sigma = None
                self.prior_bias_sigma = None

            # 3. 标记状态
            self.has_p0 = True
            self.has_current_prior = True

        print(f"BBBConv2d: 已初始化基础先验 p0。Mu(来自对方) {sigma_log_info}")

    def update_prior_with_interpolation(self, source_bbb, alpha=0.5):
        """
        模式2: 动态更新 prior
        - prior_mu = alpha * p0_mu + (1 - alpha) * source_mu
        - prior_sigma = alpha * 0.1 + (1 - alpha) * source_sigma
        """
        assert self.has_p0, "必须先调用 set_base_prior_from_bbb 设置 p0"
        assert isinstance(source_bbb, BBBConv2d)
        assert source_bbb.in_channels == self.in_channels
        assert source_bbb.out_channels == self.out_channels
        assert source_bbb.kernel_size == self.kernel_size
        assert source_bbb.use_bias == self.use_bias

        with torch.no_grad():
            # 1. 更新 Mu
            self.prior_W_mu = (
                    alpha * self.p0_W_mu + (1 - alpha) * source_bbb.W_mu
            ).clone().detach().to(self.W_mu.device)

            # 2. 更新 Sigma
            source_W_sigma = torch.log1p(torch.exp(source_bbb.W_rho))
            self.prior_W_sigma = (
                    alpha * self.p0_W_sigma + (1 - alpha) * source_W_sigma
            ).clone().detach().to(self.W_mu.device)

            if self.use_bias:
                self.prior_bias_mu = (
                        alpha * self.p0_bias_mu + (1 - alpha) * source_bbb.bias_mu
                ).clone().detach().to(self.bias_mu.device)

                source_bias_sigma = torch.log1p(torch.exp(source_bbb.bias_rho))
                self.prior_bias_sigma = (
                        alpha * self.p0_bias_sigma + (1 - alpha) * source_bias_sigma
                ).clone().detach().to(self.bias_mu.device)
            else:
                self.prior_bias_mu = None
                self.prior_bias_sigma = None

            self.has_current_prior = True

        print(f"BBBConv2d: 已更新交叉先验 (Mu & Sigma). Alpha={alpha:.2f}")

    def update_prior_with_ema(self, source_bbb, beta=0.9):
        """
        EMA 方式动态更新 prior（自先验 + 交叉演化）
        - prior_mu = beta * prior_mu + (1 - beta) * source_mu
        - prior_sigma = beta * prior_sigma + (1 - beta) * source_sigma
        
        与 update_prior_with_interpolation 的区别：
        - 插值方式：prior = α·p0 + (1-α)·source（锚定固定锚点 p0）
        - EMA 方式：prior = β·prior_old + (1-β)·source（prior 自身有动量）
        """
        assert self.has_p0, "必须先调用 set_base_prior_from_bbb 设置 p0"
        assert isinstance(source_bbb, BBBConv2d)
        assert source_bbb.in_channels == self.in_channels
        assert source_bbb.out_channels == self.out_channels
        assert source_bbb.kernel_size == self.kernel_size
        assert source_bbb.use_bias == self.use_bias

        with torch.no_grad():
            # 1. EMA 更新 Mu
            self.prior_W_mu = (
                beta * self.prior_W_mu + (1 - beta) * source_bbb.W_mu
            ).clone().detach().to(self.W_mu.device)

            # 2. EMA 更新 Sigma
            source_W_sigma = torch.log1p(torch.exp(source_bbb.W_rho))
            self.prior_W_sigma = (
                beta * self.prior_W_sigma + (1 - beta) * source_W_sigma
            ).clone().detach().to(self.W_mu.device)

            if self.use_bias:
                self.prior_bias_mu = (
                    beta * self.prior_bias_mu + (1 - beta) * source_bbb.bias_mu
                ).clone().detach().to(self.bias_mu.device)

                source_bias_sigma = torch.log1p(torch.exp(source_bbb.bias_rho))
                self.prior_bias_sigma = (
                    beta * self.prior_bias_sigma + (1 - beta) * source_bias_sigma
                ).clone().detach().to(self.bias_mu.device)
            else:
                self.prior_bias_mu = None
                self.prior_bias_sigma = None

            self.has_current_prior = True

        # print(f"BBBConv2d: EMA 更新交叉先验. Beta={beta:.3f}")

    def forward(self, input, sample=False):
        # 计算后验标准差: σ = log(1 + exp(ρ))
        W_sigma = torch.log1p(torch.exp(self.W_rho))
        if self.use_bias:
            bias_sigma = torch.log1p(torch.exp(self.bias_rho))

        if self.training or sample:
            # 随机采样
            weight = self.W_mu + torch.randn_like(self.W_mu) * W_sigma
            bias = (self.bias_mu + torch.randn_like(self.bias_mu) * bias_sigma) if self.use_bias else None
        else:
            # 确定性推理（使用均值）
            weight = self.W_mu
            bias = self.bias_mu if self.use_bias else None

        # 缓存 sigma 供 kl_loss 使用
        self._W_sigma = W_sigma
        if self.use_bias:
            self._bias_sigma = bias_sigma

        return F.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def kl_loss(self):
        W_sigma = getattr(self, '_W_sigma', torch.log1p(torch.exp(self.W_rho)))
        if self.use_bias:
            bias_sigma = getattr(self, '_bias_sigma', torch.log1p(torch.exp(self.bias_rho)))

        # === 逻辑核心：决定使用哪种先验 ===

        # 1. 获取先验均值
        if self.has_current_prior and self.prior_W_mu is not None:
            # 模式 A: 使用交叉先验/动态先验
            prior_mu = self.prior_W_mu
            prior_sigma = self.prior_W_sigma
        else:
            # 模式 B: 使用默认先验 (0, 0.1)
            prior_mu = self.default_prior_mu
            prior_sigma = self.default_prior_sigma

        # === 计算 KL 散度 ===

        # KL for weights
        # KL 公式: log(sigma_prior / sigma_post) + (sigma_post^2 + (mu_post - mu_prior)^2) / (2 * sigma_prior^2) - 0.5
        kl = torch.log(prior_sigma / W_sigma) + \
             (W_sigma ** 2 + (self.W_mu - prior_mu) ** 2) / (2 * prior_sigma ** 2) - 0.5
        kl = kl.sum()

        # KL for bias
        if self.use_bias:
            if self.has_current_prior and self.prior_bias_mu is not None:
                prior_b_mu = self.prior_bias_mu
                prior_b_sigma = self.prior_bias_sigma
            else:
                prior_b_mu = self.default_prior_mu
                prior_b_sigma = self.default_prior_sigma

            kl_bias = torch.log(prior_b_sigma / bias_sigma) + \
                      (bias_sigma ** 2 + (self.bias_mu - prior_b_mu) ** 2) / (2 * prior_b_sigma ** 2) - 0.5
            kl += kl_bias.sum()

        return kl
