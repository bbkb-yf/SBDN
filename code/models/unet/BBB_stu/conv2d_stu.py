import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.distributions import StudentT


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
                'prior_sigma': 0.1,
                'posterior_mu_initial': (0.0, 0.1),
                'posterior_rho_initial': (-3.0, 0.1),
                'posterior_nu_initial': 5.0,
                'prior_nu': 7.0,
            }
        self.default_prior_mu = float(priors['prior_mu'])
        self.default_prior_sigma = float(priors['prior_sigma'])
        self.posterior_mu_initial = priors['posterior_mu_initial']
        self.posterior_rho_initial = priors['posterior_rho_initial']
        self.posterior_nu_initial = float(priors.get('posterior_nu_initial', 5.0))
        self.prior_nu = float(priors.get('prior_nu', 7.0))

        # Student-t distribution parameters: location(mu), scale(sigma), df(nu)
        self.W_mu = Parameter(torch.empty((out_channels, in_channels, *self.kernel_size), device=self.device))
        self.W_rho = Parameter(torch.empty((out_channels, in_channels, *self.kernel_size), device=self.device))
        self.W_nu = Parameter(
            torch.full((out_channels, in_channels, *self.kernel_size), self.posterior_nu_initial, device=self.device))

        if self.use_bias:
            self.bias_mu = Parameter(torch.empty((out_channels,), device=self.device))
            self.bias_rho = Parameter(torch.empty((out_channels,), device=self.device))
            self.bias_nu = Parameter(torch.full((out_channels,), self.posterior_nu_initial, device=self.device))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)
            self.register_parameter('bias_nu', None)

        # Base prior p0 (anchor)
        self.p0_W_mu = None
        self.p0_W_sigma = None
        self.p0_bias_mu = None
        self.p0_bias_sigma = None
        self.has_p0 = False

        # Current prior for KL (can be dynamically updated)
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

    def set_base_prior_from_bbb(self, other_bbb_conv, copy_sigma=False):
        assert isinstance(other_bbb_conv, BBBConv2d)
        assert other_bbb_conv.in_channels == self.in_channels
        assert other_bbb_conv.out_channels == self.out_channels
        assert other_bbb_conv.kernel_size == self.kernel_size
        assert other_bbb_conv.use_bias == self.use_bias

        with torch.no_grad():
            self.p0_W_mu = other_bbb_conv.W_mu.clone().detach().to(self.W_mu.device)
            self.prior_W_mu = self.p0_W_mu.clone()

            if self.use_bias:
                self.p0_bias_mu = other_bbb_conv.bias_mu.clone().detach().to(self.bias_mu.device)
                self.prior_bias_mu = self.p0_bias_mu.clone()
            else:
                self.p0_bias_mu = None
                self.prior_bias_mu = None

            source_W_sigma = torch.log1p(torch.exp(other_bbb_conv.W_rho))

            if copy_sigma:
                self.p0_W_sigma = source_W_sigma.clone()
                self.prior_W_sigma = self.p0_W_sigma.clone()
                sigma_log_info = f"Sigma(from other posterior)"
            else:
                default_sigma = torch.full_like(self.W_mu, self.default_prior_sigma)
                self.p0_W_sigma = default_sigma.clone()
                self.prior_W_sigma = default_sigma.clone()
                sigma_log_info = f"Sigma(fixed to {self.default_prior_sigma})"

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

            self.has_p0 = True
            self.has_current_prior = True

        print(f"BBBConv2d: Initialized base prior p0. Mu(from other) {sigma_log_info}")

    def update_prior_with_interpolation(self, source_bbb, alpha=0.5):
        assert self.has_p0, "Must call set_base_prior_from_bbb first to set p0"
        assert isinstance(source_bbb, BBBConv2d)
        assert source_bbb.in_channels == self.in_channels
        assert source_bbb.out_channels == self.out_channels
        assert source_bbb.kernel_size == self.kernel_size
        assert source_bbb.use_bias == self.use_bias

        with torch.no_grad():
            self.prior_W_mu = (
                    alpha * self.p0_W_mu + (1 - alpha) * source_bbb.W_mu
            ).clone().detach().to(self.W_mu.device)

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

        # print(f"BBBConv2d: Updated cross prior (Mu & Sigma). Alpha={alpha:.2f}")

    def update_prior_with_ema(self, source_bbb, beta=0.9):
        """
        EMA update of current prior (self-prior + cross evolution).
        - prior_mu = beta * prior_mu + (1 - beta) * source_mu
        - prior_sigma = beta * prior_sigma + (1 - beta) * source_sigma
        """
        assert self.has_p0, "Must call set_base_prior_from_bbb first to set p0"
        assert isinstance(source_bbb, BBBConv2d)
        assert source_bbb.in_channels == self.in_channels
        assert source_bbb.out_channels == self.out_channels
        assert source_bbb.kernel_size == self.kernel_size
        assert source_bbb.use_bias == self.use_bias

        with torch.no_grad():
            self.prior_W_mu = (
                beta * self.prior_W_mu + (1 - beta) * source_bbb.W_mu
            ).clone().detach().to(self.W_mu.device)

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

        # print(f"BBBConv2d: EMA updated cross prior. Beta={beta:.3f}")

    def forward(self, input, sample=False):
        W_sigma = torch.log1p(torch.exp(self.W_rho))
        W_nu = F.softplus(self.W_nu) + 2.0

        if self.use_bias:
            bias_sigma = torch.log1p(torch.exp(self.bias_rho))
            bias_nu = F.softplus(self.bias_nu) + 2.0

        if self.training or sample:
            std_t = StudentT(loc=torch.zeros_like(self.W_mu),
                             scale=torch.ones_like(self.W_mu),
                             df=W_nu)
            eps = std_t.rsample()
            weight = self.W_mu + W_sigma * eps

            if self.use_bias:
                std_t_bias = StudentT(loc=torch.zeros_like(self.bias_mu),
                                      scale=torch.ones_like(self.bias_mu),
                                      df=bias_nu)
                eps_bias = std_t_bias.rsample()
                bias = self.bias_mu + bias_sigma * eps_bias
            else:
                bias = None
        else:
            weight = self.W_mu
            bias = self.bias_mu if self.use_bias else None

        self._W_sigma = W_sigma
        self._W_nu = W_nu
        if self.use_bias:
            self._bias_sigma = bias_sigma
            self._bias_nu = bias_nu

        return F.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def kl_loss(self):
        W_sigma = getattr(self, '_W_sigma', torch.log1p(torch.exp(self.W_rho)))
        W_nu = getattr(self, '_W_nu', F.softplus(self.W_nu) + 2.0)

        if self.use_bias:
            bias_sigma = getattr(self, '_bias_sigma', torch.log1p(torch.exp(self.bias_rho)))
            bias_nu = getattr(self, '_bias_nu', F.softplus(self.bias_nu) + 2.0)

        if self.has_current_prior and self.prior_W_mu is not None:
            prior_mu = self.prior_W_mu
            prior_sigma = self.prior_W_sigma
        else:
            prior_mu = self.default_prior_mu
            prior_sigma = self.default_prior_sigma

        kl = self._kl_student_t_to_gaussian(W_mu=self.W_mu, W_sigma=W_sigma, W_nu=W_nu,
                                            prior_mu=prior_mu, prior_sigma=prior_sigma)
        kl = kl.sum()

        if self.use_bias:
            if self.has_current_prior and self.prior_bias_mu is not None:
                prior_b_mu = self.prior_bias_mu
                prior_b_sigma = self.prior_bias_sigma
            else:
                prior_b_mu = self.default_prior_mu
                prior_b_sigma = self.default_prior_sigma

            kl_bias = self._kl_student_t_to_gaussian(W_mu=self.bias_mu, W_sigma=bias_sigma, W_nu=bias_nu,
                                                     prior_mu=prior_b_mu, prior_sigma=prior_b_sigma)
            kl += kl_bias.sum()

        return kl

    def _kl_student_t_to_gaussian(self, W_mu, W_sigma, W_nu, prior_mu, prior_sigma):
        """
        Approximate KL(StudentT(nu, mu_q, sigma_q) || N(mu_p, sigma_p)).

        Approximates the Student-t posterior as a Gaussian with matching
        mean and variance, then uses the Gaussian-to-Gaussian closed form.
        For StudentT(nu, mu, sigma): variance = sigma^2 * nu / (nu - 2).

        KL ≈ log(sigma_p / sigma_tilde) + (sigma_tilde^2 + (mu_q - mu_p)^2) / (2 * sigma_p^2) - 0.5
        where sigma_tilde^2 = sigma_q^2 * nu / (nu - 2)
        """
        prior_var = prior_sigma ** 2 if torch.is_tensor(prior_sigma) else prior_sigma ** 2
        prior_nu = max(float(getattr(self, 'prior_nu', 7.0)), 2.01)
        prior_factor = prior_nu / (prior_nu - 2.0)
        # Student-t prior, moment matched: p ~ N(mu_p, prior_sigma^2 * prior_factor)
        prior_sigma = prior_sigma * (prior_factor ** 0.5)
        prior_var = prior_var * prior_factor

        # Variance correction: Student-t scale -> actual variance
        nu_factor = torch.clamp(W_nu / (W_nu - 2), min=1.0, max=50.0)
        W_var = (W_sigma ** 2) * nu_factor  # actual posterior variance

        kl = torch.log(prior_sigma / (W_sigma * torch.sqrt(nu_factor))) + \
             (W_var + (W_mu - prior_mu) ** 2) / (2 * prior_var) - 0.5

        return kl
