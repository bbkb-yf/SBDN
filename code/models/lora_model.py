"""Student-t LoRA with reversible decoder selection and packed factor sampling."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.distributions import StudentT
from torch.nn import functional as F


def student_t_kl(posterior_mu, posterior_scale, posterior_nu, prior_mu, prior_scale, prior_nu):
    # Same algebra and variance clamps as the archived main-experiment kernel KL.
    # Apply it separately to A/B factor parameters; Student-t sampling is unchanged.
    prior_factor = prior_nu / (prior_nu - 2.0)
    prior_variance = prior_scale ** 2 * prior_factor
    prior_sd = prior_scale * prior_factor ** 0.5
    posterior_factor = torch.clamp(posterior_nu / (posterior_nu - 2), min=1.0, max=50.0)
    posterior_variance = posterior_scale.square() * posterior_factor
    return (torch.log(prior_sd / (posterior_scale * torch.sqrt(posterior_factor)))
            + (posterior_variance + (posterior_mu - prior_mu).square()) / (2 * prior_variance) - 0.5)


class StudentLoRA(nn.Module):
    prior_nu = 7.0
    prior_keys = ('prior_a_mean', 'prior_a_scale', 'prior_b_mean', 'prior_b_scale')

    def __init__(self, base, rank):
        super().__init__()
        assert base.groups == 1 and base.padding_mode == "zeros"
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_channels, *base.kernel_size) * .01)
        self.b = nn.Parameter(torch.zeros(base.out_channels, rank, 1, 1))
        self.a_rho = nn.Parameter(torch.full_like(self.a, -5))
        self.b_rho = nn.Parameter(torch.full_like(self.b, -5))
        self.register_buffer("active", torch.tensor(True))
        self._cached_delta = self._delta_version = None
        self.score_weight = None
        self.packed_draw = None
        self.a_nu_raw = nn.Parameter(torch.full_like(self.a, 5.0))
        self.b_nu_raw = nn.Parameter(torch.full_like(self.b, 5.0))
        # Preserve the initial marginal standard deviation under Student-t sampling.
        nu = F.softplus(torch.tensor(5.0)).item() + 2.0
        scale = F.softplus(torch.tensor(-5.0)).item() * math.sqrt((nu - 2.0) / nu)
        with torch.no_grad():
            self.a_rho.fill_(math.log(math.expm1(scale)))
            self.b_rho.fill_(math.log(math.expm1(scale)))

        for name, factor in (("a", self.a), ("b", self.b)):
            self.register_buffer(f"prior_{name}_mean", torch.zeros_like(factor))
            self.register_buffer(f"prior_{name}_scale", torch.full_like(factor, 0.1))

    def select(self, enabled):
        self.active.fill_(enabled)
        for param in self.base.parameters():
            param.requires_grad_(not enabled)
            param.grad = None
        for param in self.parameters(recurse=False):
            param.requires_grad_(enabled)
            param.grad = None

    def effective_weight(self):
        delta = self.b.flatten(1) @ self.a.flatten(1)
        return self.base.weight + delta.reshape_as(self.base.weight)

    def posterior(self):
        return self.a, F.softplus(self.a_rho), self.b, F.softplus(self.b_rho)

    @torch.no_grad()
    def update_prior(self, decay):
        for name, tensor in zip(("a_mean", "a_scale", "b_mean", "b_scale"), self.posterior()):
            getattr(self, "prior_" + name).lerp_(tensor, 1 - decay)

    def degrees(self):
        return F.softplus(self.a_nu_raw) + 2.0, F.softplus(self.b_nu_raw) + 2.0

    def kl(self):
        a, sa, b, sb = self.posterior()
        da, db = self.degrees()
        return (student_t_kl(a, sa, da, self.prior_a_mean, self.prior_a_scale, self.prior_nu).sum()
                + student_t_kl(b, sb, db, self.prior_b_mean, self.prior_b_scale, self.prior_nu).sum())


    def forward(self, x, sample=False):
        base = self.base
        if self.score_weight is not None:
            weight = self.score_weight
        else:
            if self.packed_draw is not None:
                a, b = self.packed_draw
                delta = b.flatten(1) @ a.flatten(1)
            elif self.a.requires_grad or self.b.requires_grad:
                delta = self.b.flatten(1) @ self.a.flatten(1)
            else:
                version = (id(self.a), self.a._version, id(self.b), self.b._version)
                if version != self._delta_version:
                    with torch.inference_mode(False), torch.no_grad():
                        self._cached_delta = self.b.flatten(1) @ self.a.flatten(1)
                    self._delta_version = version
                delta = self._cached_delta
            weight = base.weight + delta.reshape_as(base.weight)
        return F.conv2d(x, weight, base.bias, base.stride, base.padding, base.dilation)


def draw_packed_student(adapters, validate_args):
    means = [f for adapter in adapters for f in (adapter.a, adapter.b)]
    rhos = [f for adapter in adapters for f in (adapter.a_rho, adapter.b_rho)]
    raw_df = [f for adapter in adapters for f in (adapter.a_nu_raw, adapter.b_nu_raw)]
    loc = torch.cat([v.flatten() for v in means])
    scale = F.softplus(torch.cat([v.flatten() for v in rhos]))
    df = F.softplus(torch.cat([v.flatten() for v in raw_df])) + 2.0
    packed = StudentT(df, loc, scale, validate_args=validate_args).rsample()
    factors = [value.view_as(ref) for value, ref in zip(packed.split([ref.numel() for ref in means]), means)]
    return list(zip(factors[::2], factors[1::2]))


class LoRAModel(nn.Module):
    """Keep all factors in the optimizer, including temporarily frozen ones."""

    def __init__(self, backbone, rank):
        super().__init__()
        self.backbone = backbone
        self.layer_names = tuple(name for name, module in backbone.named_modules()
                                 if name.startswith('decoder.') and isinstance(module, nn.Conv2d))
        assert len(self.layer_names) == 13
        for name in self.layer_names:
            parent, _, child = name.rpartition('.')
            setattr(backbone.get_submodule(parent), child, StudentLoRA(backbone.get_submodule(name), rank))
        self.select(self.layer_names)

    def adapters(self):
        return [self.backbone.get_submodule(name) for name in self.layer_names]

    def select(self, names):
        chosen = set(names)
        if len(chosen) not in (4, 13) or not chosen.issubset(self.layer_names):
            raise ValueError('Expected four or all thirteen decoder layers')
        for name, layer in zip(self.layer_names, self.adapters()):
            layer.select(name in chosen)
        self.selected_adapters = tuple(layer for name, layer in zip(self.layer_names, self.adapters())
                                       if name in chosen)
        self._cached_distribution = self._distribution_version = None

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self.select(name for name, layer in zip(self.layer_names, self.adapters()) if bool(layer.active))
        return result

    def get_kl_div(self):
        return sum(layer.kl() for layer in self.selected_adapters)

    def set_cross_prior(self, source, copy_sigma=True):
        assert source is self and copy_sigma
        self.cross_prior_ema(source, 0)

    def cross_prior_ema(self, source, decay):
        assert source is self
        for adapter in self.adapters():
            adapter.update_prior(decay)

    def sample_factors(self):
        if torch.is_grad_enabled():
            return draw_packed_student(self.selected_adapters, None)

        means = [p for layer in self.selected_adapters for p in (layer.a, layer.b)]
        rhos = [p for layer in self.selected_adapters for p in (layer.a_rho, layer.b_rho)]
        dfs = [p for layer in self.selected_adapters for p in (layer.a_nu_raw, layer.b_nu_raw)]
        version = tuple((id(p), p._version) for p in means + rhos + dfs)
        if version != self._distribution_version:
            self._cached_distribution = StudentT(
                F.softplus(torch.cat([v.flatten() for v in dfs])) + 2.0,
                torch.cat([v.flatten() for v in means]),
                F.softplus(torch.cat([v.flatten() for v in rhos])),
                validate_args=None,
            )
            self._distribution_version = version

        draw = self._cached_distribution.rsample()
        factors = [x.view_as(ref) for x, ref in zip(draw.split([p.numel() for p in means]), means)]
        return zip(factors[::2], factors[1::2])

    def forward(self, x, sample=False):
        return self.with_draws(self.backbone, x, sample)

    @property
    def encoder(self):
        return self.backbone.encoder

    def decoder(self, features, sample=False):
        return self.with_draws(self.backbone.decoder, features, sample)

    def with_draws(self, function, inputs, sample):
        selected = self.selected_adapters if sample else ()
        if selected:
            for adapter, factors in zip(selected, self.sample_factors()):
                adapter.packed_draw = factors
        try:
            return function(inputs, sample=sample)
        finally:
            for adapter in selected:
                adapter.packed_draw = None


@contextmanager
def taylor_weights(layers):
    """Probe dense effective kernels even when a factor or its base is frozen."""
    try:
        for layer in layers:
            layer.score_weight = layer.effective_weight().detach().requires_grad_(True)
        yield [layer.score_weight for layer in layers]
    finally:
        for layer in layers:
            layer.score_weight = None
