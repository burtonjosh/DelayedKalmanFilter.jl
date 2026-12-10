```@meta
CurrentModule = DelayedKalmanFilter
```

# DelayedKalmanFilter.jl: Approximate likelihood for delayed SDEs

This package computes a fast, differentiable approximate likelihood for stochastic delay differential
equations observed with noise,

```math
\text{d}x(t) = f\big(x(t), x(t-\tau), \theta\big)\,\text{d}t + \text{d}W(t),
\qquad \operatorname{Cov}[\text{d}W(t)] = Q\big(x(t), x(t-\tau), \theta\big)\,\text{d}t,
```

with time-series data ``y_1, \dots, y_N`` observed through

```math
y_i = h^\top x(t_i) + \epsilon_i, \qquad \epsilon_i \sim \mathcal{N}(0, \sigma^2).
```

The likelihood ``\mathcal{L}(\theta \mid y)`` is approximated with a delay-adjusted extended Kalman
filter[^Calderazzo2019][^Burton2021]. It can be used for maximum likelihood estimation,

```math
\hat{\theta} = \underset{\theta}{\arg\max}\,\mathcal{L}(\theta \mid y),
```

or, since it is differentiable with automatic differentiation, for Bayesian inference with
gradient-based samplers such as NUTS in [Turing.jl](https://turinglang.org). See
[Parameter Estimation](@ref) for an end-to-end example.

## Models

A model is a [`DelayedSDEModel`](@ref): you provide the drift ``f``, the noise covariance ``Q``, the
delay, the initial distribution and the observation vector ``h``, as functions of the parameters
``\theta``. The package includes the model of Hes5 auto-repression from Burton et al. (2021),
[`hes5_model`](@ref), in which mRNA ``m`` and protein ``p`` follow the chemical Langevin equations

```math
\begin{aligned}
\text{d}m &= \big(\alpha_m f(p(t-\tau)) - \mu_m m\big)\,\text{d}t + \sqrt{\alpha_m f(p(t-\tau)) + \mu_m m}\;\text{d}W_m,\\[0.6em]
\text{d}p &= \big(\alpha_p m - \mu_p p\big)\,\text{d}t + \sqrt{\alpha_p m + \mu_p p}\;\text{d}W_p,
\end{aligned}
```

with the repressive Hill function

```math
f(p) = \frac{1}{1 + (p/P_0)^h},
```

and only protein is observed.

## Quick start

```julia
using DelayedKalmanFilter

model = hes5_model()
θ = (P₀ = 3407.99, h = 5.17, μₘ = log(2) / 30, μₚ = log(2) / 90, αₘ = 15.86, αₚ = 1.27, τ = 30.0)

# data is an N × 2 matrix of observation times and protein levels
loglikelihood(model, θ, data, measurement_variance)
```

See the [Tutorial](@ref) for more.

[^Calderazzo2019]: Silvia Calderazzo, Marco Brancaccio, and Bärbel Finkenstädt (2018). Filtering and inference for stochastic oscillators with distributed delays. Bioinformatics, Volume 35, Issue 8, 15 April 2019. [https://doi.org/10.1093/bioinformatics/bty782](https://doi.org/10.1093/bioinformatics/bty782).

[^Burton2021]: Joshua Burton, Cerys S. Manning, Magnus Rattray, Nancy Papalopulu, and Jochen Kursawe (2021). Inferring kinetic parameters of oscillatory gene regulation from single cell time-series data. J. R. Soc. Interface, Volume 18, Issue 182, 29 September 2021. [http://doi.org/10.1098/rsif.2021.0393](http://doi.org/10.1098/rsif.2021.0393).
