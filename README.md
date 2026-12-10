# DelayedKalmanFilter

<!-- [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://burtonjosh.github.io/DelayedKalmanFilter.jl/stable) -->
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://burtonjosh.github.io/DelayedKalmanFilter.jl)
[![Build Status](https://github.com/burtonjosh/DelayedKalmanFilter.jl/workflows/CI/badge.svg)](https://github.com/burtonjosh/DelayedKalmanFilter.jl/actions)
[![codecov](https://codecov.io/gh/burtonjosh/DelayedKalmanFilter.jl/graph/badge.svg?token=rjSaPU1zty)](https://codecov.io/gh/burtonjosh/DelayedKalmanFilter.jl)

Fast, differentiable approximate likelihoods for stochastic delay differential equations observed
with noise, using a delay-adjusted extended Kalman filter (Calderazzo et al., 2019; Burton et al., 2021).

```julia
using DelayedKalmanFilter

model = hes5_model()
θ = (P₀ = 3407.99, h = 5.17, μₘ = log(2) / 30, μₚ = log(2) / 90, αₘ = 15.86, αₚ = 1.27, τ = 30.0)

# data is an N × 2 matrix of observation times and values
loglikelihood(model, θ, data, measurement_variance)
```

Models are defined with `DelayedSDEModel` from a drift, a noise covariance, a delay, an initial
distribution and an observation vector. The log-likelihood works with automatic differentiation, so
it can be used with gradient-based samplers such as NUTS in [Turing.jl](https://turinglang.org).
See the [documentation](https://burtonjosh.github.io/DelayedKalmanFilter.jl) for a tutorial and an
end-to-end parameter estimation example.
