# Delay-adjusted extended Kalman filter (Calderazzo et al., 2019), discretised with Euler steps of
# length `dt`.
#
# Write the delay as `τ = (k + w) dt` with integer `k ≥ 0` and `0 ≤ w < 1`, and approximate the
# delayed state by linear interpolation, `x(t - τ) ≈ (1 - w) x[n-k] + w x[n-k-1]`. The filter keeps
# the means of the last `k + 2` states and the full joint covariance of that window in a ring buffer.
# Linearising the drift around the current means (Jacobians A and B with respect to the current and
# delayed states), each step is
#
#   mean:              μ[n+1]     = μ[n] + dt f(μ[n], μτ[n], θ)
#   cross-covariances: P(n+1, j)  = P(n, j) + dt (A P(n, j) + B P(n-τ, j))      for j in the window
#
# and the variance P(n+1, n+1) is updated according to the discretisation method (see below).

"""
    AbstractDiscretisation

Supertype of the schemes used to discretise the filter's prediction step in time. See
[`MomentEuler`](@ref) and [`EulerMaruyama`](@ref).
"""
abstract type AbstractDiscretisation end

"""
    MomentEuler()

Forward-Euler steps of the moment equations of the linearised SDE,

```math
P_{n+1,n+1} = P_{n,n} + Δt \\big(A P_{n,n} + P_{n,n} A^\\top + B P_{n-τ,n} + P_{n,n-τ} B^\\top + Q\\big),
```

as in Calderazzo et al. (2019) and the original Python implementation, which this reproduces exactly
when `τ` is a multiple of `dt`. It drops ``O(Δt^2)`` terms that keep the variance positive, so it can
break down when `dt` is large relative to the time scales of the model; [`loglikelihood`](@ref) is
then `-Inf`.
"""
struct MomentEuler <: AbstractDiscretisation end

"""
    EulerMaruyama()

The exact (extended) Kalman filter of the Euler–Maruyama discretisation of the SDE, so that

```math
P_{n+1,n+1} = G P G^\\top + Δt\\, Q,
```

where ``G`` is the linearised map from the delay window to the next state. This differs from
[`MomentEuler`](@ref) by ``O(Δt^2)`` terms, and keeps the covariance positive semi-definite for any `dt`.
This is the default.
"""
struct EulerMaruyama <: AbstractDiscretisation end

variance_step(::MomentEuler, buffer, covariances, s0, sk, sk1, G0, Gk, Gk1) =
  buffer[s0] + buffer[s0]' - covariances[s0, s0]

variance_step(::EulerMaruyama, buffer, covariances, s0, sk, sk1, G0, Gk, Gk1) =
  buffer[s0] * G0' + buffer[sk] * Gk' + buffer[sk1] * Gk1'

"""
Ring buffer holding the means of the last `L = k + 2` states and their joint covariance, stored as
`L × L` blocks. The state `i` steps in the past (`i = 0` is the most recent) is in slot
`mod1(head - i, L)`.
"""
mutable struct DelayWindow{D, T, DD}
  means::Vector{SVector{D, T}}
  covariances::Matrix{SMatrix{D, D, T, DD}}
  buffer::Vector{SMatrix{D, D, T, DD}}
  gains::Vector{SVector{D, T}}
  head::Int
end

function DelayWindow{D, T}(L::Integer, mean, covariance) where {D, T}
  M = SMatrix{D, D, T, D * D}
  covariances = fill(zero(M), L, L)
  for s in 1:L
    covariances[s, s] = M(covariance)
  end
  DelayWindow{D, T, D * D}(
    fill(SVector{D, T}(mean), L),
    covariances,
    Vector{M}(undef, L),
    Vector{SVector{D, T}}(undef, L),
    1,
  )
end

slot(window::DelayWindow, i::Integer) = mod1(window.head - i, length(window.means))

# strip (possibly nested) dual numbers, for control flow that should not be differentiated
_primal(x::Real) = x
_primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))

function drift_jacobians(drift, x::SVector{D}, xτ::SVector{D}, θ) where {D}
  J = ForwardDiff.jacobian(z -> drift(z[SOneTo(D)], z[StaticArrays.SUnitRange(D + 1, 2D)], θ), vcat(x, xτ))
  return J[:, SOneTo(D)], J[:, StaticArrays.SUnitRange(D + 1, 2D)]
end

"""
    predict!(window, model, θ, k, w, dt, method)

Advance the window by one step of length `dt`.
"""
function predict!(window::DelayWindow{D}, model::DelayedSDEModel{D}, θ, k::Integer, w, dt, method) where {D}
  (; means, covariances, buffer) = window
  L = length(means)
  s0, sk, sk1 = slot(window, 0), slot(window, k), slot(window, k + 1)

  μ = means[s0]
  μτ = (1 - w) * means[sk] + w * means[sk1]
  A, B = drift_jacobians(model.drift, μ, μτ, θ)
  Q = model.noise_covariance(μ, μτ, θ)

  # the linearised new state is G0 x[n] + Gk x[n-k] + Gk1 x[n-k-1] + noise
  G0 = I + dt * A
  Gk = (dt * (1 - w)) * B
  Gk1 = (dt * w) * B

  # P(n+1, j) for every state j in the window
  @inbounds for s in 1:L
    buffer[s] = G0 * covariances[s0, s] + Gk * covariances[sk, s] + Gk1 * covariances[sk1, s]
  end
  P = variance_step(method, buffer, covariances, s0, sk, sk1, G0, Gk, Gk1) + dt * SMatrix{D, D}(Q)
  P = (P + P') / 2

  # the oldest state, x[n-k-1], is dropped and its slot reused for x[n+1]
  new = sk1
  @inbounds for s in 1:L
    s == new && continue
    covariances[new, s] = buffer[s]
    covariances[s, new] = buffer[s]'
  end
  @inbounds covariances[new, new] = P
  @inbounds means[new] = μ + dt * model.drift(μ, μτ, θ)
  window.head = new
  return window
end

"""
    update!(window, h, measurement_variance, y)

Condition the window on the observation `y = h ⋅ x + ε` of the most recent state. Returns the
predicted mean and variance of `y` (before conditioning) and its log-density. Missing (`missing` or
`NaN`) observations, or a non-positive predicted variance, leave the window unchanged.
"""
function update!(window::DelayWindow{D, T}, h, measurement_variance, y) where {D, T}
  (; means, covariances, gains) = window
  L = length(means)
  s0 = slot(window, 0)

  @inbounds for s in 1:L
    gains[s] = covariances[s, s0] * h
  end
  S = dot(h, gains[s0]) + measurement_variance
  m = dot(h, means[s0])

  (S > 0 && !ismissing(y) && !isnan(y)) || return m, S, zero(T)

  v = y - m
  invS = inv(S)
  @inbounds for s in 1:L
    means[s] += gains[s] * (v * invS)
  end
  # hoisting gⱼ / S out of the inner loop matters: written inline, the outer product allocates
  # for dual numbers and the gradient is ~50x slower
  @inbounds for j in 1:L
    scaled = gains[j] * invS
    for i in 1:L
      covariances[i, j] -= gains[i] * scaled'
    end
  end
  return m, S, -(log(2π * S) + v^2 / S) / 2
end

function steps_between(t1, t2, dt)
  n = (t2 - t1) / dt
  r = round(Int, n)
  r ≥ 1 || throw(ArgumentError("observation times must be strictly increasing"))
  isapprox(n, r; atol = 1e-8, rtol = 1e-8) ||
    throw(ArgumentError("observation times must lie on a grid with spacing dt = $dt (got a gap of $(t2 - t1))"))
  return r
end

function run_filter(
  model::DelayedSDEModel{D},
  θ,
  times,
  observations,
  measurement_variance,
  dt,
  method::AbstractDiscretisation,
  ::Val{record},
) where {D, record}
  length(times) == length(observations) ||
    throw(DimensionMismatch("got $(length(times)) times and $(length(observations)) observations"))
  isempty(times) && throw(ArgumentError("need at least one observation"))
  dt > 0 || throw(ArgumentError("dt must be positive"))

  μ0, P0 = model.initial(θ)
  τ = model.delay(θ)
  _primal(τ) ≥ 0 || throw(DomainError(τ, "the delay must be non-negative"))

  T = promote_type(
    eltype(μ0),
    eltype(P0),
    typeof(τ / dt),
    typeof(measurement_variance),
    eltype(model.drift(μ0, μ0, θ)),
    eltype(model.noise_covariance(μ0, μ0, θ)),
    float(nonmissingtype(eltype(observations))),
  )

  k = floor(Int, _primal(τ) / dt)
  w = τ / dt - k
  window = DelayWindow{D, T}(k + 2, μ0, P0)
  h = model.observation
  recorder = record ? Recorder{T, D}(length(times)) : nothing

  loglik = zero(T)
  for (i, t) in enumerate(times)
    if i > 1
      for _ in 1:steps_between(times[i - 1], t, dt)
        predict!(window, model, θ, k, w, dt, method)
      end
    end
    m, S, ll = update!(window, h, measurement_variance, observations[i])
    if !(S > 0)
      # the Gaussian approximation has broken down, so these parameters are treated as impossible
      loglik = T(-Inf)
      record && invalidate!(recorder, i)
      break
    end
    loglik += ll
    record!(recorder, i, m, S, window)
  end
  return record ? KalmanFilterResult(loglik, recorder) : loglik
end

record!(::Nothing, i, m, S, window) = nothing

"""
    KalmanFilterResult

The output of [`kalman_filter`](@ref). For each observation time `tᵢ`:

- `observation_mean[i]`, `observation_variance[i]`: mean and variance of the predicted
  distribution of `yᵢ` given `y₁, …, yᵢ₋₁` (the variance includes the measurement variance);
- `state_mean[i]`, `state_covariance[i]`: the filtered distribution of `x(tᵢ)` given `y₁, …, yᵢ`;

and `loglikelihood` is the log-likelihood of all the observations.
"""
struct KalmanFilterResult{T, D, DD}
  loglikelihood::T
  observation_mean::Vector{T}
  observation_variance::Vector{T}
  state_mean::Vector{SVector{D, T}}
  state_covariance::Vector{SMatrix{D, D, T, DD}}
end

struct Recorder{T, D, DD}
  observation_mean::Vector{T}
  observation_variance::Vector{T}
  state_mean::Vector{SVector{D, T}}
  state_covariance::Vector{SMatrix{D, D, T, DD}}
end

Recorder{T, D}(N) where {T, D} =
  Recorder{T, D, D * D}(Vector{T}(undef, N), Vector{T}(undef, N), Vector{SVector{D, T}}(undef, N), Vector{SMatrix{D, D, T, D * D}}(undef, N))

function invalidate!(r::Recorder{T}, from) where {T}
  r.observation_mean[from:end] .= T(NaN)
  r.observation_variance[from:end] .= T(NaN)
  r.state_mean[from:end] .= (fill(T(NaN), eltype(r.state_mean)),)
  r.state_covariance[from:end] .= (fill(T(NaN), eltype(r.state_covariance)),)
  return r
end

KalmanFilterResult(loglik, r::Recorder) =
  KalmanFilterResult(loglik, r.observation_mean, r.observation_variance, r.state_mean, r.state_covariance)

function record!(r::Recorder, i, m, S, window)
  s0 = slot(window, 0)
  r.observation_mean[i] = m
  r.observation_variance[i] = S
  r.state_mean[i] = window.means[s0]
  r.state_covariance[i] = window.covariances[s0, s0]
  return nothing
end

"""
    kalman_filter(model, θ, times, observations, measurement_variance; dt = 1.0, method = EulerMaruyama())
    kalman_filter(model, θ, data::AbstractMatrix, measurement_variance; dt = 1.0, method = EulerMaruyama())

Run the delay-adjusted extended Kalman filter for `model` with parameters `θ` and return a
[`KalmanFilterResult`](@ref). `data` is an `N × 2` matrix of observation times and values.

The prediction step takes steps of length `dt` using the discretisation `method` (see
[`MomentEuler`](@ref) and [`EulerMaruyama`](@ref)), so the gaps between observation times must be
multiples of `dt`. Observations that are `missing` or `NaN` are skipped.

If the predicted variance of an observation is not positive, the Gaussian approximation has broken
down: the log-likelihood is `-Inf` and the results from that observation onwards are `NaN`.

Use [`loglikelihood`](@ref) when only the log-likelihood is needed; it does not store the
intermediate results.
"""
kalman_filter(
  model::DelayedSDEModel,
  θ,
  times,
  observations,
  measurement_variance;
  dt = 1.0,
  method::AbstractDiscretisation = EulerMaruyama(),
) = run_filter(model, θ, times, observations, measurement_variance, dt, method, Val(true))

kalman_filter(model::DelayedSDEModel, θ, data::AbstractMatrix, measurement_variance; kwargs...) =
  kalman_filter(model, θ, view(data, :, 1), view(data, :, 2), measurement_variance; kwargs...)

"""
    loglikelihood(model, θ, times, observations, measurement_variance; dt = 1.0, method = EulerMaruyama())
    loglikelihood(model, θ, data::AbstractMatrix, measurement_variance; dt = 1.0, method = EulerMaruyama())

The approximate log-likelihood of the observations given parameters `θ`, computed with the
delay-adjusted extended Kalman filter. Arguments are as for [`kalman_filter`](@ref). Returns `-Inf`
if the Gaussian approximation breaks down.

This is differentiable with ForwardDiff with respect to `θ` (including the delay) and
`measurement_variance`, so it can be used in a Turing model with `Turing.@addlogprob!`.
"""
StatsAPI.loglikelihood(
  model::DelayedSDEModel,
  θ,
  times,
  observations,
  measurement_variance;
  dt = 1.0,
  method::AbstractDiscretisation = EulerMaruyama(),
) = run_filter(model, θ, times, observations, measurement_variance, dt, method, Val(false))

StatsAPI.loglikelihood(model::DelayedSDEModel, θ, data::AbstractMatrix, measurement_variance; kwargs...) =
  loglikelihood(model, θ, view(data, :, 1), view(data, :, 2), measurement_variance; kwargs...)
