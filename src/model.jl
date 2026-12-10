"""
    DelayedSDEModel(; drift, noise_covariance, delay, initial, observation)

A stochastic delay differential equation with a single discrete delay `τ`,

```math
\\mathrm{d}x(t) = f\\big(x(t), x(t - τ), θ\\big)\\,\\mathrm{d}t + \\mathrm{d}W(t),
\\qquad \\operatorname{Cov}[\\mathrm{d}W(t)] = Q\\big(x(t), x(t - τ), θ\\big)\\,\\mathrm{d}t,
```

observed at discrete times through ``y = h^\\top x(t) + ε`` with ``ε \\sim \\mathcal{N}(0, σ^2)``.

The state has a fixed dimension `D`, and all functions operate on `StaticArrays`. The parameters
`θ` can be any object (a `NamedTuple` is recommended); the package only passes it through to the
functions below.

# Keyword arguments

- `drift(x, xτ, θ) -> SVector{D}`: the deterministic part ``f`` of the dynamics, as a function of
  the current state `x` and the delayed state `xτ = x(t - τ)`.
- `noise_covariance(x, xτ, θ) -> SMatrix{D,D}`: the instantaneous covariance ``Q`` of the noise
  (for a diffusion matrix ``G`` this is ``G G^\\top``).
- `delay(θ) -> τ`: the time delay. It may depend on `θ`, so that it can be inferred.
- `initial(θ) -> (mean::SVector{D}, covariance::SMatrix{D,D})`: the distribution of the state on
  the history interval ``[t_1 - τ, t_1]`` before the first observation at ``t_1``. States at different
  history times are treated as independent.
- `observation::SVector{D}`: the vector ``h`` mapping the state to the observed quantity.

The Jacobians of `drift` are computed with ForwardDiff, so `drift` must be generic in the element
type of its arguments.

See [`hes5_model`](@ref) for an example.
"""
struct DelayedSDEModel{D, F, Q, Tau, I, H <: SVector{D}}
  drift::F
  noise_covariance::Q
  delay::Tau
  initial::I
  observation::H
end

function DelayedSDEModel(; drift, noise_covariance, delay, initial, observation)
  h = SVector(observation...)
  DelayedSDEModel{length(h), typeof(drift), typeof(noise_covariance), typeof(delay), typeof(initial), typeof(h)}(
    drift,
    noise_covariance,
    delay,
    initial,
    h,
  )
end
