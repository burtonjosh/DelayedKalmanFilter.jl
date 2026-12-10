"""
    hill_function(p, P₀, h)

The repressive Hill function ``1 / (1 + (p / P₀)^h)``. Negative `p` (which the Gaussian
approximation can produce) is treated as zero.
"""
hill_function(p, P₀, h) = inv(1 + (max(p, zero(p)) / P₀)^h)

"""
    hes5_steady_state(θ)

The steady state `SVector(m, p)` of the deterministic Hes5 model with parameters `θ` (see
[`hes5_model`](@ref)), i.e. the solution of ``α_m f(p) = μ_m m`` and ``α_p m = μ_p p``.
"""
function hes5_steady_state(θ)
  (; P₀, h, μₘ, μₚ, αₘ, αₚ) = θ
  # p solves g(p) = p - K f(p) = 0. g is increasing with g(0) < 0 < g(K), so there is a unique root
  # in (0, K). Use Newton's method, falling back to bisection if a step leaves the bracket.
  K = αₘ * αₚ / (μₘ * μₚ)
  g(p) = p - K * hill_function(p, P₀, h)
  dg(p) = 1 + K * h * (p / P₀)^h / (p * (1 + (p / P₀)^h)^2)

  lo, hi = zero(K), K
  p = min(P₀, K / 2)
  for _ in 1:200
    gp = g(p)
    gp < 0 ? (lo = p) : (hi = p)
    step = gp / dg(p)
    # check convergence before the bisection fallback, which would otherwise move p away from the root
    abs(_primal(step)) ≤ 1e-12 * _primal(p) && break
    candidate = p - step
    p = lo < candidate < hi ? candidate : (lo + hi) / 2
  end
  # a final Newton step makes the derivatives (for dual-number θ) consistent with the root
  p -= g(p) / dg(p)
  return SVector(μₚ * p / αₚ, p)
end

"""
    hes5_model(; mRNA_variance_scale = 20.0, protein_variance_scale = 100.0)

The model of Hes5 auto-repression from Burton et al. (2021), with state `x = (m, p)` of mRNA and
protein copy numbers. Transcription is repressed by protein, with a delay `τ`, and the noise follows
the chemical Langevin equation:

```math
\\begin{aligned}
\\mathrm{d}m &= \\big(α_m f(p(t-τ)) - μ_m m\\big)\\,\\mathrm{d}t + \\sqrt{α_m f(p(t-τ)) + μ_m m}\\;\\mathrm{d}W_m,\\\\
\\mathrm{d}p &= \\big(α_p m - μ_p p\\big)\\,\\mathrm{d}t + \\sqrt{α_p m + μ_p p}\\;\\mathrm{d}W_p,
\\end{aligned}
```

with ``f(p) = 1 / (1 + (p / P_0)^h)``. Only protein is observed.

The parameters `θ` must have fields `P₀` (repression threshold), `h` (Hill coefficient), `μₘ`, `μₚ`
(mRNA and protein degradation rates), `αₘ` (basal transcription rate), `αₚ` (translation rate) and
`τ` (transcriptional delay), for example a `NamedTuple`.

The state before the first observation is initialised at the deterministic steady state
``(m^*, p^*)``, with variances `mRNA_variance_scale * m*` and `protein_variance_scale * p*`.
"""
function hes5_model(; mRNA_variance_scale = 20.0, protein_variance_scale = 100.0)
  function drift(x, xτ, θ)
    (; P₀, h, μₘ, μₚ, αₘ, αₚ) = θ
    return SVector(αₘ * hill_function(xτ[2], P₀, h) - μₘ * x[1], αₚ * x[1] - μₚ * x[2])
  end

  function noise_covariance(x, xτ, θ)
    (; P₀, h, μₘ, μₚ, αₘ, αₚ) = θ
    vm = αₘ * hill_function(xτ[2], P₀, h) + μₘ * x[1]
    vp = αₚ * x[1] + μₚ * x[2]
    return Diagonal(SVector(max(vm, zero(vm)), max(vp, zero(vp))))
  end

  function initial(θ)
    x = hes5_steady_state(θ)
    return x, Diagonal(SVector(mRNA_variance_scale * x[1], protein_variance_scale * x[2]))
  end

  return DelayedSDEModel(; drift, noise_covariance, delay = θ -> θ.τ, initial, observation = SVector(0.0, 1.0))
end
