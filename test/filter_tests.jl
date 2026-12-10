using DelayedKalmanFilter
using LinearAlgebra
using StaticArrays
using Test

include("common.jl")

# A scalar linear SDE with delayed feedback: dx = (a x + b x(t - τ) + c) dt + √q dW.
linear_model() = DelayedSDEModel(;
  drift = (x, xτ, θ) -> SVector(θ.a * x[1] + θ.b * xτ[1] + θ.c),
  noise_covariance = (x, xτ, θ) -> SMatrix{1, 1}(θ.q),
  delay = θ -> θ.τ,
  initial = θ -> (SVector(θ.m0), SMatrix{1, 1}(θ.p0)),
  observation = SVector(1.0),
)

"""
A deliberately naive implementation of the same filter for the scalar linear model: it keeps the
mean and covariance of every grid point since the start of the history, instead of a moving window.
"""
function dense_reference_filter(θ, times, ys, σ², dt, method)
  (; a, b, c, q, τ, m0, p0) = θ
  k = floor(Int, τ / dt)
  w = τ / dt - k
  H = k + 2  # number of history points, at times t₁ - (k+1)dt, …, t₁
  μ = fill(m0, H)
  P = Matrix(p0 * I, H, H)
  delayed(v, n) = (1 - w) * v[n - k] + w * v[n - k - 1]

  ll = 0.0
  means, variances = Float64[], Float64[]
  for (i, t) in enumerate(times)
    if i > 1
      for _ in 1:round(Int, (t - times[i - 1]) / dt)
        n = length(μ)
        row = [P[n, j] + dt * (a * P[n, j] + b * delayed(view(P, :, j), n)) for j in 1:n]
        Pτn = delayed(view(P, :, n), n)
        var = P[n, n] + dt * (2a * P[n, n] + 2b * Pτn + q)
        if method isa EulerMaruyama
          # the extra O(dt²) term: dt² Var(a x[n] + b x(n - τ))
          Pττ = delayed([delayed(view(P, :, j), n) for j in 1:n], n)
          var += dt^2 * (a^2 * P[n, n] + 2a * b * Pτn + b^2 * Pττ)
        end
        push!(μ, μ[n] + dt * (a * μ[n] + b * delayed(μ, n) + c))
        P = [P row; row' var]
      end
    end
    n = length(μ)
    S = P[n, n] + σ²
    push!(means, μ[n])
    push!(variances, S)
    g = P[:, n]
    v = ys[i] - μ[n]
    μ .+= g .* (v / S)
    P .-= g * g' ./ S
    ll += -(log(2π * S) + v^2 / S) / 2
  end
  return ll, means, variances
end

@testset "matches a dense reference implementation" begin
  model = linear_model()
  dt = 0.5
  times = dt .* cumsum([0; 1; 3; 2; 1; 7; 4; 1; 1; 5; 2; 3; 1; 6; 2; 2; 1; 3])
  ys = 2 .+ sin.(times ./ 3) .+ 0.3 .* cos.(1.7 .* times)
  for method in (MomentEuler(), EulerMaruyama()), τ in (0.0, 0.3, 1.0, 2.75, 4.2)
    θ = (a = -0.4, b = -0.7, c = 2.5, q = 0.2, τ = τ, m0 = 1.5, p0 = 0.8)
    ll, means, variances = dense_reference_filter(θ, times, ys, 0.05, dt, method)
    result = kalman_filter(model, θ, times, ys, 0.05; dt, method)
    @test result.observation_mean ≈ means rtol = 1e-12
    @test result.observation_variance ≈ variances rtol = 1e-12
    @test result.loglikelihood ≈ ll rtol = 1e-12
    @test loglikelihood(model, θ, times, ys, 0.05; dt, method) == result.loglikelihood
  end
end

@testset "missing observations" begin
  model = hes5_model()
  θ = hes5_parameters(29.0)
  dropped = [5, 6, 40]
  kept = setdiff(axes(OBSERVATIONS, 1), dropped)
  expected = loglikelihood(model, θ, OBSERVATIONS[kept, :], MEASUREMENT_VARIANCE)

  # skipping an observation is the same as not having it
  with_nan = copy(OBSERVATIONS)
  with_nan[dropped, 2] .= NaN
  @test loglikelihood(model, θ, with_nan, MEASUREMENT_VARIANCE) ≈ expected rtol = 1e-12

  with_missing = Vector{Union{Missing, Float64}}(OBSERVATIONS[:, 2])
  with_missing[dropped] .= missing
  result = kalman_filter(model, θ, OBSERVATIONS[:, 1], with_missing, MEASUREMENT_VARIANCE)
  @test result.loglikelihood ≈ expected rtol = 1e-12
  @test result.observation_mean[kept] ≈ kalman_filter(model, θ, OBSERVATIONS[kept, :], MEASUREMENT_VARIANCE).observation_mean
end

@testset "delays" begin
  model = hes5_model()
  ll(τ) = loglikelihood(model, hes5_parameters(τ), OBSERVATIONS, MEASUREMENT_VARIANCE)
  # delays shorter than the time step, and continuity where the interpolation switches grid points
  @test isfinite(ll(0.0))
  @test isfinite(ll(0.4))
  @test ll(29.0 - 1e-9) ≈ ll(29.0) rtol = 1e-8
  @test ll(29.0 + 1e-9) ≈ ll(29.0) rtol = 1e-8
  @test_throws DomainError ll(-1.0)
end

@testset "input validation" begin
  model = hes5_model()
  θ = hes5_parameters(29.0)
  times, ys = OBSERVATIONS[:, 1], OBSERVATIONS[:, 2]
  @test_throws ArgumentError loglikelihood(model, θ, times .+ 0.5 .* (1:length(times) .== 3), ys, 1.0)
  @test_throws ArgumentError loglikelihood(model, θ, reverse(times), ys, 1.0)
  @test_throws ArgumentError loglikelihood(model, θ, times, ys, 1.0; dt = 0.0)
  @test_throws ArgumentError loglikelihood(model, θ, Float64[], Float64[], 1.0)
  @test_throws DimensionMismatch loglikelihood(model, θ, times, ys[1:(end - 1)], 1.0)
  # a coarser grid works when the observation gaps are multiples of it
  @test isfinite(loglikelihood(model, θ, times, ys, MEASUREMENT_VARIANCE; dt = 5.0))
end

@testset "discretisation methods" begin
  model = hes5_model()
  θ = hes5_parameters(29.0)
  ll(dt, method) = loglikelihood(model, θ, OBSERVATIONS, MEASUREMENT_VARIANCE; dt, method)

  # the schemes differ by O(dt²) per step, so they agree as dt → 0
  @test abs(ll(0.1, MomentEuler()) - ll(0.1, EulerMaruyama())) < abs(ll(1.0, MomentEuler()) - ll(1.0, EulerMaruyama())) / 5

  # on a coarse grid the moment equations lose positivity, while Euler–Maruyama does not
  @test ll(5.0, MomentEuler()) == -Inf
  @test isfinite(ll(5.0, EulerMaruyama()))
  result = kalman_filter(model, θ, OBSERVATIONS, MEASUREMENT_VARIANCE; dt = 5.0, method = MomentEuler())
  @test result.loglikelihood == -Inf
  @test isnan(last(result.observation_variance))
end

@testset "type stability and allocations" begin
  model = hes5_model()
  θ = hes5_parameters(29.0)
  @inferred loglikelihood(model, θ, OBSERVATIONS, MEASUREMENT_VARIANCE)
  @inferred kalman_filter(model, θ, OBSERVATIONS, MEASUREMENT_VARIANCE)
  @inferred loglikelihood(model, θ, OBSERVATIONS, MEASUREMENT_VARIANCE; method = EulerMaruyama())

  # the working memory depends on the delay, not on the number of observations
  allocations(data) = @allocated loglikelihood(model, θ, data, MEASUREMENT_VARIANCE)
  short = OBSERVATIONS[1:30, :]
  allocations(OBSERVATIONS), allocations(short)
  @test allocations(OBSERVATIONS) == allocations(short)
end
