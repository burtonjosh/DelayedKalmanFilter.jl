using DelayedKalmanFilter
using DelimitedFiles
using StaticArrays
using Test

include("common.jl")

model = hes5_model()

@testset "steady state" begin
  θ = hes5_parameters(29.0)
  x = hes5_steady_state(θ)
  # reference values from the Python implementation, which solved for the steady state numerically
  @test x[1] ≈ 41.418588484100354 rtol = 1e-4
  @test x[2] ≈ 5377.565839809256 rtol = 1e-4
  # x is a fixed point of the deterministic dynamics
  @test model.drift(x, x, θ) ≈ zeros(2) atol = 1e-10

  # and is found across a wide range of parameters (relative to the degradation fluxes)
  for P₀ in (100.0, 3407.99, 10000.0, 50000.0), h in (2.0, 5.17, 6.0), αₘ in (1.0, 15.86, 60.0), αₚ in (1.0, 1.27, 40.0)
    θ = (P₀ = P₀, h = h, μₘ = log(2) / 30, μₚ = log(2) / 90, αₘ = αₘ, αₚ = αₚ, τ = 30.0)
    x = hes5_steady_state(θ)
    @test all(>(0), x)
    @test maximum(abs, model.drift(x, x, θ) ./ (SVector(θ.μₘ, θ.μₚ) .* x)) < 1e-10
  end
end

@testset "matches the Python implementation" begin
  # predicted observation means and variances from the original Python implementation
  for (τ, file) in ((29.0, "python_distributions.txt"), (7.0, "python_distributions_7.txt"))
    reference = readdlm(joinpath(DATA_DIR, file))
    result = kalman_filter(model, hes5_parameters(τ), OBSERVATIONS, MEASUREMENT_VARIANCE; method = MomentEuler())
    @test result.observation_mean ≈ reference[:, 1] rtol = 1e-10
    @test result.observation_variance ≈ reference[:, 2] rtol = 1e-10
  end
end

@testset "log-likelihood reference values" begin
  reference = readdlm(joinpath(DATA_DIR, "log_likelihood_value.csv"), ',')
  for (τ, ll) in zip((29.0, 2.0, 7.0), reference)
    @test loglikelihood(model, hes5_parameters(τ), OBSERVATIONS, MEASUREMENT_VARIANCE; method = MomentEuler()) ≈ ll rtol = 1e-10
  end
end
