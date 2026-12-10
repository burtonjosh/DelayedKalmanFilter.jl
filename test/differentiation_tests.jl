using DelayedKalmanFilter
using ForwardDiff
using Test

include("common.jl")

to_parameters(v) = (P₀ = v[1], h = v[2], μₘ = v[3], μₚ = v[4], αₘ = v[5], αₚ = v[6], τ = v[7])

function central_difference(f, x; rel_step = 1e-6)
  map(eachindex(x)) do i
    step = rel_step * abs(x[i])
    up, down = copy(x), copy(x)
    up[i] += step
    down[i] -= step
    (f(up) - f(down)) / 2step
  end
end

# a non-integer delay, so that the derivative with respect to τ is well defined
const PARAMETERS = [10000.0, 5.0, log(2) / 30, log(2) / 90, 1.0, 1.0, 29.4]

@testset "steady state" begin
  for i in 1:2
    f(v) = hes5_steady_state(to_parameters(v))[i]
    @test ForwardDiff.gradient(f, PARAMETERS) ≈ central_difference(f, PARAMETERS) rtol = 1e-6
  end
end

@testset "log-likelihood ($method)" for method in (MomentEuler(), EulerMaruyama())
  model = hes5_model()
  # differentiate with respect to all model parameters and the measurement variance
  f(v) = loglikelihood(model, to_parameters(v), OBSERVATIONS, v[8]; method)
  x = [PARAMETERS; MEASUREMENT_VARIANCE]
  gradient = ForwardDiff.gradient(f, x)
  @test all(isfinite, gradient)
  @test gradient ≈ central_difference(f, x) rtol = 1e-5

  config = ForwardDiff.GradientConfig(f, x)
  @inferred ForwardDiff.gradient(f, x, config)
end
