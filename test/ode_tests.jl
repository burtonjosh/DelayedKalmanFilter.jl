using DelayedKalmanFilter: calculate_steady_state_of_ode
using Test

@testset "ODE tests" begin
  steady_state = calculate_steady_state_of_ode([10000.0, 5.0, log(2) / 30, log(2) / 90, 1.0, 1.0, 29.0])

  # Reference values come from the Python implementation. DynamicSS stops once the
  # derivatives are small, and its default threshold differs between SteadyStateDiffEq
  # versions, so results only agree to ~1e-5 relative.
  @test length(steady_state) == 2
  @test steady_state[1] ≈ 41.418588484100354 rtol = 1e-4
  @test steady_state[2] ≈ 5377.565839809256 rtol = 1e-4
end
