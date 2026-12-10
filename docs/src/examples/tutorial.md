# Tutorial

This tutorial simulates protein expression data from the Hes5 model, runs the delay-adjusted Kalman filter on it with [`kalman_filter`](@ref), and computes the log-likelihood with [`loglikelihood`](@ref). The last section shows how to define your own model.

Let's load some colours from [Paul Tol](https://personal.sron.nl/~pault/) and the [`Plots`](https://docs.juliaplots.org/stable/) package for plotting.

```@example tutorial
using Plots, Random
Random.seed!(25)

begin
    black = RGBA{Float64}(colorant"#000000")
    TolVibrantOrange = RGBA{Float64}(colorant"#EE7733")
    TolVibrantBlue = RGBA{Float64}(colorant"#0077BB")
    TolVibrantMagenta = RGBA{Float64}(colorant"#EE3377")
end;
nothing # hide
```
First we can simulate some observations. To do this, we define a stochastic delay differential equation problem using [DelayDiffEq.jl](https://github.com/SciML/DelayDiffEq.jl) together with [StochasticDiffEq.jl](https://github.com/SciML/StochasticDiffEq.jl).

```@example tutorial
using DelayedKalmanFilter, DelayDiffEq, StochasticDiffEq, Statistics

hillr(X, v, K, n) = v*(K^n) / (X^n + K^n)

function hes_model_drift(du, u, h, p, t)
    P₀, n, μₘ, μₚ, αₘ, αₚ, τ = p
    du[1] = hillr(h(p, t-τ; idxs = 2), αₘ, P₀, n) - μₘ*u[1]
    du[2] = αₚ*u[1] - μₚ*u[2]
end

function hes_model_noise(du, u, h, p, t)
    P₀, n, μₘ, μₚ, αₘ, αₚ, τ = p
    du[1] = sqrt(max(0, hillr(h(p, t-τ; idxs = 2), αₘ, P₀, n) + μₘ*u[1]))
    du[2] = sqrt(max(0, αₚ*u[1] + μₚ*u[2]))
end

h(p, t; idxs::Int) = 1.0;
nothing # hide
```
We use a chemical Langevin equation to simulate our SDDE system, as can be seen from the definition of the noise function[^Gillespie2000].

[^Gillespie2000]: Daniel T. Gillespie (2000). The chemical Langevin equation. J. Chem. Phys., Volume 113, Issue 297, 21 June 2000. [https://doi.org/10.1063/1.481811](https://doi.org/10.1063/1.481811).

We choose a specific set of parameters and solve the [`SciMLBase.SDDEProblem`](https://diffeq.sciml.ai/stable/types/sdde_types/#SciMLBase.SDDEProblem), then plot the protein from `unobserved_data`, as well as the noisy `protein_observations`.

```@example tutorial
p = [3407.99, 5.17, log(2)/30, log(2)/90, 11.86, 1.27, 30.];
tspan = (0., 1720.);

prob = SDDEProblem(
  hes_model_drift,
  hes_model_noise,
  [30., 500.],
  h,
  tspan,
  p;
  saveat = 10,
);
sol = solve(prob, RKMilCommute());

unobserved_data = Array(sol)[:, 100:end];
measurement_std = 0.1*mean(unobserved_data[2, :])

protein = unobserved_data[2, :] + 
  measurement_std*randn(length(unobserved_data[2, :]));

times = 0:10:730
protein_observations = hcat(times, protein)

# unobserved protein
plot(
  times,
  unobserved_data[2, :],
  label = "Unobserved",
  linewidth = 2,
  color = TolVibrantBlue,
)

# observed protein
scatter!(
    times,
    protein_observations[:, 2],
    label = "Observed",
    color = TolVibrantOrange
)

plot!(xlabel = "Time (minutes)", ylabel = "Protein molecule number")
```

## Filtering

The Hes5 model is built in as [`hes5_model`](@ref). Parameters are passed as a `NamedTuple` with the fields described in its documentation; here we use the values that generated the data.

```@example tutorial
model = hes5_model()
θ = (P₀ = p[1], h = p[2], μₘ = p[3], μₚ = p[4], αₘ = p[5], αₚ = p[6], τ = p[7])
result = kalman_filter(model, θ, protein_observations, measurement_std^2)
nothing # hide
```

The result contains, for each observation time, the filtered mean and covariance of the state given the observations up to that time. The state is `(mRNA, protein)`, so we plot the second component. The bands show one and two standard deviations of the filtered protein level combined with the measurement noise, i.e. the spread expected for an observation:

```@example tutorial
means = [x[2] for x in result.state_mean]
stds = [sqrt(P[2, 2] + measurement_std^2) for P in result.state_covariance]

plot(
  times,
  unobserved_data[2, :],
  label = "Unobserved",
  linewidth = 2,
  color = TolVibrantBlue
)

scatter!(times, protein_observations[:, 2], label = "Observations", color = TolVibrantOrange)

plot!(
  times,
  means,
  ribbon = stds,
  fillalpha = 0.1,
  label = "Kalman filter (with 1SD and 2SD)",
  linewidth = 2,
  color = TolVibrantMagenta
)

plot!(
  times,
  means,
  ribbon = 2*stds,
  fillalpha = 0.1,
  label = false,
  linewidth = 2,
  color = TolVibrantMagenta
)

plot!(xlabel = "Time (minutes)", ylabel = "Protein molecule number")
```

## Likelihood

[`loglikelihood`](@ref) computes only the log-likelihood, which is what parameter inference needs. It is the same as `result.loglikelihood`, but faster because nothing is stored:

```@example tutorial
loglikelihood(model, θ, protein_observations, measurement_std^2)
```

A different parameter set should give a smaller log-likelihood:

```@example tutorial
θ_wrong = (P₀ = 2407.57, h = 3.4, μₘ = log(2)/30, μₚ = log(2)/90, αₘ = 5.6, αₚ = 21.7, τ = 12.0)
loglikelihood(model, θ_wrong, protein_observations, measurement_std^2)
```

The filter takes Euler steps of length `dt = 1.0` by default, so the times between observations must be multiples of `dt`. A smaller `dt` is more accurate and a larger one is faster:

```@example tutorial
[loglikelihood(model, θ, protein_observations, measurement_std^2; dt) for dt in (0.5, 1.0, 2.0, 5.0)]
```

The `method` keyword chooses how each step is discretised; see [`EulerMaruyama`](@ref) (the default) and [`MomentEuler`](@ref).

## Defining your own model

A model is a [`DelayedSDEModel`](@ref), built from functions of the current state `x`, the delayed state `xτ = x(t - τ)` and the parameters `θ`. States are `SVector`s from [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl), which keeps the filter fast. As an example, this is the Hes5 model written out by hand:

```@example tutorial
using StaticArrays

repression(p, θ) = 1 / (1 + (max(p, 0) / θ.P₀)^θ.h)

my_model = DelayedSDEModel(;
  # the deterministic dynamics f(x, xτ, θ)
  drift = (x, xτ, θ) -> SVector(
    θ.αₘ * repression(xτ[2], θ) - θ.μₘ * x[1],
    θ.αₚ * x[1] - θ.μₚ * x[2],
  ),
  # the noise covariance Q(x, xτ, θ), here from the chemical Langevin equation
  noise_covariance = (x, xτ, θ) -> SMatrix{2, 2}(
    θ.αₘ * repression(xτ[2], θ) + θ.μₘ * x[1], 0.0,
    0.0, θ.αₚ * x[1] + θ.μₚ * x[2],
  ),
  delay = θ -> θ.τ,
  # mean and covariance of the state before the first observation
  initial = θ -> begin
    x = hes5_steady_state(θ)
    (x, SMatrix{2, 2}(20 * x[1], 0.0, 0.0, 100 * x[2]))
  end,
  # only protein is observed
  observation = SVector(0.0, 1.0),
)

loglikelihood(my_model, θ, protein_observations, measurement_std^2)
```

which matches the built-in model. The Jacobians of the drift are computed automatically with [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl), so the functions should be written generically (avoid hard-coding `Float64`), which also makes the log-likelihood differentiable with respect to `θ`.
