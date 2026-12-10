# Parameter Estimation

This example infers the parameters of the Hes5 model from simulated protein data, using the log-likelihood from [`loglikelihood`](@ref) inside a [Turing.jl](https://turinglang.org) model. We find a maximum a posteriori (MAP) estimate, then sample the posterior with the No-U-Turn Sampler (NUTS), which needs gradients of the log-likelihood; these come from automatic differentiation.

We simulate a data set as in the [Tutorial](@ref):

```@example parameter-estimation
using Plots, Random
Random.seed!(25)

begin
    black = RGBA{Float64}(colorant"#000000")
    TolVibrantOrange = RGBA{Float64}(colorant"#EE7733")
    TolVibrantBlue = RGBA{Float64}(colorant"#0077BB")
    TolVibrantMagenta = RGBA{Float64}(colorant"#EE3377")
end;

using DelayedKalmanFilter, DelayDiffEq, StochasticDiffEq, Statistics

hillr(X, v, K, n) = v*(K^n) / (X^n + K^n)

function hes_model_drift(du, u, h, p, t)
    P₀, n, μₘ, μₚ, αₘ, αₚ, τ = p
    du[1] = hillr(h(p, t-τ; idxs=2), αₘ, P₀, n) - μₘ*u[1]
    du[2] = αₚ*u[1] - μₚ*u[2]
end

function hes_model_noise(du, u, h, p, t)
    P₀, n, μₘ, μₚ, αₘ, αₚ, τ = p
    du[1] = sqrt(max(0, hillr(h(p, t-τ; idxs=2), αₘ, P₀, n) + μₘ*u[1]))
    du[2] = sqrt(max(0, αₚ*u[1] + μₚ*u[2]))
end

h(p, t; idxs::Int) = 1.0;

p = [3407.99, 5.17, log(2)/30, log(2)/90, 15.86, 1.27, 30.];
tspan=(0., 1720.);

prob = SDDEProblem(
  hes_model_drift,
  hes_model_noise,
  [30.,500.],
  h,
  tspan,
  p;
  saveat = 10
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
  color = TolVibrantBlue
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

## A likelihood profile

Suppose we knew every parameter except the delay ``\tau``. A simple approach is to compute the log-likelihood over a range of values:

```@example parameter-estimation
model = hes5_model()
θ_true = (P₀ = p[1], h = p[2], μₘ = p[3], μₚ = p[4], αₘ = p[5], αₚ = p[6], τ = p[7])
measurement_variance = measurement_std^2

time_delays = LinRange(1.0, 45.0, 100)
ll_delays = [loglikelihood(model, merge(θ_true, (; τ)), protein_observations, measurement_variance) for τ in time_delays]

plot(time_delays, ll_delays, label = false, linewidth = 2, color = TolVibrantBlue)
vline!([θ_true.τ], label = "True value", color = black, linestyle = :dash)
plot!(xlabel = "τ", ylabel = "log-likelihood")
```

Each evaluation takes well under a millisecond, but grids like this become infeasible as the number of unknown parameters grows. Instead, we put the log-likelihood in a probabilistic model.

## Model definition

We infer five parameters: the repression threshold `P₀`, the Hill coefficient `h`, the transcription and translation rates `αₘ` and `αₚ`, and the delay `τ`. The degradation rates are fixed at their true values, as they can be measured directly from protein and mRNA half-lives, and we treat the measurement variance as known (it could be given a prior and inferred in the same way). The priors below are illustrative broad ranges chosen for this example, not recommendations; for a real analysis they should reflect what is known about the system. The log-likelihood is added to the model with `Turing.@addlogprob!`:

```@example parameter-estimation
using Turing

@model function hes5_inference(data, measurement_variance, mean_protein)
  P₀ ~ Uniform(100.0, 2 * mean_protein)
  h ~ Uniform(2.0, 6.0)
  αₘ ~ LogUniform(1.0, 60.0)
  αₚ ~ LogUniform(1.0, 40.0)
  τ ~ Uniform(5.0, 40.0)

  θ = (; P₀, h, μₘ = log(2) / 30, μₚ = log(2) / 90, αₘ, αₚ, τ)
  Turing.@addlogprob! loglikelihood(model, θ, data, measurement_variance)
end

inference_model = hes5_inference(protein_observations, measurement_variance, mean(protein_observations[:, 2]))
nothing # hide
```

## Maximum a posteriori estimation

The posterior of oscillatory models can have several modes, and an optimiser started from a random point can end up stuck at the edges of the prior. We start it from a rough initial guess instead:

```@example parameter-estimation
initial_guess = (P₀ = mean(protein_observations[:, 2]), h = 4.0, αₘ = 10.0, αₚ = 3.0, τ = 20.0)
map_estimate = maximum_a_posteriori(inference_model; initial_params = InitFromParams(initial_guess))
```

## Posterior sampling with NUTS

We start NUTS from the MAP estimate, using 250 adaptation steps followed by 250 samples (a real analysis would use more, and several chains):

```@example parameter-estimation
chain = sample(
  inference_model,
  NUTS(250, 0.8),
  250;
  initial_params = InitFromParams(map_estimate.params),
  progress = false,
)
```

The posterior distributions, with the true parameter values:

```@example parameter-estimation
parameters = [:P₀, :h, :αₘ, :αₚ, :τ]
plots = map(parameters) do name
  histogram(vec(chain[name]), normalize = :pdf, label = false, color = TolVibrantBlue, alpha = 0.6)
  vline!([getfield(θ_true, name)], label = false, color = black, linestyle = :dash, linewidth = 2)
  plot!(xlabel = string(name))
end
plot(plots..., layout = (2, 3), size = (900, 500))
```

and the posterior means and 95% credible intervals:

```@example parameter-estimation
println(rpad("", 6), lpad("true", 10), lpad("mean", 10), lpad("2.5%", 10), lpad("97.5%", 10))
for name in parameters
  samples = vec(chain[name])
  row = (getfield(θ_true, name), mean(samples), quantile(samples, 0.025), quantile(samples, 0.975))
  println(rpad(string(name), 6), join(lpad.(round.(row; sigdigits = 4), 10)))
end
println("\nmean leapfrog steps per iteration: ", mean(chain[:n_steps]))
```

The joint posterior of the transcription and translation rates:

```@example parameter-estimation
scatter(
  vec(chain[:αₘ]),
  vec(chain[:αₚ]),
  label = "Posterior samples",
  color = TolVibrantBlue,
  alpha = 0.5,
  xscale = :log10,
  yscale = :log10,
)
scatter!([θ_true.αₘ], [θ_true.αₚ], label = "True value", color = TolVibrantMagenta, markersize = 8)
plot!(xlabel = "αₘ", ylabel = "αₚ")
```
