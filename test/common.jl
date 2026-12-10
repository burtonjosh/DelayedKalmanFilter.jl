using DelimitedFiles

const DATA_DIR = joinpath(@__DIR__, "data")
const OBSERVATIONS = readdlm(joinpath(DATA_DIR, "kalman_filter_test_trace_observations.csv"), ',', Float64)
const MEASUREMENT_VARIANCE = 10000.0

hes5_parameters(τ) = (P₀ = 10000.0, h = 5.0, μₘ = log(2) / 30, μₚ = log(2) / 90, αₘ = 1.0, αₚ = 1.0, τ = τ)
