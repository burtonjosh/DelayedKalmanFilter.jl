# Public Documentation

Documentation for `DelayedKalmanFilter.jl`'s public interface.

See the [Internals](@ref) section for documentation of internal functions.

## Index

```@index
Pages = ["public.md"]
```

## Models

```@docs
DelayedSDEModel
hes5_model
hes5_steady_state
```

## Filtering and likelihood

```@docs
kalman_filter
loglikelihood(::DelayedSDEModel, ::Any, ::Any, ::Any, ::Any)
KalmanFilterResult
```

## Discretisation

```@docs
AbstractDiscretisation
EulerMaruyama
MomentEuler
```
