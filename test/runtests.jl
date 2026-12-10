using SafeTestsets

@safetestset "Hes5 model" include("hes5_tests.jl")
@safetestset "Filter" include("filter_tests.jl")
@safetestset "Differentiation" include("differentiation_tests.jl")
