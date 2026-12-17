"""
    MadCheckOptions

Options of [`madcheck`](@ref). All the fields can be passed as keyword arguments to `madcheck` or to the constructor.

Input point:
-`kkt_tol = 1e-4`: the point is rejected (status `:not_kkt`) if one of its KKT residuals (see [`check_kkt_residuals`](@ref)) is larger

Strict complementarity (see [`check_SCS`](@ref)): slacks and multipliers below the adaptive threshold
`τ = max(scs_tol, scs_factor * √μ̂)` are considered zero, with `μ̂` the largest complementarity product at the point.
-`scs_tol = 1e-6`
-`scs_factor = 100.0`

Active set detection (see [`find_active`](@ref)):
-`active_set_method = ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)`: one of the methods of Oberlin and Wright, or `BasicActiveSet()`

Crossover (see [`crossover`](@ref)):
-`crossover_tol = 1e-10`: tolerance on the residual of the KKT conditions of the equality-constrained problem
-`max_newton_iter = 20`: maximum number of Newton iterations per crossover
-`max_active_set_updates = 5`: maximum number of corrections of the active set
-`feasibility_tol = 1e-8`: violation above which a dropped constraint is added back to the active set.
  A multiplier is considered to have a wrong sign if it is below `scs_tol`.

Constraint qualifications (see [`check_LICQ`](@ref), [`check_MFCQ`](@ref)):
-`degeneracy_method = DegenJacQR()`: method identifying the dependent constraints and bounds
-`mfcq_method = MFCQDirectionPrimal(HiGHS.Optimizer)`: method checking the direction condition of the MFCQ

SOSC (see [`check_SOSC`](@ref)):
-`sosc_tol = 1e-8`: the SOSC holds iff the smallest eigenvalue of the reduced Hessian is larger

Linear algebra:
-`linear_solver = MadCore.MumpsSolver`: MadCore linear solver used for the KKT systems
"""
Base.@kwdef struct MadCheckOptions
    kkt_tol::Float64 = 1e-4
    scs_tol::Float64 = 1e-6
    scs_factor::Float64 = 100.0
    active_set_method::AbstractActiveSetMethod = ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)
    crossover_tol::Float64 = 1e-10
    max_newton_iter::Int = 20
    max_active_set_updates::Int = 5
    feasibility_tol::Float64 = 1e-8
    degeneracy_method::AbstractDegenJacMethod = DegenJacQR()
    mfcq_method::AbstractMFCQDirectionMethod = MFCQDirectionPrimal(HiGHS.Optimizer)
    sosc_tol::Float64 = 1e-8
    linear_solver::Any = MadCore.MumpsSolver
end
