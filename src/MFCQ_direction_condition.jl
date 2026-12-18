"""
    AbstractMFCQDirectionMethod

Base type for methods implemented for checking the direction condition of the MFCQ constraint qualification.

The MFCQ holds at `x` if
1. the gradients of the equality constraints are linearly independent, and
2. (direction condition) there exists a direction `d` with `J_eq * d = 0` and `J_ineq * d < 0`,

where `J_ineq` is the Jacobian of the active inequality constraints, written with the convention c(x) ≤ 0.
The methods below check condition 2. Condition 1 is checked in [`check_MFCQ`](@ref) with a degeneracy method.

To make the test independent of the scaling of the constraints, every row of the Jacobian is
normalized to unit Euclidean norm before solving the subproblem (zero rows are kept as is).
"""
abstract type AbstractMFCQDirectionMethod end

"""
    MFCQDirectionPrimal <: AbstractMFCQDirectionMethod

Composite type for the method checking the direction condition with the linear program
```
max_{t,d}   t
subject to  Ĵ_eq * d == 0
            Ĵ_ineq * d <= -t
            -K <= d <= K
```
with `Ĵ` the row-normalized Jacobian. The direction condition holds iff `t > 0`; numerically, iff `t > tol * K`.

Contains the following parameters:
-`silent`: bool setting the optimization solver used to silent (true) or not (false)
-`tol`: tolerance of the method
-`linear_program_solver`: solver used for the linear subproblem solved in the method
-`solver_options`: additional JuMP options to be given to the solver
-`K`: bound on the direction, to keep the linear program bounded
"""
struct MFCQDirectionPrimal <: AbstractMFCQDirectionMethod
    silent::Bool
    tol::Float64
    linear_program_solver::DataType
    solver_options::Tuple{Vararg{Pair}}
    K::Float64
end

"""
    MFCQDirectionPrimal(linear_program_solver; kwargs...)

Create an MFCQDirectionPrimal where all fields can be specified as keyword arguments, a linear program solver must be provided.
The following default values are set
-`silent`: true
-`tol`: 1e-8
-`solver_options`: () i.e. none
-`K`: 1
"""
MFCQDirectionPrimal(linear_program_solver::DataType; silent = true, tol = 1e-8, solver_options = (), K = 1) = MFCQDirectionPrimal(silent, tol, linear_program_solver, solver_options, K)

"""
    MFCQDirectionDual <: AbstractMFCQDirectionMethod

Composite type for the method checking the dual form of the direction condition. By Motzkin's
theorem of the alternative, the direction condition fails iff there exist `λ_ineq ≥ 0`, `λ_ineq ≠ 0`
and `λ_eq` such that `J_eqᵀ λ_eq + J_ineqᵀ λ_ineq = 0`. This is tested with the linear program
```
max_λ       sum(λ_ineq)
subject to  Ĵ_eqᵀ λ_eq + Ĵ_ineqᵀ λ_ineq == 0
            0 <= λ_ineq <= K
```
with `Ĵ` the row-normalized Jacobian. Its optimal value is either `0` (the condition holds) or at least `K`
(the condition fails), and the condition is declared to hold iff the optimal value is `≤ tol * K`.

Contains the following parameters:
-`silent`: bool setting the optimization solver used to silent (true) or not (false)
-`tol`: tolerance of the method
-`linear_program_solver`: solver used for the linear subproblem solved in the method
-`solver_options`: additional JuMP options to be given to the solver
-`K`: bound on the multipliers of the inequality constraints, to keep the linear program bounded
"""
struct MFCQDirectionDual <: AbstractMFCQDirectionMethod
    silent::Bool
    tol::Float64
    linear_program_solver::DataType
    solver_options::Tuple{Vararg{Pair}}
    K::Float64
end

"""
    MFCQDirectionDual(linear_program_solver; kwargs...)

Create an MFCQDirectionDual where all fields can be specified as keyword arguments, a linear program solver must be provided.
The following default values are set
-`silent`: true
-`tol`: 1e-8
-`solver_options`: () i.e. none
-`K`: 1
"""
MFCQDirectionDual(linear_program_solver::DataType; silent = true, tol = 1e-8, solver_options = (), K = 1) = MFCQDirectionDual(silent, tol, linear_program_solver, solver_options, K)

# Normalize each row of Jac to unit Euclidean norm. Zero rows are kept as is.
# Return the normalized matrix and the norms used for the scaling (1 for zero rows).
function _normalize_rows(Jac)
    J = sparse(Jac)
    T = eltype(J)
    row_norms = zeros(T, size(J, 1))
    rows = rowvals(J)
    vals = nonzeros(J)
    for k in eachindex(vals)
        row_norms[rows[k]] += vals[k]^2
    end
    row_norms .= sqrt.(row_norms)
    row_norms[iszero.(row_norms)] .= one(T)
    return Diagonal(one(T) ./ row_norms) * J, row_norms
end

function _check_K(K)
    if K <= 0
        throw(DomainError(K, " K must be positive"))
    end
end

function _mfcq_model(solver, solver_options, silent)
    model = Model(optimizer_with_attributes(solver, solver_options...))
    if silent
        set_silent(model)
    end
    return model
end

"""
    check_MFCQ_direction(Jac, n_eq, method::MFCQDirectionPrimal)

Check the direction condition of the MFCQ by solving the linear program described in [`MFCQDirectionPrimal`](@ref).
The first `n_eq` rows of `Jac` are the equality constraints, the other rows the active inequality constraints (with the convention c(x) ≤ 0).

Return
A named tuple with 3 fields:
-`holds`: `true` if the direction condition holds
-`direction`: the optimal direction `d`, which satisfies `J_ineq * d < 0` if the condition holds
-`slack`: the optimal value `t` (computed with the row-normalized Jacobian), `Inf` if there is no inequality constraint
"""
function check_MFCQ_direction(Jac, n_eq, method::MFCQDirectionPrimal)
    n_jac, n = size(Jac)
    n_ineq = n_jac - n_eq
    K = method.K
    _check_K(K)

    # Without inequality constraints, the direction condition holds trivially (d = 0)
    if n_ineq == 0
        return (holds = true, direction = zeros(n), slack = Inf)
    end

    J, _ = _normalize_rows(Jac)

    model = _mfcq_model(method.linear_program_solver, method.solver_options, method.silent)

    @variable(model, -K <= d[1:n] <= K)
    @variable(model, t)
    if n_eq != 0
        @constraint(model, J[1:n_eq, :] * d .== 0)
    end
    @constraint(model, J[(n_eq+1):n_jac, :] * d .<= -t)
    @objective(model, Max, t)

    optimize!(model)

    if termination_status(model) != OPTIMAL
        error("Linear subproblem failed to converge : $(termination_status(model))")
    end

    t_sol = value(t)
    return (holds = t_sol > method.tol * K, direction = value.(d), slack = t_sol)
end


"""
    check_MFCQ_direction(Jac, n_eq, method::MFCQDirectionDual)

Check the direction condition of the MFCQ by solving the linear program described in [`MFCQDirectionDual`](@ref).
The first `n_eq` rows of `Jac` are the equality constraints, the other rows the active inequality constraints (with the convention c(x) ≤ 0).

Return
A named tuple with 3 fields:
-`holds`: `true` if the direction condition holds
-`multipliers`: the optimal `λ = [λ_eq; λ_ineq]`, rescaled to the original Jacobian. If the condition fails,
  it is a certificate: `λ_ineq ≥ 0`, `λ_ineq ≠ 0` and `Jacᵀ λ ≈ 0`.
-`value`: the optimal value `sum(λ_ineq)` of the linear program (computed with the row-normalized Jacobian)
"""
function check_MFCQ_direction(Jac, n_eq, method::MFCQDirectionDual)
    n_jac, n = size(Jac)
    n_ineq = n_jac - n_eq
    K = method.K
    _check_K(K)

    # Without inequality constraints, the direction condition holds trivially
    if n_ineq == 0
        return (holds = true, multipliers = zeros(n_jac), value = 0.0)
    end

    J, row_norms = _normalize_rows(Jac)

    model = _mfcq_model(method.linear_program_solver, method.solver_options, method.silent)

    @variable(model, λ[1:n_jac])
    set_lower_bound.(λ[(n_eq+1):n_jac], 0.0)
    set_upper_bound.(λ[(n_eq+1):n_jac], K)
    @constraint(model, transpose(J) * λ .== 0)
    @objective(model, Max, sum(λ[(n_eq+1):n_jac]))

    optimize!(model)

    if termination_status(model) != OPTIMAL
        error("Linear subproblem failed to converge : $(termination_status(model))")
    end

    obj = objective_value(model)
    # λ is computed for the normalized rows J = D⁻¹ Jac: Jᵀλ = Jacᵀ (D⁻¹ λ)
    λ_sol = value.(λ) ./ row_norms
    return (holds = obj <= method.tol * K, multipliers = λ_sol, value = obj)
end
