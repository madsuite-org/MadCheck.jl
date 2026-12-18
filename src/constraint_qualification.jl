"""
    build_work_jacobian(nlp, x, active::ActiveSet)

Jacobian at `x` of the equality constraints, the fixed variables, and the active constraints and bounds of `active`,
written with the convention c(x) ≤ 0 for the active inequalities (rows active at their lower bound are negated).
It can be given to the methods of `jacobian_degeneracy.jl` and `MFCQ_direction_condition.jl`.

Return
-`J_work`: the Jacobian, with its rows in the order: equality constraints, fixed variables, constraints active at their
  lower bound, at their upper bound, variables at their lower bound, at their upper bound
-`indices`: index of the constraint or variable of each row of `J_work`
-`is_con`: whether each row of `J_work` is a constraint (`true`) or a bound (`false`)
"""
function build_work_jacobian(nlp, x, active::ActiveSet)
    n = NLPModels.get_nvar(nlp)
    jac = NLPModels.get_ncon(nlp) > 0 ? sparse(NLPModels.jac(nlp, x)) : spzeros(0, n)
    jfix, ifix = nlp.meta.jfix, nlp.meta.ifix
    lc, uc, lb, ub = active.lower_constraints, active.upper_constraints, active.lower_bounds, active.upper_bounds

    J_work = vcat(
        jac[jfix, :],
        _selection_rows(ifix, n),
        -jac[lc, :],
        jac[uc, :],
        -_selection_rows(lb, n),
        _selection_rows(ub, n),
    )
    indices = vcat(jfix, ifix, lc, uc, lb, ub)
    is_con = vcat(trues(length(jfix)), falses(length(ifix)), trues(length(lc) + length(uc)), falses(length(lb) + length(ub)))
    return J_work, indices, is_con
end

# Dependent sets of rows of J_work, as named tuples (constraints, bounds), without the empty sets
function _dependent_sets(J_work, indices, is_con, method)
    sets = [split_cons_bounds(rows, indices, is_con) for rows in find_degenerate(J_work, method)]
    return filter(s -> !(isempty(s.constraints) && isempty(s.bounds)), sets)
end

"""
    check_LICQ(S::StationaryKKTSystem; degeneracy_method = DegenJacQR())

Check the linear independence constraint qualification with the KKT system `S` of the equality-constrained problem
obtained from an active set (see [`StationaryKKTSystem`](@ref)). In [`madcheck`](@ref), `S` is the KKT system returned by
the crossover: no function is evaluated, and the MadCore KKT system (with its symbolic analysis) is reused.

Eliminating the fixed variables and the variables at an active bound, the LICQ holds iff the Jacobian `J` of the equality
and active constraints, restricted to the free variables, has full row rank, i.e. iff the matrix `[I Jᵀ; J 0]` is
nonsingular with inertia `(n_free, 0, m)`. This matrix is assembled and factorized in `S` with MadCore.
The method `degeneracy_method` (see `jacobian_degeneracy.jl`) is also applied to `J`, to identify the dependent constraints.
As the bounds are eliminated, a dependent set lists the constraints whose gradients, restricted to the free variables,
are linearly dependent (its field `bounds` is empty); use [`build_work_jacobian`](@ref) and [`find_degenerate`](@ref)
for an analysis that includes the bounds.

Return a named tuple with the fields
-`holds`: `true` if the LICQ holds (nonsingular matrix with the right inertia, and no dependent set found)
-`inertia`: inertia `(npos, nzero, nneg)` of `[I Jᵀ; J 0]` (`nothing` if it is not computed)
-`dependent_constraints`: list of named tuples `(constraints, bounds)`, each one a set of dependent constraints
"""
function check_LICQ(S::StationaryKKTSystem; degeneracy_method::AbstractDegenJacMethod = DegenJacQR())
    nf, m = S.n, S.m
    inertia = nothing
    if m == 0
        return (holds = true, inertia = inertia, dependent_constraints = NamedTuple{(:constraints, :bounds), Tuple{Vector{Int}, Vector{Int}}}[])
    elseif nf == 0
        # Every variable is eliminated: the gradients of the constraints vanish on the free variables
        return (holds = false, inertia = inertia, dependent_constraints = [(constraints = copy(S.rows), bounds = Int[])])
    end
    rank_ok = if m > nf
        false
    else
        fact = factorize_projection!(S)
        inertia = fact.inertia
        !fact.singular && (inertia === nothing || inertia == (nf, 0, m))
    end
    dependent = _dependent_sets(jacobian(S), S.rows, trues(m), degeneracy_method)
    return (holds = rank_ok && isempty(dependent), inertia = inertia, dependent_constraints = dependent)
end

"""
    check_LICQ(nlp, x, active::ActiveSet; degeneracy_method = DegenJacQR(), linear_solver = MadCore.MumpsSolver)

Check the linear independence constraint qualification at `x`, for the active set `active`: the KKT system of
[`ActiveSetModel`](@ref)`(nlp, active)` is built at `x` with MadCore, then [`check_LICQ`](@ref)`(S)` is applied to it.
After a crossover, call `check_LICQ(result.kkt)` instead to reuse its KKT system.
"""
function check_LICQ(
    nlp, x, active::ActiveSet;
    degeneracy_method::AbstractDegenJacMethod = DegenJacQR(),
    linear_solver = MadCore.MumpsSolver,
)
    S = StationaryKKTSystem(nlp, x, zeros(NLPModels.get_ncon(nlp)), active; linear_solver = linear_solver)
    return check_LICQ(S; degeneracy_method = degeneracy_method)
end

"""
    check_MFCQ(nlp, x, active::ActiveSet; degeneracy_method = DegenJacQR(), direction_method = MFCQDirectionPrimal(HiGHS.Optimizer))

Check the Mangasarian-Fromovitz constraint qualification at `x`, for the active set `active`: the equality constraints
(and fixed variables) must be linearly independent, which is checked with `degeneracy_method`, and the direction condition
must hold, which is checked with `direction_method` (see `MFCQ_direction_condition.jl`).

Return a named tuple with 3 fields:
-`holds`: `true` if the MFCQ holds, i.e. the equality constraints are linearly independent and the direction condition holds
-`direction_solution`: the return of the direction method employed (see [`check_MFCQ_direction`](@ref)), with a field `holds` for the direction condition
-`dependent_constraints`: list of named tuples with 2 fields: `constraints` and `bounds` corresponding to a set of dependent equality constraints/bounds.
"""
function check_MFCQ(
    nlp, x, active::ActiveSet;
    degeneracy_method::AbstractDegenJacMethod = DegenJacQR(),
    direction_method::AbstractMFCQDirectionMethod = MFCQDirectionPrimal(HiGHS.Optimizer),
)
    n_eq = length(nlp.meta.jfix) + length(nlp.meta.ifix)
    Jac, _ = build_work_jacobian(nlp, x, active)
    direction = check_MFCQ_direction(Jac, n_eq, direction_method)

    Jac_eq, indices, is_con = build_work_jacobian(nlp, x, ActiveSet())
    dependent = _dependent_sets(Jac_eq, indices, is_con, degeneracy_method)

    return (holds = direction.holds && isempty(dependent), direction_solution = direction, dependent_constraints = dependent)
end

"""
    check_dulmage_mendelsohn(nlp, x, active::ActiveSet; tol = 1e-8)

Compute the Jacobian of the equality and active constraints at `x` (see [`build_work_jacobian`](@ref)), then create the
factor graph between constraints and variables, where a constraint depends on a variable if the corresponding entry of the
Jacobian is larger than `tol` in absolute value. Then apply the Dulmage-Mendelsohn decomposition [DulmageandMendelsohn-1958](@cite)
to the factor graph; this method is based on the paper [Dulmage-Mendelsohn_method-2023](@cite).

Return
A named tuple with three fields `variables`, `constraints` and `bounds`,
Each are a named tuple with the following fields:
-`oc`: Overconstrained elements
-`uc`: Underconstrained elements
-`sq`: Well defined elements (square set)

References:
[DulmageandMendelsohn-1958] Dulmage and Mendelsohn - 1958 - Coverings of Bipartite Graphs

[Dulmage-Mendelsohn_method-2023] Parker, Nicholson, Siirola, Biegler - 2023 - Applications of the Dulmage–Mendelsohn decomposition for debugging
nonlinear optimization problems
"""
function check_dulmage_mendelsohn(nlp, x, active::ActiveSet; tol::Float64 = 1e-8)
    Jac, indices, is_con = build_work_jacobian(nlp, x, active)
    n_jac, n = size(Jac)
    A = collect(1:n)
    B = collect(1:n_jac)
    E = Tuple{Int64,Int64}[]

    I, J , V = findnz(Jac)
    for k in 1:length(V)
        if abs(V[k]) > tol
            push!(E, (J[k], I[k]))
        end
    end

    dm_var, dm_con = dulmage_mendelsohn(A, B, E)

    dm_split = map(rows -> split_cons_bounds(rows, indices, is_con), dm_con)
    dm_con_rep = map(s -> s.constraints, dm_split)
    dm_bound_rep = map(s -> s.bounds, dm_split)

    return (variables = dm_var, constraints = dm_con_rep, bounds = dm_bound_rep)
end
