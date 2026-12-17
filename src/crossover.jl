#=
    Crossover: from an approximate primal-dual solution and an active set, compute the exact KKT point
    of the equality-constrained problem obtained by dropping the inactive constraints and fixing the
    variables at their active bound (ActiveSetModel), with Newton's method on its KKT conditions

        ∇f(x) + J(x)ᵀ y = 0,     c(x) = b.

    The whole computation goes through MadCore: SparseCallback (with MakeParameter to remove the fixed
    variables), SparseKKTSystem, and the factorization and solve routines of the KKT system.
=#

"""
    CrossoverResult

Result of [`crossover`](@ref).

Fields:
-`status`: `:success`, `:not_converged` (Newton's method did not converge) or `:active_set_inconsistent`
  (the active set could not be corrected within the allowed number of updates)
-`x`, `y`, `zl`, `zu`: refined primal-dual solution, in the variables and with the sign convention of the original problem
-`active_set`: final [`ActiveSet`](@ref), after the corrections
-`iterations`: total number of Newton iterations
-`residual`: final residual `max(‖∇f + Jᵀy‖∞, ‖c - b‖∞)` of the equality-constrained problem
-`active_set_updates`: number of corrections of the active set
-`regularized`: `true` if the KKT matrix was singular and had to be regularized (e.g. when LICQ fails)
-`released`, `added`: constraints and bounds whose activity was inconsistent at the last crossover
  (multiplier with a wrong sign or zero, resp. violated dropped constraint); empty when `status == :success`
"""
struct CrossoverResult{T}
    status::Symbol
    x::Vector{T}
    y::Vector{T}
    zl::Vector{T}
    zu::Vector{T}
    active_set::ActiveSet
    iterations::Int
    residual::T
    active_set_updates::Int
    regularized::Bool
    released::ActiveSet
    added::ActiveSet
end

_is_singular(ls) = !MadCore.is_factorized(ls) || (MadCore.is_inertia(ls) && MadCore.inertia(ls)[2] > 0)

_free_variables(cb, n) = cb.fixed_handler isa MadCore.MakeParameter ? collect(cb.fixed_handler.free) : collect(1:n)

# Newton's method on the KKT conditions of ActiveSetModel(nlp, active), started from (x0, y0)
function _newton_crossover(nlp, x0, y0, active::ActiveSet; tol, max_iter, linear_solver, regularization)
    T = eltype(x0)
    model = ActiveSetModel(nlp, active; x0 = x0)
    n, m = NLPModels.get_nvar(model), NLPModels.get_ncon(model)
    b = model.meta.lcon
    fixed = findall(model.meta.lvar .== model.meta.uvar)
    free = setdiff(1:n, fixed)

    x = copy(x0)
    x[fixed] .= model.meta.lvar[fixed]
    yk = Vector{T}(y0[model.rows])
    regularized = false
    iter = 0
    status = :not_converged

    if isempty(free)
        # Every variable is fixed: there is nothing to solve for, the point is a solution iff c(x) = b
        c = zeros(T, m)
        NLPModels.cons!(model, x, c)
        res = norm(c .- b, Inf)
        status = res <= tol ? :success : :not_converged
    else
        cb = MadCore.create_callback(MadCore.SparseCallback, model; fixed_variable_treatment = MadCore.MakeParameter)
        @assert _free_variables(cb, n) == free
        kkt = MadCore.create_kkt_system(MadCore.SparseKKTSystem, cb, linear_solver)
        MadCore.initialize!(kkt)
        nf = length(free)
        g, c, jty = zeros(T, nf), zeros(T, m), zeros(T, nf)
        rhs = MadCore.UnreducedKKTVector(kkt)

        # Residual of the KKT conditions at (xf, y); leaves g = ∇L, c = c(x) - b and the Jacobian in kkt
        function residual!(xf, y)
            MadCore.eval_grad_f_callback!(cb, xf, g)
            MadCore.eval_cons_callback!(cb, xf, c)
            c .-= b
            MadCore.eval_jac_callback!(cb, xf, kkt.jac_callback)
            MadCore.compress_jacobian!(kkt)
            MadCore.jtprod!(jty, kkt, y)
            g .+= jty
            return max(norm(g, Inf), norm(c, Inf))
        end

        xf = x[free]
        res = residual!(xf, yk)
        while res > tol && iter < max_iter
            iter += 1
            MadCore.eval_lag_hess_callback!(cb, xf, yk, kkt.hess)
            MadCore.compress_hessian!(kkt)

            # Factorize [W Jᵀ; J 0], with a regularization if it is singular
            δ = zero(T)
            for _ in 1:6
                fill!(kkt.pr_diag, δ)
                fill!(kkt.du_diag, -δ)
                MadCore.build_kkt!(kkt)
                MadCore.factorize_kkt!(kkt)
                _is_singular(kkt.linear_solver) || break
                δ = iszero(δ) ? T(regularization) : 100 * δ
                regularized = true
            end

            # Newton step
            fill!(MadCore.full(rhs), zero(T))
            MadCore.primal(rhs) .= .-g
            MadCore.dual(rhs) .= .-c
            MadCore.solve_kkt!(kkt, rhs)
            dx = copy(MadCore.primal(rhs))
            dy = copy(MadCore.dual(rhs))

            # Backtracking on the residual (the full step is accepted close to the solution)
            α = one(T)
            accepted = false
            for _ in 1:30
                xt, yt = xf .+ α .* dx, yk .+ α .* dy
                rt = residual!(xt, yt)
                if isfinite(rt) && rt <= (1 - 1e-4 * α) * res
                    xf, yk, res, accepted = xt, yt, rt, true
                    break
                end
                α /= 2
            end
            if !accepted
                res = residual!(xf, yk)
                break
            end
        end
        status = res <= tol ? :success : :not_converged
        x[free] .= xf
    end

    # Multipliers in the original problem
    y = zeros(T, NLPModels.get_ncon(nlp))
    y[model.rows] .= yk
    zl, zu = _bound_multipliers(nlp, x, y, active)
    return (status = status, x = x, y = y, zl = zl, zu = zu, iterations = iter, residual = res, regularized = regularized)
end

# Bound multipliers from the stationarity of the Lagrangian ∇f + Jᵀy - zl + zu = 0: signed for the
# variables at an active bound (so that a wrong sign can be detected), split by sign for the fixed variables
function _bound_multipliers(nlp, x, y, active::ActiveSet)
    T = eltype(x)
    r = NLPModels.grad(nlp, x)
    NLPModels.get_ncon(nlp) > 0 && (r .+= NLPModels.jtprod(nlp, x, y))
    n = length(x)
    zl, zu = zeros(T, n), zeros(T, n)
    for i in nlp.meta.ifix
        zl[i] = max(r[i], zero(T))
        zu[i] = max(-r[i], zero(T))
    end
    zl[active.lower_bounds] .= r[active.lower_bounds]
    zu[active.upper_bounds] .= .-r[active.upper_bounds]
    return zl, zu
end

"""
    verify_active_set(nlp, x, y, zl, zu, active; multiplier_tol = 1e-6, feasibility_tol = 1e-8)

Check that `active` is consistent with the primal-dual point `(x, y, zl, zu)` returned by the crossover:
- every active constraint and bound has a multiplier of the correct sign, larger than `multiplier_tol`
  (otherwise it should be *released*);
- every dropped constraint and bound is satisfied up to `feasibility_tol` (otherwise it should be *added*).

Return a named tuple `(consistent, released, added)`, where `released` and `added` are [`ActiveSet`](@ref)s.
"""
function verify_active_set(nlp, x, y, zl, zu, active::ActiveSet; multiplier_tol = 1e-6, feasibility_tol = 1e-8)
    lcon, ucon = NLPModels.get_lcon(nlp), NLPModels.get_ucon(nlp)
    lvar, uvar = NLPModels.get_lvar(nlp), NLPModels.get_uvar(nlp)
    c = NLPModels.cons(nlp, x)

    released = ActiveSet(
        filter(i -> -y[i] <= multiplier_tol, active.lower_constraints),
        filter(i -> y[i] <= multiplier_tol, active.upper_constraints),
        filter(i -> zl[i] <= multiplier_tol, active.lower_bounds),
        filter(i -> zu[i] <= multiplier_tol, active.upper_bounds),
    )

    inactive_cons = setdiff(1:length(c), nlp.meta.jfix, active_constraints(active))
    inactive_vars = setdiff(1:length(x), nlp.meta.ifix, active_bounds(active))
    added = ActiveSet(
        filter(i -> c[i] < lcon[i] - feasibility_tol, inactive_cons),
        filter(i -> c[i] > ucon[i] + feasibility_tol, inactive_cons),
        filter(i -> x[i] < lvar[i] - feasibility_tol, inactive_vars),
        filter(i -> x[i] > uvar[i] + feasibility_tol, inactive_vars),
    )
    return (consistent = isempty(released) && isempty(added), released = released, added = added)
end

function _update_active_set(a::ActiveSet, released::ActiveSet, added::ActiveSet)
    return ActiveSet(
        union(setdiff(a.lower_constraints, released.lower_constraints), added.lower_constraints),
        union(setdiff(a.upper_constraints, released.upper_constraints), added.upper_constraints),
        union(setdiff(a.lower_bounds, released.lower_bounds), added.lower_bounds),
        union(setdiff(a.upper_bounds, released.upper_bounds), added.upper_bounds),
    )
end

"""
    crossover(nlp, x, y, active::ActiveSet; kwargs...)

Refine the approximate primal-dual solution `(x, y)` of `nlp` into an exact KKT point, given the active set `active`.

Newton's method is applied to the KKT conditions of the equality-constrained problem [`ActiveSetModel`](@ref)`(nlp, active)`,
using a MadCore `SparseKKTSystem` and its factorization and solve routines. The result is then checked with
[`verify_active_set`](@ref): if a multiplier has a wrong sign or a dropped constraint is violated, the active set is
corrected (the inconsistent constraints are released or added) and the crossover is run again, from the last point.

Keyword arguments:
-`tol`: tolerance on the residual of the KKT conditions (default `1e-10`)
-`max_iter`: maximum number of Newton iterations per crossover (default `20`)
-`max_active_set_updates`: maximum number of corrections of the active set (default `5`)
-`multiplier_tol`, `feasibility_tol`: tolerances of [`verify_active_set`](@ref) (defaults `1e-6`, `1e-8`)
-`linear_solver`: MadCore linear solver (default `MadCore.MumpsSolver`)
-`regularization`: initial regularization of a singular KKT matrix (default `1e-8`)

Return a [`CrossoverResult`](@ref).
"""
function crossover(
    nlp::NLPModels.AbstractNLPModel, x::AbstractVector, y::AbstractVector, active::ActiveSet;
    tol = 1e-10,
    max_iter = 20,
    max_active_set_updates = 5,
    multiplier_tol = 1e-6,
    feasibility_tol = 1e-8,
    linear_solver = MadCore.MumpsSolver,
    regularization = 1e-8,
)
    xk, yk = Vector{Float64}(x), Vector{Float64}(y)
    seen = Set([active])
    iterations, updates, regularized = 0, 0, false
    while true
        nt = _newton_crossover(nlp, xk, yk, active; tol = tol, max_iter = max_iter,
                               linear_solver = linear_solver, regularization = regularization)
        iterations += nt.iterations
        regularized |= nt.regularized
        result(status, released = ActiveSet(), added = ActiveSet()) = CrossoverResult(
            status, nt.x, nt.y, nt.zl, nt.zu, active, iterations, nt.residual, updates, regularized, released, added,
        )
        nt.status == :success || return result(:not_converged)

        v = verify_active_set(nlp, nt.x, nt.y, nt.zl, nt.zu, active;
                              multiplier_tol = multiplier_tol, feasibility_tol = feasibility_tol)
        v.consistent && return result(:success)

        new_active = _update_active_set(active, v.released, v.added)
        if updates >= max_active_set_updates || new_active in seen
            return result(:active_set_inconsistent, v.released, v.added)
        end
        push!(seen, new_active)
        active = new_active
        updates += 1
        xk, yk = nt.x, nt.y
    end
end
