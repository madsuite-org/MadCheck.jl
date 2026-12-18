"""
    madcheck(nlp, x, y, zl, zu; kwargs...)
    madcheck(nlp, stats; kwargs...)

Diagnose the primal-dual point `(x, y, zl, zu)` of the nonlinear program `nlp`, where `y` are the multipliers of
the constraints and `zl`, `zu` those of the bounds, with MadNLP's sign convention `∇f + Jᵀy - zl + zu = 0`.
`stats` can be any object with the fields `solution`, `multipliers`, `multipliers_L` and `multipliers_U`, such as
the output of MadNLP or a `SolverCore.GenericExecutionStats`.

The diagnosis runs the following stages, and stops at the first one that fails:
1. KKT residuals of the input point (see [`check_kkt_residuals`](@ref));
2. strict complementarity, with an adaptive threshold (see [`check_SCS`](@ref));
3. active set detection (see [`find_active`](@ref));
4. crossover: Newton's method on the equality-constrained problem obtained by dropping the inactive constraints and
   fixing the variables at their active bounds, with corrections of the active set (see [`crossover`](@ref));
5. LICQ (see [`check_LICQ`](@ref)), and the MFCQ if the LICQ fails (see [`check_MFCQ`](@ref));
6. if the LICQ holds, SOSC (see [`check_SOSC`](@ref)).

The LICQ and SOSC checks reuse the MadCore KKT system of the crossover, evaluated at the crossover point.

The keyword arguments are the fields of [`MadCheckOptions`](@ref). Return a [`MadCheckReport`](@ref).

Only minimization problems are supported.
"""
function madcheck(nlp::NLPModels.AbstractNLPModel, x::AbstractVector, y::AbstractVector, zl::AbstractVector, zu::AbstractVector; kwargs...)
    return madcheck(nlp, x, y, zl, zu, MadCheckOptions(; kwargs...))
end

function madcheck(nlp::NLPModels.AbstractNLPModel, stats; kwargs...)
    return madcheck(nlp, stats.solution, stats.multipliers, stats.multipliers_L, stats.multipliers_U; kwargs...)
end

function madcheck(
    nlp::NLPModels.AbstractNLPModel, x::AbstractVector, y::AbstractVector, zl::AbstractVector, zu::AbstractVector,
    opt::MadCheckOptions,
)
    n, m = NLPModels.get_nvar(nlp), NLPModels.get_ncon(nlp)
    NLPModels.get_minimize(nlp) || throw(ArgumentError("madcheck supports minimization problems only"))
    length(x) == n || throw(DimensionMismatch("x has length $(length(x)), expected $n"))
    length(y) == m || throw(DimensionMismatch("y has length $(length(y)), expected $m"))
    (length(zl) == n && length(zu) == n) || throw(DimensionMismatch("zl and zu must have length $n"))

    # 1. KKT residuals of the input point
    kkt = check_kkt_residuals(nlp, x, y, zl, zu)
    residuals = (kkt.inf_pr, kkt.inf_du, kkt.inf_cc_var, kkt.inf_cc_con)
    if !(all(isfinite, x) && all(isfinite, y) && all(isfinite, zl) && all(isfinite, zu)) ||
       !all(isfinite, residuals) || maximum(residuals) > opt.kkt_tol
        return MadCheckReport(:not_kkt, opt, kkt)
    end

    # 2. Strict complementarity
    scs = check_SCS(nlp, x, y, zl, zu; tol = opt.scs_tol, factor = opt.scs_factor)
    scs.holds || return MadCheckReport(:scs_fails, opt, kkt; scs = scs)

    # 3. Active set
    active = find_active(nlp, x, y, zl, zu, opt.active_set_method)

    # 4. Crossover
    cr = crossover(
        nlp, x, y, active;
        tol = opt.crossover_tol,
        max_iter = opt.max_newton_iter,
        max_active_set_updates = opt.max_active_set_updates,
        multiplier_tol = opt.scs_tol,
        feasibility_tol = opt.feasibility_tol,
        linear_solver = opt.linear_solver,
    )
    stages = (scs = scs, active_set = active, crossover = cr)
    if cr.status != :success
        status = cr.status == :not_converged ? :crossover_failed : :active_set_inconsistent
        return MadCheckReport(status, opt, kkt; stages...)
    end
    kkt_cr = check_kkt_residuals(nlp, cr.x, cr.y, cr.zl, cr.zu)
    stages = (stages..., kkt_crossover = kkt_cr)

    # Strict complementarity at the exact point (a constraint released by the crossover may sit at its bound)
    scs_cr = check_SCS(nlp, cr.x, cr.y, cr.zl, cr.zu; tol = opt.scs_tol, factor = opt.scs_factor)
    if !scs_cr.holds
        return MadCheckReport(:scs_fails, opt, kkt; merge(stages, (scs = scs_cr,))...)
    end

    # 5. Constraint qualifications
    # The MadCore KKT system of the crossover, evaluated at the crossover point, is reused for the LICQ and the SOSC
    licq = check_LICQ(cr.kkt; degeneracy_method = opt.degeneracy_method)
    stages = (stages..., licq = licq)
    if !licq.holds
        mfcq = check_MFCQ(nlp, cr.x, cr.active_set; degeneracy_method = opt.degeneracy_method, direction_method = opt.mfcq_method)
        status = mfcq.holds ? :licq_fails_mfcq_holds : :mfcq_fails
        return MadCheckReport(status, opt, kkt; stages..., mfcq = mfcq)
    end

    # 6. Second-order sufficient conditions
    sosc = check_SOSC(cr.kkt; tol = opt.sosc_tol)
    status = sosc.holds && sosc.status == :success ? :sosc_holds : :sosc_fails
    return MadCheckReport(status, opt, kkt; stages..., sosc = sosc)
end
