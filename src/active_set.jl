"""
    AbstractActiveSetMethod

Base type for the different active set methods implemented
"""
abstract type AbstractActiveSetMethod end

"""
    BasicActiveSet <: AbstractActiveSetMethod

Composite type for the basic method consisting of running the test c(x) = 0,
contains one parameter
    `tol`: tolerance of the method
"""
struct BasicActiveSet <: AbstractActiveSetMethod
    tol::Float64
end

"""
    BasicActiveSet(; kwargs...)

Creates a BasicActiveSet with `tol` = 1e-8.

"""
BasicActiveSet(;tol = 1e-8) = BasicActiveSet(tol)

"""
    PrimalActiveSetLP <: AbstractActiveSetMethod

Composite type for the primal trust region method presented in [OberlinandWright-2006](@cite). We note that this method cannot detect weakly active constraints.
Contains the following fields:
-`silent`: bool setting the optimization solver used to silent (true) or not (false)
-`tol`: tolerance of the method
-`linear_program_solver`: linear solver used for the LP subproblem solved in the method
-`solver_options`: additional JuMP options to be given to the solver
-`ν`: penalty parameter, see [OberlinandWright-2006](@cite)
-`Δ`: trust region parameter, see [OberlinandWright-2006](@cite)

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming

"""
struct PrimalActiveSetLP <: AbstractActiveSetMethod
    silent::Bool
    tol::Float64
    linear_program_solver::DataType
    solver_options::Tuple{Vararg{Pair}}
    ν::Float64
    Δ::Float64
end

"""
    PrimalActiveSetLP(linear_program_solver; kwargs...)

Create a PrimalActiveSetLP where all fields can be specified as keyword arguments, a linear program solver and the trust region parameter must be provided.
The following default values are set
-`silent`: true
-`tol`: 1e-8
-`solver_options`: () i.e. none
-`ν`: NaN which is replaced by 2*max(norm(λ, Inf), 1) when the associated find_active() is used, with λ the multipliers of the problem
"""
PrimalActiveSetLP(linear_program_solver::DataType, Δ;silent = true, tol = 1e-8, solver_options = (), ν = NaN) = PrimalActiveSetLP(silent, tol, linear_program_solver, solver_options, ν,Δ)


"""
    PrimalDualActiveSetLPEC <: AbstractActiveSetMethod

Composite type for the method based on the primal-dual estimate presented in [OberlinandWright-2006](@cite)
Contains the following fields:
-`silent`: bool setting the optimization solver used to silent (true) or not (false)
-`tol`: tolerance of the method
-`solver`: solver used for the MILP subproblem solved in the method
-`solver_options`: additional JuMP options to be given to the solver
-`M`: big M constant, see [OberlinandWright-2006](@cite)
-`β`: positive test parameter, see [OberlinandWright-2006](@cite)
-`σ`: test parameter in (0,1), see [OberlinandWright-2006](@cite)

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming

"""
struct PrimalDualActiveSetLPEC <: AbstractActiveSetMethod
    silent::Bool
    tol::Float64
    solver::DataType
    solver_options::Tuple{Vararg{Pair}}
    M::Float64
    β::Float64
    σ::Float64
end

"""
    PrimalDualActiveSetLPEC(solver; kwargs...)

Create a PrimalDualActiveSetLPEC where all fields can be specified as keyword arguments, a MILP optimization solver must be provided.
The following default values are set:
-`silent`: true
-`tol`: 1e-8
-`solver_options`: () i.e. none
-`M`: NaN which is replaced by 10*max(norm(λ, Inf), norm(c_ineq, Inf), 1) when the associated find_active() is used, with c_ineq the inequality constraints and λ all the multipliers
-`β`: NaN which is replaced by 1/(m+n) when the associated find_active() is used, with n the number of variables and m of constraints
-`σ`: 0.75
"""
PrimalDualActiveSetLPEC(solver::DataType ;silent = true, tol = 1e-8, solver_options = (), M = NaN, β = NaN, σ = 0.75) = PrimalDualActiveSetLPEC(silent, tol, solver, solver_options, M, β, σ)

"""
    ApproximatePrimalDualActiveSetLPEC <: AbstractActiveSetMethod

Composite type for the linear programming approximation to the method based on the primal-dual estimate presented in [OberlinandWright-2006](@cite)
Contains the following fields:
-`silent`: bool setting the optimization solver used to silent (true) or not (false)
-`tol`: tolerance of the method
-`linear_program_solver`: linear solver used for the LP subproblem solved in the method
-`solver_options`: additional JuMP options to be given to the solver
-`β`: positive test parameter, see [OberlinandWright-2006](@cite)
-`σ`: test parameter in (0,1), see [OberlinandWright-2006](@cite)

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming

"""

struct ApproximatePrimalDualActiveSetLPEC <: AbstractActiveSetMethod
    silent::Bool
    tol::Float64
    linear_program_solver::DataType
    solver_options::Tuple{Vararg{Pair}}
    β::Float64
    σ::Float64
end

"""
    ApproximatePrimalDualActiveSetLPEC(linear_program_solver; kwargs...)

Create an ApproximatePrimalDualActiveSetLPEC where all fields can be specified as keyword arguments, linear_program_solver must be provided.
The following default values are set:
-`silent`: true
-`tol`: 1e-8
-`solver_options`: () i.e. none
-`β`: NaN which is replaced by 1/(m+n) when the associated find_active() is used, with n the number of variables and m of constraints
-`σ`: 0.90
"""
ApproximatePrimalDualActiveSetLPEC(linear_program_solver::DataType ;silent = true, tol = 1e-8, solver_options = (), β = NaN, σ = 0.90) = ApproximatePrimalDualActiveSetLPEC(silent, tol, linear_program_solver, solver_options, β, σ)


"""
    ActiveSet

Active inequality constraints and bounds, with the side at which each one is active.
Equality constraints and fixed variables (`lvar == uvar`) are always active and are not stored.

Fields:
-`lower_constraints`, `upper_constraints`: indices of the constraints active at their lower (`c(x) = lcon`) or upper (`c(x) = ucon`) bound
-`lower_bounds`, `upper_bounds`: indices of the variables at their lower (`x = lvar`) or upper (`x = uvar`) bound
"""
struct ActiveSet
    lower_constraints::Vector{Int}
    upper_constraints::Vector{Int}
    lower_bounds::Vector{Int}
    upper_bounds::Vector{Int}
    function ActiveSet(lc, uc, lb, ub)
        return new(sort(unique(Int.(lc))), sort(unique(Int.(uc))), sort(unique(Int.(lb))), sort(unique(Int.(ub))))
    end
end

ActiveSet(; lower_constraints = Int[], upper_constraints = Int[], lower_bounds = Int[], upper_bounds = Int[]) =
    ActiveSet(lower_constraints, upper_constraints, lower_bounds, upper_bounds)

"Indices of the active inequality constraints, sorted."
active_constraints(a::ActiveSet) = sort(vcat(a.lower_constraints, a.upper_constraints))
"Indices of the variables at an active bound, sorted."
active_bounds(a::ActiveSet) = sort(vcat(a.lower_bounds, a.upper_bounds))

Base.:(==)(a::ActiveSet, b::ActiveSet) =
    a.lower_constraints == b.lower_constraints && a.upper_constraints == b.upper_constraints &&
    a.lower_bounds == b.lower_bounds && a.upper_bounds == b.upper_bounds
Base.hash(a::ActiveSet, h::UInt) = hash((a.lower_constraints, a.upper_constraints, a.lower_bounds, a.upper_bounds), h)
Base.isempty(a::ActiveSet) = isempty(active_constraints(a)) && isempty(active_bounds(a))

function Base.show(io::IO, a::ActiveSet)
    print(io, "ActiveSet(constraints: lower $(a.lower_constraints), upper $(a.upper_constraints); ",
              "bounds: lower $(a.lower_bounds), upper $(a.upper_bounds))")
end

# Convert the inequality rows of `form` detected as active into an ActiveSet, the side of each row
# being the closest bound
function _active_set(form::StandardForm, rows)
    lc, uc, lb, ub = Int[], Int[], Int[], Int[]
    for r in rows
        i = form.idx_ineq[r]
        if form.is_con_ineq[r]
            push!(form.sign_con[i] > 0 ? uc : lc, i)
        else
            push!(form.sign_var[i] > 0 ? ub : lb, i)
        end
    end
    return ActiveSet(lc, uc, lb, ub)
end

"""
    find_active(nlp, x, y, zl, zu, method::BasicActiveSet)

Find the active inequality constraints ``c_i`` matching their lower-bound (``c_i(x) = lb_i``) or their upper-bound (``c_i(x) = ub_i``) at the point `x`

Return an [`ActiveSet`](@ref).

"""
function find_active(nlp, x, y, zl, zu, method::BasicActiveSet)
    form = standard_form(nlp, x)

    rows = findall(form.c_ineq .>= -method.tol)

    return _active_set(form, rows)
end

"""
    find_active(nlp, x, y, zl, zu, method::PrimalActiveSetLP)

Implement the primal trust region method presented in [OberlinandWright-2006](@cite). It finds the active set at a solution from a primal-dual point `(x, y, zl, zu)` close to it.
We note that this method cannot detect weakly active constraints.

Return an [`ActiveSet`](@ref).

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming
"""
function find_active(nlp, x, y, zl, zu, method::PrimalActiveSetLP)
    tol = method.tol


    form = standard_form(nlp, x)
    n = form.nvar

    g = NLPModels.grad(nlp, x)

    c_eq, J_eq = form.c_eq, form.J_eq
    n_eq = length(c_eq)

    # The LP subproblem uses the raw form c_low ≤ c ≤ c_upp of the inequality constraints
    c_ineq = form.val_ineq
    c_low = form.low_ineq
    c_upp = form.upp_ineq
    J_ineq = form.J_ineq_raw
    n_ineq = length(c_ineq)

    # Parameter calculation
    if isnan(method.ν)
        ν = 2 * max(norm(y,Inf), norm(zl, Inf), norm(zu, Inf), 1)
    else
        ν = method.ν
    end
    Δ = method.Δ

    # Error testing
    if Δ <= 0
        throw(DomainError(Δ, "Δ must be positive"))
    end
    if ν <= 0
        throw(DomainError(ν, "ν must be positive"))
    end

    # Sub problem resolution
    model = Model(optimizer_with_attributes(method.linear_program_solver,  method.solver_options...))

    if method.silent
        set_silent(model)
    end

    @variable(model, -Δ <=  d[1:n] <= Δ)    # Trust region constraint

    if n_eq != 0
        @variable(model, u[1:n_eq] >= 0)
        @variable(model, v[1:n_eq] >= 0)

        @constraint(model, J_eq * d + c_eq == u - v)

        @expression(model, slackCost_eq, ν * (sum(u)+sum(v)))
    else
        @expression(model, slackCost_eq, 0.)
    end

    if n_ineq != 0
        @variable(model,  r[1:n_ineq] >= 0)

        for i in 1:n_ineq
            if isfinite(c_upp[i])
                @constraint(model, J_ineq[i,:]' * d + c_ineq[i] <= c_upp[i] + r[i])
            end
            if isfinite(c_low[i])
                @constraint(model, J_ineq[i,:]' * d + c_ineq[i] >= c_low[i] - r[i])
            end
        end

        @expression(model, slackCost_ineq, ν * sum(r))
    else
        @expression(model, slackCost_ineq, 0.)
    end

    @objective(model, Min, dot(g,d) + slackCost_eq + slackCost_ineq)

    optimize!(model)

    if termination_status(model) != OPTIMAL
        error("LP subproblem failed to converge : $(termination_status(model))")
    end

    d_sol = value.(d)

    # Active set test
    c_lin = c_ineq + J_ineq * d_sol
    rows = findall((c_lin .>= c_upp .- tol) .| (c_lin .<= c_low .+ tol))

    return _active_set(form, rows)
end

"""
    find_active(nlp, x, y, zl, zu, method::PrimalDualActiveSetLPEC)

Implements the method based on the primal-dual estimate presented in [OberlinandWright-2006](@cite). It finds the active set at a solution from a primal-dual point `(x, y, zl, zu)` close to it.

Return an [`ActiveSet`](@ref).

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming
"""
function find_active(nlp, x, y, zl, zu, method::PrimalDualActiveSetLPEC)
    tol = method.tol


    form = standard_form(nlp, x)
    n = form.nvar
    m = form.ncon

    g = NLPModels.grad(nlp, x)

    c_eq = form.c_eq
    n_eq = length(c_eq)
    Jt_eq = transpose(form.J_eq)

    # For inequality constraints, we use the convention c(x) <= 0
    c_ineq = form.c_ineq
    n_ineq = length(c_ineq)
    Jt_ineq = transpose(form.J_ineq)

    # Parameter calculation
    if isnan(method.M)
        # Floor at 1: M = 0 (e.g. at an exact solution with zero multipliers) would make the LPEC degenerate
        M = 10 * max(norm(c_ineq, Inf), norm(y, Inf), norm(zu, Inf), norm(zl, Inf), 1)
    else
        M = method.M
    end
    if isnan(method.β)
        β = 1/(m+n)
    else
        β = method.β
    end

    σ = method.σ

    # Error testing
    if M <= 0
        throw(DomainError(M, " M must be positive"))
    end
    if β <= 0
        throw(DomainError(β, " β must be positive"))
    end
    if σ <= 0 || σ >=1
        throw(DomainError(σ, "σ must be in (0,1)"))
    end


    # Sub problem resolution
    model = Model(optimizer_with_attributes(method.solver,  method.solver_options...))

    if method.silent
        set_silent(model)
    end

    @variable(model, u[1:n]>=0)
    @variable(model, v[1:n]>=0)

    if n_eq != 0
        @variable(model, λ_eq[1:n_eq])
        @expression(model, Jtprod_eq, Jt_eq * λ_eq)
    else
        @expression(model, Jtprod_eq, zeros(n))
    end

    if n_ineq != 0
        @variable(model,  λ_ineq[1:n_ineq] >= 0)
        @variable(model, s[1:n_ineq])
        @variable(model, ζ[1:n_ineq], Bin)
        set_lower_bound.(s, max.(c_ineq, zeros(n_ineq)))

        @constraint(model, -c_ineq - s .<= -c_ineq .* ζ)
        @constraint(model, λ_ineq - s .<= M*(1 .- ζ))


        @expression(model, Jtprod_ineq, Jt_ineq * λ_ineq)
        @expression(model, slackCost, sum(s))
    else
        @expression(model, Jtprod_ineq, zeros(n))
        @expression(model, slackCost, 0.)
    end

    @constraint(model, Jtprod_eq + Jtprod_ineq + g == u - v)

    @objective(model, Min, slackCost + sum(u) + sum(v))

    optimize!(model)

    if termination_status(model) != OPTIMAL
        error("LP subproblem failed to converge : $(termination_status(model))")
    end

    ω = objective_value(model) + norm(c_eq,1)

    if ω < -tol
        throw(DomainError(ω, "Optimal value of subproblem is negative"))
    end

    ω = clamp(ω, 0., Inf)      # TODO better way to deal with the case where ω is in [-tol, 0) ?

    # Active set test
    rows = findall(c_ineq .>= -(β*ω)^σ - tol)

    return _active_set(form, rows)
end


"""
    find_active(nlp, x, y, zl, zu, method::ApproximatePrimalDualActiveSetLPEC)

Implements the linear programming approximation of the method based on the primal-dual estimate presented in [OberlinandWright-2006](@cite). It finds the active set at a solution from a primal-dual point `(x, y, zl, zu)` close to it.

Return an [`ActiveSet`](@ref).

# Reference
[OberlinandWright-2006] Oberlin and Wright - 2006 - Active Set Identification in Nonlinear Programming
"""
function find_active(nlp, x, y, zl, zu, method::ApproximatePrimalDualActiveSetLPEC)
    tol = method.tol


    form = standard_form(nlp, x)
    n = form.nvar
    m = form.ncon

    g = NLPModels.grad(nlp, x)

    c_eq = form.c_eq
    n_eq = length(c_eq)
    Jt_eq = transpose(form.J_eq)

    # For inequality constraints, we use the convention c(x) <= 0
    c_ineq = form.c_ineq
    n_ineq = length(c_ineq)
    Jt_ineq = transpose(form.J_ineq)

    neg_idx = findall(x -> x<-tol, c_ineq)
    pos_idx = setdiff(1:n_ineq, neg_idx)

    # Parameter calculation
    # Floor at 1 and scale by 10: a tight K_1 = ‖y‖∞ clips nearby multipliers and can trigger LP presolve issues
    K_1 = 10 * max(norm(c_ineq, Inf), norm(y, Inf), norm(zl, Inf), norm(zu, Inf), 1)

    if isnan(method.β)
        β = 1/(m+n)
    else
        β = method.β
    end
    σ = method.σ

    # Error testing
    if β <= 0
        throw(DomainError(β, " β must be positive"))
    end
    if σ <= 0 || σ >=1
        throw(DomainError(σ, "σ must be in (0,1)"))
    end

    # Sub problem resolution
    model = Model(optimizer_with_attributes(method.linear_program_solver,  method.solver_options...))

    if method.silent
        set_silent(model)
    end


    @variable(model, u[1:n]>=0)
    @variable(model, v[1:n]>=0)

    if n_eq != 0
        @variable(model, λ_eq[1:n_eq])
        @expression(model, Jtprod_eq, Jt_eq * λ_eq)
    else
        @expression(model, Jtprod_eq, zeros(n))
    end

    if n_ineq != 0
        @variable(model,  K_1 >= λ_ineq[1:n_ineq] >= 0)

        @expression(model, Jtprod_ineq, Jt_ineq * λ_ineq)
        @expression(model, ineqCost, -dot(c_ineq[neg_idx], λ_ineq[neg_idx]))
    else
        @expression(model, Jtprod_ineq, zeros(n))
        @expression(model, ineqCost, 0.)
    end

    @constraint(model, Jtprod_eq + Jtprod_ineq + g == u - v)

    @objective(model, Min, ineqCost + sum(u) + sum(v))

    optimize!(model)

    if termination_status(model) != OPTIMAL
        error("LP subproblem failed to converge : $(termination_status(model))")
    end

    if n_eq != 0
        λ_eq_sol = value.(λ_eq)
    else
        λ_eq_sol = Float64[]
    end

    if n_ineq != 0
        λ_ineq_sol = value.(λ_ineq)
    else
        λ_ineq_sol = Float64[]
    end

    #TODO find a better solution than clamp() to ensure ρ_sup is positive (under tol)
    ρ_sup = sum(clamp(-c_ineq[i] * λ_ineq_sol[i], 0., Inf)^(1/2) for i in neg_idx; init=0.) +
            sum(c_ineq[pos_idx]) +
            norm(c_eq, 1) +
            norm(Jt_ineq * λ_ineq_sol + Jt_eq * λ_eq_sol + g, 1
    )

    if ρ_sup < -tol
        throw(DomainError(ρ_sup, "test bound ρ_sup is negative"))
    end
    ρ_sup = clamp(ρ_sup, 0., Inf) #TODO same question here

    # Active set test
    rows = findall(c_ineq .>= -(β*ρ_sup)^σ - tol)

    return _active_set(form, rows)
end
