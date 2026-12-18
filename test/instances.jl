
using JuMP
using NLPModelsJuMP

function hs15_model()
    model = Model()
    uvar = [0.5, Inf]
    x0 = [-2, 1]
    @variable(model, x[i = 1:2] <= uvar[i], start = x0[i])
    @objective(model, Min, 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2)
    @constraint(model, x[1] * x[2] - 1 ≥ 0)
    @constraint(model, x[1] + x[2]^2 ≥ 0)
    return MathOptNLPModel(model)
end

function hs15_model_no_start()
    model = Model()
    uvar = [0.5, Inf]
    @variable(model, x[i = 1:2] <= uvar[i])
    @objective(model, Min, 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2)
    @constraint(model, x[1] * x[2] - 1 ≥ 0)
    @constraint(model, x[1] + x[2]^2 ≥ 0)
    return MathOptNLPModel(model)
end

function unfeasable_hs15_model()
    model = Model()
    uvar = [0.5, Inf]
    @variable(model, x[i = 1:2] <= uvar[i])
    @objective(model, Min, 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2)
    @constraint(model, x[1] * x[2] - 1 ≥ 0)
    @constraint(model, x[1] + x[2]^2 ≥ 0)
    @constraint(model, x[1] * x[2] <= 0)
    return MathOptNLPModel(model)
end



#=
    Toy problem with a known closed-form KKT point, used to test
    the KKT residual checker and the active set identification:

    min   (x1 - 3)² + (x2 - 2)² + (x3 - 2)²
    s.t.  -10 ≤ x1 + x2 ≤ 2      (range,    active at its upper bound)
          x2 - x1 ≥ -10          (lower,    inactive)
          x3 - x2 == -0.5        (equality)
          x1 ≤ 0.5               (bound,    active)
          x3 ≥ -5                (bound,    inactive)

    Solution: x = (0.5, 1.5, 1.0), with multipliers (convention ∇f + Jᵀy - zl + zu = 0)
    y_rng = 3, y_low = 0, y_eq = 2, zl = 0, zu = (2, 0, 0).
    Strict complementarity and LICQ hold at the solution.
=#
function kkt_toy_model()
    model = Model()
    lvar = [-Inf, -Inf, -5.0]
    uvar = [0.5, Inf, Inf]
    @variable(model, lvar[i] <= x[i = 1:3] <= uvar[i], start = 0.0)
    @objective(model, Min, (x[1] - 3)^2 + (x[2] - 2)^2 + (x[3] - 2)^2)
    @constraint(model, -10 <= x[1] + x[2] <= 2)
    @constraint(model, x[2] - x[1] >= -10)
    @constraint(model, x[3] - x[2] == -0.5)
    return MathOptNLPModel(model)
end

# Exact primal-dual solution of `kkt_toy_model`, with the same fields as MadNLP's results
function kkt_toy_solution(nlp)
    y = zeros(3)
    y[only(nlp.meta.jrng)] = 3.0
    y[only(nlp.meta.jlow)] = 0.0
    y[only(nlp.meta.jfix)] = 2.0
    return (
        solution = [0.5, 1.5, 1.0],
        multipliers = y,
        multipliers_L = zeros(3),
        multipliers_U = [2.0, 0.0, 0.0],
    )
end

# Unconstrained problem: no constraints, no bounds
function unconstrained_model()
    model = Model()
    @variable(model, x[1:2], start = 0.0)
    @objective(model, Min, (x[1] - 1)^2 + (x[2] + 1)^2)
    return MathOptNLPModel(model)
end

# LICQ fails but MFCQ holds at the solution x = (0, 0): three active constraints in ℝ²
function licq_fails_mfcq_holds_model()
    model = Model()
    @variable(model, x[1:2] >= 0)
    @objective(model, Min, x[1] + x[2])
    @constraint(model, x[1] + x[2] >= 0)
    return MathOptNLPModel(model)
end

# Two identical equality constraints: MFCQ fails everywhere
function dependent_equalities_model()
    model = Model()
    @variable(model, x[1:2])
    @objective(model, Min, x[1]^2 + x[2]^2)
    @constraint(model, x[1] + x[2] == 1)
    @constraint(model, x[1] + x[2] == 1)
    return MathOptNLPModel(model)
end

# Equality constraint whose gradient vanishes at its only feasible point x1 = 0
function zero_gradient_equality_model()
    model = Model()
    @variable(model, x[1:2])
    @objective(model, Min, x[1] + x[2]^2)
    @constraint(model, x[1]^2 == 0)
    return MathOptNLPModel(model)
end

# Convex QP with 10 variables where a lower bound (x1 ≥ 0), an inequality (x2 + x3 ≥ 0)
# and an equality are active at the solution (the equality pulls all the variables below their
# targets i/2): the null space of the active Jacobian has dimension 7
function sosc_qp_model()
    model = Model()
    n = 10
    @variable(model, x[i = 1:n], start = 0.0)
    set_lower_bound(x[1], 0.0)
    @objective(model, Min, sum((x[i] - i / 2)^2 for i in 1:n) + 0.3 * x[1] * x[2] - 0.4 * x[3] * x[4] + 0.2 * x[5] * x[9])
    @constraint(model, x[2] + x[3] >= 0)
    @constraint(model, sum(x) == 5)
    return MathOptNLPModel(model)
end

# x = 0 is a stationary point (with y = 0), but not a minimum: the Hessian
# diag(2, -2, 2, 2, 2, 2) has negative curvature on the null space of x1 + x2 + x3 = 0
function sosc_saddle_model()
    model = Model()
    @variable(model, x[1:6], start = 0.0)
    @objective(model, Min, x[1]^2 - x[2]^2 + sum(x[i]^2 for i in 3:6))
    @constraint(model, x[1] + x[2] + x[3] == 0)
    return MathOptNLPModel(model)
end

# min (x - 1)² s.t. x ≤ 0.5: the bound is strongly active at x = 0.5, with multiplier zu = 1
function active_bound_model()
    model = Model()
    @variable(model, x <= 0.5, start = 0.0)
    @objective(model, Min, (x - 1)^2)
    return MathOptNLPModel(model)
end

# min (x - 1)² s.t. x ≤ 2: the bound is inactive at the solution x = 1
function inactive_bound_model()
    model = Model()
    @variable(model, x <= 2.0, start = 0.0)
    @objective(model, Min, (x - 1)^2)
    return MathOptNLPModel(model)
end

# Maximization problem (not supported by madcheck)
function maximization_model()
    model = Model()
    @variable(model, 0 <= x <= 1)
    @objective(model, Max, x)
    return MathOptNLPModel(model)
end

function degenerate_bt4_model()
    x0 = [
        4.0382,
        -2.9470,
        -0.09115,
    ]

    model = JuMP.Model()
    @variable(model, x[i=1:3], start=x0[i])
    @objective(model, Min, x[1] - x[2] + x[2]^3)
    @expression(model, circ, -25 + x[1]^2 + x[2]^2 + x[3]^2)
    @constraint(model, circ == 0)
    @constraint(model, x[1] + x[2] + x[3] == 1)
    # Degenerate constraint
    @constraint(model, circ - circ^2 == 0)
    return MathOptNLPModel(model)
end

function degen_30303_model()
    lb = [0.0, 0.0, -Inf]
    model = Model()
    @variable(model,  x[i=1:3] >= lb[i])
    @objective(model, Min, 0.1*x[1] + 0.1*x[2] + 0.8*x[3])
    @constraint(model, -x[1] - x[2] - x[3] + 1 >= 0)
    @constraint(model, -x[1] - x[2] + x[3] + 1 >= 0)
    @constraint(model, -x[1]*x[2] - (x[1] + x[2] + x[3] - 1)*(x[1] + x[2] - x[3] - 1) >= 0)
    return MathOptNLPModel(model)
end

function degen_scs_1_model()
    model = Model()
    @variable(model, x >= 0)
    @objective(model, Min, x^2)
    return MathOptNLPModel(model)
end

function degen_scs_2_model()
    model = Model()
    @variable(model, x)
    @objective(model, Min, x^2)
    @constraint(model, -x <= 0.0)
    return MathOptNLPModel(model)
end

function degen_sosc_1_model()
    model = Model()
    @variable(model, -1<=x<=1)
    @objective(model, Min, 0.)
    return MathOptNLPModel(model)
end

function degen_sosc_2_model()
    model = Model()
    @variable(model, x[1:2])
    @objective(model, Min, x[1]^4 + x[1]*x[2])
    @constraint(model, x[2] == 0)
    return MathOptNLPModel(model)
end
