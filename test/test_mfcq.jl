
_mfcq_methods() = [
    "Primal" => MadCheck.MFCQDirectionPrimal(HiGHS.Optimizer),
    "Dual" => MadCheck.MFCQDirectionDual(HiGHS.Optimizer),
]

# Check that the output of a direction method is a valid certificate of its verdict
function _valid_certificate(out, J, n_eq; tol = 1e-6)
    n_jac = size(J, 1)
    if haskey(out, :direction)   # primal: a strictly feasible direction when the condition holds
        out.holds || return true
        d = out.direction
        eq_ok = n_eq == 0 || norm(J[1:n_eq, :] * d, Inf) <= tol
        ineq_ok = n_jac == n_eq || maximum(J[(n_eq+1):end, :] * d) < 0
        return eq_ok && ineq_ok
    else                         # dual: a nonzero λ_ineq ≥ 0 with Jᵀλ = 0 when the condition fails
        out.holds && return true
        λ = out.multipliers
        λ_ineq = λ[(n_eq+1):end]
        return norm(J' * λ, Inf) <= tol && all(λ_ineq .>= -tol) && maximum(λ_ineq) > tol
    end
end

@testset "MFCQ direction condition" begin
    # (name, Jac, n_eq, direction condition holds?)
    # Rows: n_eq equalities first, then active inequalities with the convention c(x) ≤ 0
    cases = [
        ("LICQ fails, MFCQ holds",          [-1.0 0; 0 -1; -1 -1],     0, true),
        ("opposite inequalities",           [1.0 0; -1 0],             0, false),
        ("eq + inequalities, fails",        [1.0 1; 1 0; 0 1],         1, false),
        ("eq + inequality, holds",          [1.0 1; -1 0],             1, true),
        ("dependent eqs, inequality holds", [1.0 0; 1 0; 0 1],         2, true),
        ("rows scaled by 1e-9, holds",      [1e-9 0; 0 1e-9],          0, true),
        ("rows scaled by 1e9, fails",       [1e9 0; -1e-3 0],          0, false),
        ("nearly opposite (1e-12), fails",  [1.0 0; -1 1e-12],         0, false),
        ("zero gradient, fails",            [0.0 0; 1 0],              0, false),
        ("single inequality, holds",        [3.0 4.0],                 0, true),
    ]
    for (name, J, n_eq, expected) in cases, (mname, method) in _mfcq_methods()
        @testset "$mname: $name" begin
            out = MadCheck.check_MFCQ_direction(sparse(J), n_eq, method)
            @test out.holds == expected
            @test _valid_certificate(out, J, n_eq)
        end
    end

    @testset "$mname: invariance to K" for (mname, M) in ["Primal" => MadCheck.MFCQDirectionPrimal, "Dual" => MadCheck.MFCQDirectionDual]
        for (name, J, n_eq, expected) in cases, K in [1e-3, 1e3]
            @test MadCheck.check_MFCQ_direction(sparse(J), n_eq, M(HiGHS.Optimizer; K = K)).holds == expected
        end
    end

    @testset "$mname: no inequality constraint" for (mname, method) in _mfcq_methods()
        @test MadCheck.check_MFCQ_direction(sparse([1.0 0]), 1, method).holds
        @test MadCheck.check_MFCQ_direction(spzeros(0, 2), 0, method).holds
    end

    @testset "$mname: invalid K" for (mname, M) in ["Primal" => MadCheck.MFCQDirectionPrimal, "Dual" => MadCheck.MFCQDirectionDual]
        @test_throws DomainError MadCheck.check_MFCQ_direction(sparse([1.0 0]), 0, M(HiGHS.Optimizer; K = 0))
    end
end

@testset "Zero Jacobian is degenerate" begin
    Z = spzeros(2, 3)
    @test MadCheck.find_degenerate(Z, MadCheck.DegenJacSVD()) == [[1, 2]] ||
          Set(Set.(MadCheck.find_degenerate(Z, MadCheck.DegenJacSVD()))) == Set([Set([1]), Set([2])])
    @test MadCheck.find_degenerate(Z, MadCheck.DegenJacQR()) == [[1, 2]]
    @test MadCheck.find_degenerate(Z, MadCheck.DegenHunterJac(HiGHS.Optimizer, 1e4)) == [[1], [2]]
    @test isempty(MadCheck.find_degenerate(spzeros(0, 3), MadCheck.DegenJacSVD()))
end

@testset "check_MFCQ" begin
    basic = MadCheck.BasicActiveSet(tol = 1e-6)
    lpec = MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)
    degen = MadCheck.DegenJacSVD()
    mfcq(nlp, P, method, direction) = MadCheck.check_MFCQ(
        nlp, P.solution, MadCheck.find_active(nlp, point(P)..., method);
        degeneracy_method = degen, direction_method = direction,
    )
    licq(nlp, P, method) = MadCheck.check_LICQ(nlp, P.solution, MadCheck.find_active(nlp, point(P)..., method); degeneracy_method = degen)

    @testset "$mname" for (mname, direction) in _mfcq_methods()
        # MFCQ fails at the solution of degen_30303 (direction condition)
        nlp = degen_30303_model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        out = mfcq(nlp, results, lpec, direction)
        @test !out.holds
        @test !out.direction_solution.holds
        @test isempty(out.dependent_constraints)

        # LICQ, hence MFCQ, holds on the toy problem and hs15
        nlp = kkt_toy_model()
        @test licq(nlp, kkt_toy_solution(nlp), basic).holds
        @test mfcq(nlp, kkt_toy_solution(nlp), basic, direction).holds
        nlp = hs15_model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        @test licq(nlp, results, basic).holds
        @test mfcq(nlp, results, basic, direction).holds

        # LICQ fails but MFCQ holds
        nlp = licq_fails_mfcq_holds_model()
        sol = (solution = [0.0, 0.0], multipliers = [0.0], multipliers_L = [1.0, 1.0], multipliers_U = [0.0, 0.0])
        @test !licq(nlp, sol, basic).holds
        @test mfcq(nlp, sol, basic, direction).holds

        # Dependent equality constraints: the direction condition holds but not the MFCQ
        nlp = dependent_equalities_model()
        sol = (solution = [0.5, 0.5], multipliers = [0.0, 0.0], multipliers_L = [0.0, 0.0], multipliers_U = [0.0, 0.0])
        out = mfcq(nlp, sol, basic, direction)
        @test out.direction_solution.holds
        @test !out.holds
        @test Set(only(out.dependent_constraints).constraints) == Set([1, 2])

        # Equality constraint with a zero gradient
        nlp = zero_gradient_equality_model()
        sol = (solution = [0.0, 0.0], multipliers = [0.0], multipliers_L = [0.0, 0.0], multipliers_U = [0.0, 0.0])
        out = mfcq(nlp, sol, basic, direction)
        @test !out.holds
        @test only(out.dependent_constraints).constraints == [1]
        @test !licq(nlp, sol, basic).holds
    end
end
