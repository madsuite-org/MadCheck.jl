
@testset "ActiveSetModel" begin
    nlp = kkt_toy_model()
    irng, ilow, ifix = only(nlp.meta.jrng), only(nlp.meta.jlow), only(nlp.meta.jfix)
    active = MadCheck.ActiveSet(upper_constraints = [irng], upper_bounds = [1])
    model = MadCheck.ActiveSetModel(nlp, active)

    @test model.rows == sort([irng, ifix])
    @test NLPModels.get_ncon(model) == 2
    @test NLPModels.get_lcon(model) == NLPModels.get_ucon(model)
    @test NLPModels.get_lcon(model)[findfirst(==(irng), model.rows)] == 2.0
    @test NLPModels.get_lcon(model)[findfirst(==(ifix), model.rows)] == -0.5
    # x1 is fixed at its upper bound, the other bounds are dropped
    @test NLPModels.get_lvar(model) == [0.5, -Inf, -Inf]
    @test NLPModels.get_uvar(model) == [0.5, Inf, Inf]

    x = [0.3, -1.2, 2.1]
    y = [1.5, -0.7]
    y_full = zeros(3)
    y_full[model.rows] .= y
    v = [0.4, 1.1, -2.0]
    @test NLPModels.obj(model, x) == NLPModels.obj(nlp, x)
    @test NLPModels.grad(model, x) == NLPModels.grad(nlp, x)
    @test NLPModels.cons(model, x) ≈ NLPModels.cons(nlp, x)[model.rows]
    @test Matrix(NLPModels.jac(model, x)) ≈ Matrix(NLPModels.jac(nlp, x))[model.rows, :]
    @test NLPModels.jprod(model, x, v) ≈ NLPModels.jprod(nlp, x, v)[model.rows]
    @test NLPModels.jtprod(model, x, y) ≈ NLPModels.jtprod(nlp, x, y_full)
    @test Matrix(NLPModels.hess(model, x, y)) ≈ Matrix(NLPModels.hess(nlp, x, y_full))
    @test NLPModels.hprod(model, x, y, v) ≈ NLPModels.hprod(nlp, x, y_full, v)

    # MadCore removes the fixed variable
    cb = MadCheck.MadCore.create_callback(MadCheck.MadCore.SparseCallback, model)
    @test cb.nvar == 2
    @test isempty(cb.ind_ineq) && isempty(cb.ind_lb) && isempty(cb.ind_ub)

    # Invalid active sets
    @test_throws ArgumentError MadCheck.ActiveSetModel(nlp, MadCheck.ActiveSet(upper_constraints = [ifix]))
    @test_throws ArgumentError MadCheck.ActiveSetModel(nlp, MadCheck.ActiveSet(upper_constraints = [ilow]))
    @test_throws ArgumentError MadCheck.ActiveSetModel(nlp, MadCheck.ActiveSet(lower_bounds = [1]))
end

@testset "Crossover" begin
    nlp = kkt_toy_model()
    sol = kkt_toy_solution(nlp)
    irng = only(nlp.meta.jrng)
    expected = MadCheck.ActiveSet(upper_constraints = [irng], upper_bounds = [1])

    function test_exact(cr, sol; atol = 1e-10)
        @test cr.status == :success
        @test cr.x ≈ sol.solution atol = atol
        @test cr.y ≈ sol.multipliers atol = atol
        @test cr.zl ≈ sol.multipliers_L atol = atol
        @test cr.zu ≈ sol.multipliers_U atol = atol
    end

    @testset "From the MadNLP solution" begin
        results = madnlp(nlp; print_level = MadNLP.ERROR)
        cr = MadCheck.crossover(nlp, results.solution, results.multipliers, expected)
        test_exact(cr, sol; atol = 1e-12)
        @test cr.residual <= 1e-10
        @test cr.iterations <= 2
        @test cr.active_set == expected
        @test !cr.regularized
    end

    @testset "From a perturbed point" begin
        rng = Random.MersenneTwister(4)
        x0 = sol.solution .+ 1e-2 .* randn(rng, 3)
        y0 = sol.multipliers .+ 1e-2 .* randn(rng, 3)
        test_exact(MadCheck.crossover(nlp, x0, y0, expected), sol; atol = 1e-12)
    end

    @testset "Nonlinear problem (hs15): fast local convergence" begin
        nlp15 = hs15_model()
        results = madnlp(nlp15; print_level = MadNLP.ERROR)
        active = MadCheck.find_active(nlp15, point(results)..., MadCheck.BasicActiveSet(tol = 1e-6))
        x0 = results.solution .+ [1e-3, -1e-3]
        cr = MadCheck.crossover(nlp15, x0, results.multipliers, active)
        @test cr.status == :success
        @test cr.iterations <= 6
        kkt = MadCheck.check_kkt_residuals(nlp15, cr.x, cr.y, cr.zl, cr.zu)
        @test max(kkt.inf_pr, kkt.inf_du, kkt.inf_cc_var, kkt.inf_cc_con) <= 1e-10
        # Newton's method did not converge within max_iter
        @test MadCheck.crossover(nlp15, x0, results.multipliers, active; max_iter = 0).status == :not_converged
    end

    @testset "Correction of the active set" begin
        # Missing active bound: the crossover point violates x1 ≤ 0.5, which is added back
        cr = MadCheck.crossover(nlp, sol.solution, sol.multipliers, MadCheck.ActiveSet(upper_constraints = [irng]))
        test_exact(cr, sol)
        @test cr.active_set == expected
        @test cr.active_set_updates == 1
        # Missing active constraint
        cr = MadCheck.crossover(nlp, sol.solution, sol.multipliers, MadCheck.ActiveSet(upper_bounds = [1]))
        test_exact(cr, sol)
        @test cr.active_set == expected
        # Inactive bound wrongly fixed: its multiplier has the wrong sign, it is released
        nlp_b = inactive_bound_model()
        cr = MadCheck.crossover(nlp_b, [2.0], Float64[], MadCheck.ActiveSet(upper_bounds = [1]))
        @test cr.status == :success
        @test cr.x ≈ [1.0]
        @test isempty(cr.active_set)
        @test cr.active_set_updates == 1
        # No correction allowed
        cr = MadCheck.crossover(nlp, sol.solution, sol.multipliers, MadCheck.ActiveSet(upper_constraints = [irng]);
                                max_active_set_updates = 0)
        @test cr.status == :active_set_inconsistent
        @test cr.added == MadCheck.ActiveSet(upper_bounds = [1])
    end

    @testset "verify_active_set" begin
        v = MadCheck.verify_active_set(nlp, point(sol)..., expected)
        @test v.consistent
        y = copy(sol.multipliers)
        y[irng] = -1.0
        v = MadCheck.verify_active_set(nlp, sol.solution, y, sol.multipliers_L, sol.multipliers_U, expected)
        @test !v.consistent
        @test v.released == MadCheck.ActiveSet(upper_constraints = [irng])
        @test isempty(v.added)
    end

    @testset "The KKT system of the crossover is reused for LICQ and SOSC" begin
        for (model, active_of) in [
            (kkt_toy_model, nlp -> expected),
            (sosc_qp_model, nlp -> MadCheck.find_active(nlp, point(madnlp(nlp; print_level = MadNLP.ERROR))..., MadCheck.BasicActiveSet(tol = 1e-6))),
        ]
            nlp_k = model()
            results = madnlp(nlp_k; print_level = MadNLP.ERROR)
            active = active_of(nlp_k)
            cr = MadCheck.crossover(nlp_k, results.solution, results.multipliers, active)
            S = cr.kkt
            @test S isa MadCheck.StationaryKKTSystem
            @test S.kkt isa MadCheck.MadCore.SparseKKTSystem
            # Matrices stored in the KKT system: Jacobian and Hessian at the crossover point, on the free variables
            @test S.free == setdiff(1:NLPModels.get_nvar(nlp_k), MadCheck.active_bounds(cr.active_set))
            @test Matrix(MadCheck.jacobian(S)) ≈ Matrix(NLPModels.jac(nlp_k, cr.x))[S.rows, S.free]
            H = Matrix(NLPModels.hess(nlp_k, cr.x, cr.y))[S.free, S.free]
            @test Matrix(Symmetric(MadCheck.hessian_lower(S), :L)) ≈ H
            # No function evaluation for the LICQ and SOSC checks
            NLPModels.reset!(nlp_k)
            licq = MadCheck.check_LICQ(S)
            sosc = MadCheck.check_SOSC(S)
            @test NLPModels.neval_jac(nlp_k) == 0 && NLPModels.neval_hess(nlp_k) == 0
            @test NLPModels.neval_cons(nlp_k) == 0 && NLPModels.neval_grad(nlp_k) == 0
            # Same results as the stand-alone checks, which build their own KKT system
            licq_ref = MadCheck.check_LICQ(nlp_k, cr.x, cr.active_set)
            sosc_ref = MadCheck.check_SOSC(nlp_k, cr.x, cr.y, cr.zl, cr.zu, cr.active_set)
            @test licq.holds == licq_ref.holds && licq.inertia == licq_ref.inertia
            @test sosc.holds == sosc_ref.holds
            @test sosc.λmin ≈ sosc_ref.λmin
            @test sosc.inertia == sosc_ref.inertia
        end
        # No free variable: no MadCore KKT system, the LICQ fails if a constraint remains
        cr = MadCheck.crossover(licq_fails_mfcq_holds_model(), [0.0, 0.0], [-0.5], MadCheck.ActiveSet(lower_constraints = [1], lower_bounds = [1, 2]))
        @test cr.kkt.kkt === nothing
        licq = MadCheck.check_LICQ(cr.kkt)
        @test !licq.holds
        @test licq.dependent_constraints == [(constraints = [1], bounds = Int[])]
        @test MadCheck.check_SOSC(cr.kkt).holds   # trivial null space
    end

    @testset "Special cases" begin
        # Dependent equality constraints: the KKT matrix is singular and regularized
        nlp_d = dependent_equalities_model()
        cr = MadCheck.crossover(nlp_d, [0.4, 0.7], [0.0, 0.0], MadCheck.ActiveSet())
        @test cr.status == :success
        @test cr.regularized
        @test cr.x ≈ [0.5, 0.5] atol = 1e-8
        @test sum(cr.y) ≈ -1.0 atol = 1e-6
        # Unconstrained problem
        cr = MadCheck.crossover(unconstrained_model(), [0.0, 0.0], Float64[], MadCheck.ActiveSet())
        @test cr.status == :success
        @test cr.x ≈ [1.0, -1.0]
        # Every variable fixed at an active bound
        cr = MadCheck.crossover(active_bound_model(), [0.3], Float64[], MadCheck.ActiveSet(upper_bounds = [1]))
        @test cr.status == :success
        @test cr.x == [0.5]
        @test cr.zu ≈ [1.0]
        @test cr.iterations == 0
        # Dense linear solver
        cr = MadCheck.crossover(nlp, sol.solution, sol.multipliers, expected; linear_solver = MadCheck.MadCore.LapackCPUSolver)
        test_exact(cr, sol)
    end
end
