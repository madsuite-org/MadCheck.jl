
@testset "madcheck" begin
    solve(nlp) = madnlp(nlp; print_level = MadNLP.ERROR)

    @testset "Strict local minimizers" begin
        for model in [hs15_model, kkt_toy_model, sosc_qp_model, unconstrained_model, active_bound_model]
            nlp = model()
            results = solve(nlp)
            report = madcheck(nlp, results)
            @test report.status == :sosc_holds
            @test report.scs.holds
            @test report.crossover.status == :success
            @test report.licq.holds
            @test report.mfcq === nothing
            @test report.sosc.holds
            kkt = report.kkt_crossover
            @test max(kkt.inf_pr, kkt.inf_du, kkt.inf_cc_var, kkt.inf_cc_con) <= 1e-10
            @test report.crossover.x ≈ results.solution atol = 1e-6
        end
    end

    @testset "Crossover recovers the exact solution" begin
        nlp = kkt_toy_model()
        sol = kkt_toy_solution(nlp)
        report = madcheck(nlp, solve(nlp))
        @test report.active_set == MadCheck.ActiveSet(upper_constraints = [only(nlp.meta.jrng)], upper_bounds = [1])
        @test report.crossover.x ≈ sol.solution atol = 1e-12
        @test report.crossover.y ≈ sol.multipliers atol = 1e-12
        @test report.crossover.zu ≈ sol.multipliers_U atol = 1e-12
        # x1 fixed at its bound; 2 free variables and 2 active constraints: trivial null space
        @test report.sosc.dim_nullspace == 0
    end

    @testset "Input as vectors" begin
        nlp = hs15_model()
        results = solve(nlp)
        r1 = madcheck(nlp, results.solution, results.multipliers, results.multipliers_L, results.multipliers_U)
        r2 = madcheck(nlp, results)
        @test r1.status == r2.status == :sosc_holds
        @test r1.crossover.x == r2.crossover.x
    end

    @testset "Each failure mode" begin
        # Weakly active bound
        nlp = degen_scs_1_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :scs_fails
        @test report.scs.weakly_active_bounds == [1]
        @test report.crossover === nothing
        # LICQ and MFCQ fail
        nlp = degen_30303_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :mfcq_fails
        @test !report.licq.holds && !report.mfcq.holds
        @test report.sosc === nothing
        # LICQ fails but MFCQ holds
        nlp = licq_fails_mfcq_holds_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :licq_fails_mfcq_holds
        @test report.active_set == MadCheck.ActiveSet(lower_constraints = [1], lower_bounds = [1, 2])
        @test report.mfcq.holds
        # Dependent equality constraints: the crossover is regularized, then LICQ and MFCQ fail
        nlp = dependent_equalities_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :mfcq_fails
        @test Set(only(report.mfcq.dependent_constraints).constraints) ⊆ Set([1, 2])
        # SOSC fails at a stationary point that is not a minimum
        nlp = sosc_saddle_model()
        report = madcheck(nlp, zeros(6), [0.0], zeros(6), zeros(6))
        @test report.status == :sosc_fails
        @test report.sosc.λmin < 0
        # Singular reduced Hessian
        nlp = degen_sosc_2_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :sosc_fails
        @test report.sosc.status == :singular
        # The multipliers of MadNLP diverge (LICQ fails on bt4): the point is not a KKT point
        nlp = degenerate_bt4_model()
        report = madcheck(nlp, solve(nlp))
        @test report.status == :not_kkt
        @test report.scs === nothing
        # Newton's method cannot converge in 0 iteration from an inexact point
        nlp = hs15_model()
        report = madcheck(nlp, solve(nlp); max_newton_iter = 0)
        @test report.status == :crossover_failed
        # Non-finite inputs or residuals are rejected as :not_kkt (never forwarded to HiGHS)
        @test madcheck(nlp, [NaN, 1.0], zeros(2), zeros(2), zeros(2)).status == :not_kkt
        @test madcheck(nlp, [0.5, 2.0], [NaN, 0.0], zeros(2), zeros(2)).status == :not_kkt
        @test madcheck(nlp, [0.5, 2.0], zeros(2), [Inf, 0.0], zeros(2)).status == :not_kkt
    end

    @testset "Options" begin
        nlp = hs15_model()
        results = solve(nlp)
        @test madcheck(nlp, results; kkt_tol = 1e-20).status == :not_kkt
        @test madcheck(nlp, results; active_set_method = MadCheck.BasicActiveSet(tol = 1e-6)).status == :sosc_holds
        @test madcheck(nlp, results; linear_solver = MadCheck.MadCore.LapackCPUSolver).status == :sosc_holds
        @test madcheck(nlp, results; degeneracy_method = MadCheck.DegenJacSVD()).status == :sosc_holds
        opt = MadCheckOptions(scs_factor = 5.0)
        @test opt.scs_factor == 5.0 && opt.scs_tol == 1e-6

        # Tunable complementarity threshold: with a fixed tiny threshold the weakly active bound of
        # degen_scs_1 is missed at the interior-point solution, but it is detected at the crossover point
        nlp = degen_scs_1_model()
        report = madcheck(nlp, solve(nlp); scs_tol = 1e-12, scs_factor = 0.0)
        @test report.status == :scs_fails
        @test report.crossover.status == :success
        @test report.scs.weakly_active_bounds == [1]
        @test report.scs.μ == 0
    end

    @testset "Errors" begin
        nlp = maximization_model()
        @test_throws ArgumentError madcheck(nlp, [1.0], Float64[], [0.0], [1.0])
        nlp = hs15_model()
        @test_throws DimensionMismatch madcheck(nlp, zeros(3), zeros(2), zeros(2), zeros(2))
    end

    @testset "Report" begin
        nlp = hs15_model()
        report = madcheck(nlp, solve(nlp))
        txt = sprint(show, MIME"text/plain"(), report)
        @test occursin("sosc_holds", txt)
        @test occursin("Crossover", txt) && occursin("SOSC", txt)
        @test sprint(show, report) == "MadCheckReport(:sosc_holds)"
        nlp = degen_scs_1_model()
        @test occursin("weakly active", sprint(show, MIME"text/plain"(), madcheck(nlp, solve(nlp))))
    end
end
