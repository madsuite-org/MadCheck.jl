
@testset "Strict complementarity" begin
    @testset "Threshold" begin
        @test MadCheck.complementarity_threshold(0.0) == 1e-6
        @test MadCheck.complementarity_threshold(1e-8) ≈ 1e-3
        @test MadCheck.complementarity_threshold(1e-8; tol = 1e-1) == 1e-1
        @test MadCheck.complementarity_threshold(1e-8; factor = 100.0) ≈ 1e-2
    end

    @testset "Interior-point solutions" begin
        # Weakly active bound / constraint at the solution
        for (nlp, wc, wb) in [(degen_scs_1_model(), Int[], [1]), (degen_scs_2_model(), [1], Int[])]
            results = madnlp(nlp; print_level=MadNLP.ERROR)
            chk = MadCheck.check_SCS(nlp, point(results)...)
            @test !chk.holds
            @test chk.weakly_active_constraints == wc
            @test chk.weakly_active_bounds == wb
            @test chk.μ > 0
            @test chk.threshold ≈ 10 * sqrt(chk.μ)
        end
        # Strict complementarity holds
        for nlp in [hs15_model(), kkt_toy_model(), sosc_qp_model()]
            results = madnlp(nlp; print_level=MadNLP.ERROR)
            @test MadCheck.check_SCS(nlp, point(results)...).holds
        end
    end

    @testset "The threshold must adapt to interior-point solutions" begin
        # With a fixed tiny threshold, the weakly active bound (s ≈ λ ≈ √μ) is missed
        nlp = degen_scs_1_model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        @test MadCheck.check_SCS(nlp, point(results)...; tol = 1e-12, factor = 0.0).holds
        @test !MadCheck.check_SCS(nlp, point(results)...).holds
    end

    @testset "Exact points" begin
        # Weakly active bound: x = 0, zl = 0
        nlp = degen_scs_1_model()
        chk = MadCheck.check_SCS(nlp, [0.0], Float64[], [0.0], [0.0])
        @test !chk.holds
        @test chk.weakly_active_bounds == [1]
        @test chk.μ == 0 && chk.threshold == 1e-6
        # Strongly active bound
        @test MadCheck.check_SCS(nlp, [0.0], Float64[], [1.0], [0.0]).holds
        # Exact solution of the toy problem
        nlp = kkt_toy_model()
        @test MadCheck.check_SCS(nlp, point(kkt_toy_solution(nlp))...).holds
        # Weakly active range constraint: multiplier of the active range constraint set to zero
        sol = kkt_toy_solution(nlp)
        y = copy(sol.multipliers)
        y[only(nlp.meta.jrng)] = 0.0
        chk = MadCheck.check_SCS(nlp, sol.solution, y, sol.multipliers_L, sol.multipliers_U)
        @test chk.weakly_active_constraints == [only(nlp.meta.jrng)]
        @test isempty(chk.weakly_active_bounds)
    end

    @testset "Average complementarity avoids outlier inflation" begin
        # One slightly perturbed active constraint + an interior inactive bound (slack = 0.01, mult = 1e-6):
        # with average μ and default factor = 10, the interior bound is not falsely flagged as weakly active
        nlp = kkt_toy_model()
        sol = kkt_toy_solution(nlp)
        x = [0.49, 1.51, -4.99]   # x3 - (-5) = 0.01 (interior), x1 + x2 = 2 (active)
        zl = [0.0, 0.0, 1e-6]
        zu = [2.0, 0.0, 0.0]      # (0.5 - 0.49) * 2.0 = 0.02 would inflate max(s*λ), but average μ stays smaller
        chk = MadCheck.check_SCS(nlp, x, sol.multipliers, zl, zu; factor = 10.0)
        @test chk.μ < 0.02
    end

    @testset "Equality constraints and fixed variables are ignored" begin
        nlp = dependent_equalities_model()
        @test MadCheck.check_SCS(nlp, [0.5, 0.5], [0.0, 0.0], zeros(2), zeros(2)).holds
    end
end
