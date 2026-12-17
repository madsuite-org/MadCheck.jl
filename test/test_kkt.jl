
# Replace some fields of a (named tuple) solution
_with(sol; kwargs...) = merge(sol, (; kwargs...))
# Copy of v with v[i] = val
_setindex(v, val, i) = (w = copy(v); w[i] = val; w)

@testset "KKT residual checker" begin
    @testset "MadNLP solutions satisfy KKT" begin
        for (name, nlp, tol) in [
            # Interior-point solutions keep complementarity ≈ μ > 0 at termination, hence the 1e-6 tolerance
            ("hs15", hs15_model(), 1e-6),
            ("toy", kkt_toy_model(), 1e-6),
            ("unconstrained", unconstrained_model(), 1e-6),
        ]
            results = madnlp(nlp; print_level=MadNLP.ERROR)
            @test results.status == MadNLP.SOLVE_SUCCEEDED
            chk = MadCheck.check_kkt_residuals(nlp, point(results)...)
            @testset "$name" begin
                @test chk.inf_du <= tol
                @test chk.inf_pr <= tol
                @test chk.inf_cc_var <= tol
                @test chk.inf_cc_con <= tol
            end
        end
    end

    @testset "Degenerate problem: unscaled residual detects diverging multipliers" begin
        # LICQ fails on bt4: MadNLP converges in its *scaled* dual residual, but the multipliers
        # diverge (~1e20) and the unscaled stationarity residual is far from zero.
        nlp = degenerate_bt4_model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        chk = MadCheck.check_kkt_residuals(nlp, point(results)...)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test maximum(abs, results.multipliers) > 1e10
        @test chk.inf_pr <= 1e-6
        @test chk.inf_du > 1.0
    end

    nlp = kkt_toy_model()
    sol = kkt_toy_solution(nlp)
    irng = only(nlp.meta.jrng)
    ilow = only(nlp.meta.jlow)
    ifix = only(nlp.meta.jfix)

    @testset "Exact KKT point" begin
        chk = MadCheck.check_kkt_residuals(nlp, point(sol)...)
        @test chk.inf_du <= 1e-12
        @test chk.inf_pr <= 1e-12
        @test chk.inf_cc_var <= 1e-12
        @test chk.inf_cc_con <= 1e-12
    end

    @testset "MadNLP uses the same sign convention" begin
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        @test results.solution ≈ sol.solution atol = 1e-6
        @test results.multipliers ≈ sol.multipliers atol = 1e-6
        @test results.multipliers_L ≈ sol.multipliers_L atol = 1e-6
        @test results.multipliers_U ≈ sol.multipliers_U atol = 1e-6
    end

    @testset "Primal infeasibility" begin
        # Violates the bound x1 ≤ 0.5 only (all constraints remain satisfied)
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; solution = [0.6, 1.4, 0.9]))...)
        @test chk.inf_pr ≈ 0.1 atol = 1e-12
        # Violates the range constraint x1 + x2 ≤ 2 only
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; solution = [0.4, 1.7, 1.2]))...)
        @test chk.inf_pr ≈ 0.1 atol = 1e-12
        # Violates the equality constraint only
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; solution = [0.5, 1.5, 1.3]))...)
        @test chk.inf_pr ≈ 0.3 atol = 1e-12
    end

    @testset "Dual infeasibility" begin
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers_U = [3.0, 0.0, 0.0]))...)
        @test chk.inf_du ≈ 1.0 atol = 1e-12
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers = _setindex(sol.multipliers, 2.5, ifix)))...)
        @test chk.inf_du ≈ 0.5 atol = 1e-12
    end

    @testset "Complementarity of the bounds" begin
        # Wrong sign on an active bound
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers_U = [-2.0, 0.0, 0.0]))...)
        @test chk.inf_cc_var ≈ 2.0 atol = 1e-12
        # Multiplier on an inactive bound (x3 ≥ -5 has slack 6)
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers_L = [0.0, 0.0, 1.0]))...)
        @test chk.inf_cc_var ≈ 1.0 atol = 1e-12
        # Multiplier on an infinite bound
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers_U = [2.0, 1.0, 0.0]))...)
        @test chk.inf_cc_var ≈ 1.0 atol = 1e-12
        # Negative multiplier on an inactive bound
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers_L = [0.0, 0.0, -1.0]))...)
        @test chk.inf_cc_var ≈ 1.0 atol = 1e-12
    end

    @testset "Complementarity of the inequality constraints" begin
        # Wrong sign on a constraint active at its upper bound (slack to lower bound is 12)
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers = _setindex(sol.multipliers, -3.0, irng)))...)
        @test chk.inf_cc_con ≈ 3.0 atol = 1e-12
        # Correct sign, but the constraint is inactive (slack 11)
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers = _setindex(sol.multipliers, -0.5, ilow)))...)
        @test chk.inf_cc_con ≈ 0.5 atol = 1e-12
        # Multiplier pointing to an infinite upper bound
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers = _setindex(sol.multipliers, 0.5, ilow)))...)
        @test chk.inf_cc_con ≈ 0.5 atol = 1e-12
        # Equality multipliers are free: no complementarity violation
        chk = MadCheck.check_kkt_residuals(nlp, point(_with(sol; multipliers = _setindex(sol.multipliers, -2.0, ifix)))...)
        @test chk.inf_cc_con <= 1e-12
        @test chk.inf_cc_var <= 1e-12
    end
end
