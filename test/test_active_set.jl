
# Compare active sets (ActiveSet or named tuple (active, active_boundary)) independently of the ordering and sides
_sets(a::MadCheck.ActiveSet) = (Set(MadCheck.active_constraints(a)), Set(MadCheck.active_bounds(a)))
_sets(a::NamedTuple) = (Set(a.active), Set(a.active_boundary))
_same_active(a, b) = _sets(a) == _sets(b)

# Perturb the primal solution of `sol` by a uniform noise of amplitude `dist`
function _perturb(sol, dist, rng)
    x = copy(sol.solution)
    x .+= dist .* (2 .* rand(rng, length(x)) .- 1)
    return merge(sol, (solution = x,))
end

# All the active set methods, for a given trust region radius Δ
_active_set_methods(Δ) = [
    "PrimalActiveSetLP" => MadCheck.PrimalActiveSetLP(HiGHS.Optimizer, Δ),
    "PrimalDualActiveSetLPEC" => MadCheck.PrimalDualActiveSetLPEC(HiGHS.Optimizer),
    "ApproximatePrimalDualActiveSetLPEC" => MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer),
]

@testset "Active set identification" begin
    @testset "hs15: perturbed MadNLP solution" begin
        nlp = hs15_model()
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        n = NLPModels.get_nvar(nlp)

        Random.seed!(20)
        new_point = deepcopy(results)
        max_dist = 1e-3
        for i in 1:n
            noise = 2*Random.rand() - 1
            new_point.solution[i] += (max_dist*noise)/n
        end

        active_solution = MadCheck.find_active(nlp, point(results)..., MadCheck.BasicActiveSet())
        for (name, method) in _active_set_methods(4*max_dist/n)
            @testset "$name" begin
                @test _same_active(MadCheck.find_active(nlp, point(new_point)..., method), active_solution)
            end
        end
    end

    nlp = kkt_toy_model()
    sol = kkt_toy_solution(nlp)
    # Expected: the range constraint (upper side) and the upper bound on x1
    expected = (active = [only(nlp.meta.jrng)], active_boundary = [1])

    @testset "Toy: sides of the active constraints and bounds" begin
        act = MadCheck.find_active(nlp, point(sol)..., MadCheck.BasicActiveSet())
        @test act == MadCheck.ActiveSet(upper_constraints = [only(nlp.meta.jrng)], upper_bounds = [1])
        @test MadCheck.active_constraints(act) == [only(nlp.meta.jrng)]
        @test MadCheck.active_bounds(act) == [1]
        # Range constraint at its lower bound, variable at its lower bound
        nlp_l = hs15_model()
        x = [0.5, 2.0]   # x1 x2 - 1 ≥ 0 active (lower), x1 ≤ 0.5 active (upper)
        act = MadCheck.find_active(nlp_l, x, zeros(2), zeros(2), zeros(2), MadCheck.BasicActiveSet())
        @test act == MadCheck.ActiveSet(lower_constraints = [1], upper_bounds = [1])
    end

    @testset "Toy: exact solution" begin
        @test _same_active(MadCheck.find_active(nlp, point(sol)..., MadCheck.BasicActiveSet()), expected)
        for (name, method) in _active_set_methods(1e-2)
            @testset "$name" begin
                @test _same_active(MadCheck.find_active(nlp, point(sol)..., method), expected)
            end
        end
    end

    @testset "Toy: MadNLP solution" begin
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        @test _same_active(MadCheck.find_active(nlp, point(results)..., MadCheck.BasicActiveSet(tol = 1e-6)), expected)
        for (name, method) in _active_set_methods(1e-2)
            @testset "$name" begin
                @test _same_active(MadCheck.find_active(nlp, point(results)..., method), expected)
            end
        end
    end

    @testset "Toy: perturbed solutions" begin
        rng = Random.MersenneTwister(1)
        for dist in [1e-6, 1e-4, 1e-3], trial in 1:5
            pt = _perturb(sol, dist, rng)
            for (name, method) in _active_set_methods(10 * dist)
                @testset "$name, dist=$dist, trial=$trial" begin
                    @test _same_active(MadCheck.find_active(nlp, point(pt)..., method), expected)
                end
            end
        end
    end

    @testset "Equality constraints are never reported as active" begin
        results = madnlp(nlp; print_level=MadNLP.ERROR)
        for (name, method) in vcat(["BasicActiveSet" => MadCheck.BasicActiveSet()], _active_set_methods(1e-2))
            act = MadCheck.find_active(nlp, point(results)..., method)
            @test !(only(nlp.meta.jfix) in MadCheck.active_constraints(act))
        end
    end

    @testset "No inequality constraints (bt4)" begin
        nlp_eq = degenerate_bt4_model()
        results = madnlp(nlp_eq; print_level=MadNLP.ERROR)
        for (name, method) in vcat(["BasicActiveSet" => MadCheck.BasicActiveSet()], _active_set_methods(1e-2))
            @testset "$name" begin
                act = MadCheck.find_active(nlp_eq, point(results)..., method)
                @test isempty(act)
            end
        end
    end

    @testset "Unconstrained problem, zero multipliers" begin
        nlp_u = unconstrained_model()
        sol_u = (solution = [1.0, -1.0], multipliers = Float64[], multipliers_L = zeros(2), multipliers_U = zeros(2))
        for (name, method) in vcat(["BasicActiveSet" => MadCheck.BasicActiveSet()], _active_set_methods(1e-2))
            @testset "$name" begin
                act = MadCheck.find_active(nlp_u, point(sol_u)..., method)
                @test isempty(act)
            end
        end
    end

    @testset "Weakly active bound (degen_scs_1)" begin
        # min x² s.t. x ≥ 0: the bound is active at x = 0 with a zero multiplier
        nlp_w = degen_scs_1_model()
        sol_w = (solution = [0.0], multipliers = Float64[], multipliers_L = [0.0], multipliers_U = [0.0])
        expected_w = (active = Int[], active_boundary = [1])
        @test _same_active(MadCheck.find_active(nlp_w, point(sol_w)..., MadCheck.BasicActiveSet()), expected_w)
        # The primal LP method cannot detect weakly active constraints (Oberlin & Wright, 2006)
        for (name, method) in _active_set_methods(1e-2)[2:3]
            @testset "$name" begin
                @test _same_active(MadCheck.find_active(nlp_w, point(sol_w)..., method), expected_w)
            end
        end
    end

    @testset "ApproximatePrimalDualActiveSetLPEC: K_1 headroom when multiplier is underestimated" begin
        # Even if the input multipliers are zero (smaller than the true multipliers), K_1 has headroom
        nlp_t = kkt_toy_model()
        sol_t = kkt_toy_solution(nlp_t)
        expected_t = (active = [only(nlp_t.meta.jrng)], active_boundary = [1])
        act = MadCheck.find_active(nlp_t, sol_t.solution, zeros(3), zeros(3), zeros(3),
                                   MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer))
        @test _same_active(act, expected_t)
    end
end
