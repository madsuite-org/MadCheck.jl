
# Reference: dense reduced Hessian Zᵀ W Z, with Z an orthonormal basis of null(J)
function dense_reduced_hessian_eigvals(W, J)
    Z = nullspace(Matrix(J))
    size(Z, 2) == 0 && return Float64[]
    return eigvals(Symmetric(Z' * Matrix(W) * Z))
end

# Reference SOSC check on an NLP: dense reduced Hessian on the null space of the work Jacobian
function dense_sosc_λmin(nlp, results, active_method)
    active = MadCheck.find_active(nlp, point(results)..., active_method)
    Jac, _ = MadCheck.build_work_jacobian(nlp, results.solution, active)
    W = Matrix(NLPModels.hess(nlp, results.solution, results.multipliers))
    μ = dense_reduced_hessian_eigvals(W, Jac)
    return isempty(μ) ? Inf : minimum(μ)
end

# Random sparse W (n×n, symmetric) and full row rank J (m×n) such that the reduced Hessian has spectrum μ
function sosc_instance(n, m, μ; seed = 1)
    rng = Random.MersenneTwister(seed)
    J = sprandn(rng, m, n, 0.3) + sparse(1:m, 1:m, ones(m), m, n)
    Z = nullspace(Matrix(J))
    Y = nullspace(Z')
    S = randn(rng, n, n); S = S + S'
    C = randn(rng, n - m, m)
    W = Z * Diagonal(μ) * Z' + Y * (Y' * S * Y) * Y' + Z * C * Y' + Y * C' * Z'
    return sparse((W + W') / 2), J
end

_spectrum(d, special, lo, hi) = vcat(special, collect(range(lo, hi, length = d - length(special))))

# Check the output of the Arpack method against the dense reference
function _check_against_dense(res, W, J, tol)
    μ = dense_reduced_hessian_eigvals(W, J)
    λ = minimum(μ)
    @test res.λmin ≈ λ atol = 1e-8 rtol = 1e-6
    @test res.holds == (λ > tol)
    @test res.status in (:success, :singular)
    # The direction is a curvature certificate in null(J)
    d = res.direction
    @test norm(J * d) <= 1e-6
    @test dot(d, Matrix(W) * d) ≈ res.λmin atol = 1e-8 rtol = 1e-6
    # Eigenvalues closest to zero
    if res.status == :success
        μ0 = sort(μ, by = abs)
        k = length(res.eigenvalues_near_zero)
        @test k >= 1
        @test res.eigenvalues_near_zero ≈ μ0[1:k] atol = 1e-8 rtol = 1e-6
    end
end

@testset "SOSC: MadCore SparseKKTSystem" begin
    n, m = 30, 10
    W, J = sosc_instance(n, m, _spectrum(n - m, [-0.3], 1.0, 5.0))
    S = MadCheck.StationaryKKTSystem(tril(W), J)
    @test S.kkt isa MadCheck.MadCore.SparseKKTSystem
    # Products with W use the compressed Hessian of the KKT system
    x = randn(Random.MersenneTwister(2), n)
    @test MadCheck.hessian_operator(S) * x ≈ W * x
    for (name, factorize!, K) in [
        ("augmented [W Jᵀ; J 0]", MadCheck.factorize_augmented!, [Matrix(W) J'; J zeros(m, m)]),
        ("projection [I Jᵀ; J 0]", MadCheck.factorize_projection!, [Matrix(1.0I, n, n) J'; J zeros(m, m)]),
    ]
        @testset "$name" begin
            fact = factorize!(S)
            @test !fact.singular
            # Assembled matrix (lower triangle) handed to the linear solver
            @test Matrix(MadCheck.MadCore.get_kkt(S.kkt)) ≈ tril(K)
            # Solve with MadCore's solve_kkt!
            b = randn(Random.MersenneTwister(3), n + m)
            rhs = MadCheck.MadCore.full(S.rhs)
            rhs .= b
            MadCheck.MadCore.solve_kkt!(S.kkt, S.rhs)
            @test rhs ≈ K \ b rtol = 1e-8
        end
    end
end

@testset "SOSC: Arpack vs dense reduced Hessian" begin
    tol = 1e-8
    spectra = [
        ("PD",                (d -> _spectrum(d, Float64[], 1.0, 10.0))),
        ("PD, λmin = 1e-6",   (d -> _spectrum(d, [1e-6], 1.0, 10.0))),
        ("negative near 0",   (d -> _spectrum(d, [-1e-3], 1.0, 10.0))),
        ("large negative",    (d -> _spectrum(d, [-1e3], 1e-2, 10.0))),  # missed by shift-invert alone
        ("several negatives", (d -> _spectrum(d, [-5.0, -2.0, -1e-2], 0.1, 10.0))),
    ]
    for (n, m) in [(8, 3), (60, 20), (300, 100)], (name, spectrum) in spectra
        @testset "n=$n, m=$m: $name" begin
            W, J = sosc_instance(n, m, spectrum(n - m))
            res = MadCheck.sosc_reduced_hessian(W, J; tol = tol)
            _check_against_dense(res, W, J, tol)
            @test res.dim_nullspace == n - m
            # Sylvester's law of inertia: SOSC ⇔ inertia(K) = (n, 0, m)
            @test (res.inertia == (n, 0, m)) == res.holds
        end
    end

    @testset "Singular reduced Hessian" begin
        n, m = 60, 20
        W, J = sosc_instance(n, m, _spectrum(n - m, [0.0], 1.0, 10.0))
        res = MadCheck.sosc_reduced_hessian(W, J; tol = tol)
        @test !res.holds
        @test abs(res.λmin) <= 1e-6
    end

    @testset "Small operator (formed explicitly)" begin
        W, J = sosc_instance(4, 1, [-0.5, 1.0, 2.0])
        _check_against_dense(MadCheck.sosc_reduced_hessian(W, J; tol = tol), W, J, tol)
        W, J = sosc_instance(3, 1, [0.5, 2.0])
        _check_against_dense(MadCheck.sosc_reduced_hessian(W, J; tol = tol), W, J, tol)
    end

    @testset "Trivial null space" begin
        W, J = sosc_instance(6, 6, Float64[])
        res = MadCheck.sosc_reduced_hessian(W, J)
        @test res.holds && res.λmin == Inf && res.dim_nullspace == 0
    end

    @testset "Dependent rows, triangle storage, dense linear solver" begin
        n, m = 30, 10
        W, J = sosc_instance(n, m, _spectrum(n - m, [-0.3], 1.0, 5.0))
        ref = MadCheck.sosc_reduced_hessian(W, J)
        # Duplicated rows do not change the null space
        res = MadCheck.sosc_reduced_hessian(W, [J; J[1:3, :]])
        @test res.λmin ≈ ref.λmin rtol = 1e-8
        @test res.dim_nullspace == n - m
        # Only one triangle of W stored
        @test MadCheck.sosc_reduced_hessian(tril(W), J).λmin ≈ ref.λmin rtol = 1e-8
        @test MadCheck.sosc_reduced_hessian(triu(W), J).λmin ≈ ref.λmin rtol = 1e-8
        # Other MadCore linear solver
        res = MadCheck.sosc_reduced_hessian(W, J; linear_solver = MadCheck.MadCore.LapackCPUSolver)
        @test res.λmin ≈ ref.λmin rtol = 1e-8
        @test res.inertia == ref.inertia
    end
end

@testset "check_SOSC" begin
    tol = 1e-7
    active = MadCheck.ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)

    @testset "$name" for (name, model, holds) in [
        ("hs15", hs15_model, true),
        ("degen_sosc_1", degen_sosc_1_model, false),
        ("degen_sosc_2", degen_sosc_2_model, false),
        ("sosc_qp (bound, inequality and equality active)", sosc_qp_model, true),
    ]
        nlp = model()
        results = madnlp(nlp; print_level = MadNLP.ERROR)
        res = MadCheck.check_SOSC(nlp, point(results)..., MadCheck.find_active(nlp, point(results)..., active); tol = tol)
        λ = dense_sosc_λmin(nlp, results, active)
        @test res.holds == holds
        @test res.holds == (λ > tol)
        if isfinite(λ)
            @test res.λmin ≈ λ atol = 1e-7 rtol = 1e-6
        else
            @test res.λmin == Inf
        end
    end

    @testset "Active constraints are eliminated (sosc_qp)" begin
        nlp = sosc_qp_model()
        results = madnlp(nlp; print_level = MadNLP.ERROR)
        res = MadCheck.check_SOSC(nlp, point(results)..., MadCheck.find_active(nlp, point(results)..., active); tol = tol)
        @test res.inertia_holds == res.holds
        # 10 variables, 1 active bound, 1 active inequality, 1 equality
        @test res.dim_nullspace == 7
    end

    @testset "Stationary point that is not a minimum" begin
        nlp = sosc_saddle_model()
        pt = (solution = zeros(6), multipliers = [0.0], multipliers_L = zeros(6), multipliers_U = zeros(6))
        res = MadCheck.check_SOSC(nlp, point(pt)..., MadCheck.ActiveSet(); tol = tol)
        @test !res.holds
        @test res.inertia_holds == false
        @test res.λmin ≈ dense_sosc_λmin(nlp, pt, MadCheck.BasicActiveSet()) atol = 1e-8
        # Negative curvature direction in the null space of the equality constraint
        d = res.direction
        @test abs(d[1] + d[2] + d[3]) <= 1e-8
        @test dot(d, Matrix(NLPModels.hess(nlp, pt.solution, pt.multipliers)) * d) < 0
    end

    @testset "Strict complementarity is required" begin
        nlp = degen_scs_1_model()
        results = madnlp(nlp; print_level = MadNLP.ERROR)
        act = MadCheck.find_active(nlp, point(results)..., active)
        @test_throws ErrorException MadCheck.check_SOSC(nlp, point(results)..., act; tol = tol)
    end
end
