# MadCheck.jl

Diagnostic tool for nonlinear programming, built on [MadCore](https://github.com/MadNLP/MadNLP.jl).

Given a nonlinear program, implemented as an
[`AbstractNLPModel`](https://github.com/JuliaSmoothOptimizers/NLPModels.jl), and an (approximate) primal-dual
solution `(x, y, zl, zu)`, MadCheck checks whether the point is a strict local minimizer, and explains why when it is not.

## Usage

```julia
using MadCheck, MadNLP, NLPModelsJuMP, JuMP

model = Model()
@variable(model, x[1:2] <= 0.5)
@objective(model, Min, 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2)
@constraint(model, x[1] * x[2] >= 1)
@constraint(model, x[1] + x[2]^2 >= 0)
nlp = MathOptNLPModel(model)

stats = madnlp(nlp)
report = madcheck(nlp, stats)        # or madcheck(nlp, x, y, zl, zu)
```
```
MadCheck report: sosc_holds (strict local minimizer: SCS, LICQ and SOSC hold)
  KKT residuals      : inf_pr = 9.97e-09, inf_du = 1.46e-11, inf_cc = 1.34e-08
  Complementarity    : strict (τ = 2.46e-02)
  Active set         : 1 constraints, 1 bounds
  Crossover          : success, 1 Newton iterations, residual 0.00e+00
  KKT after crossover: inf_pr = 0.00e+00, inf_du = 0.00e+00, inf_cc = 0.00e+00
  LICQ               : holds
  SOSC               : holds (λmin = Inf, status success)
```

The multipliers follow MadNLP's sign convention `∇f(x) + J(x)ᵀy − zl + zu = 0`, with `zl, zu ≥ 0`.
`madcheck(nlp, stats)` accepts any object with the fields `solution`, `multipliers`, `multipliers_L` and `multipliers_U`.
Only minimization problems are supported.

## What `madcheck` does

Each stage runs only if the previous ones succeeded; `report.status` tells where the diagnosis stopped.

1. **KKT residuals** of the input point (`check_kkt_residuals`). Status `:not_kkt` if they exceed `kkt_tol`.
2. **Strict complementarity** (`check_SCS`): a constraint or bound is weakly active if both its slack and its multiplier
   are below the adaptive threshold `τ = max(scs_tol, scs_factor·√μ̂)`, where `μ̂` is the largest complementarity
   product at the point. This detects weakly active constraints both at interior-point solutions (where slack ≈ multiplier ≈ √μ)
   and at exact solutions. Status `:scs_fails`.
3. **Active set detection** (`find_active`), by default with the LP-based primal-dual method of Oberlin and Wright (2006), solved with HiGHS.
4. **Crossover** (`crossover`): the inactive constraints are dropped, the active ones become equalities and the variables
   at an active bound are fixed (`ActiveSetModel`); Newton's method is then applied to the KKT conditions of this
   equality-constrained problem, using a MadCore `SparseKKTSystem`, MadCore's callbacks (which eliminate the fixed variables)
   and MadCore's factorization and solve routines. If a multiplier has the wrong sign or a dropped constraint is violated,
   the active set is corrected and the crossover is run again. Status `:crossover_failed` or `:active_set_inconsistent`.
5. **Constraint qualifications**: LICQ (`check_LICQ`, from the inertia of `[I Jᵀ; J 0]` and a rank-revealing method that
   identifies the dependent constraints); if it fails, MFCQ (`check_MFCQ`, with a linear program).
   Status `:licq_fails_mfcq_holds` or `:mfcq_fails`.
6. **Second-order sufficient conditions** (`check_SOSC`): the reduced Hessian is never assembled; its smallest eigenvalue,
   its eigenvalues closest to zero and a negative-curvature direction are computed with Arpack, through solves with the
   augmented system `[W Jᵀ; J 0]` (`StationaryModel`, `StationaryKKTSystem`), and cross-checked with the inertia of that system.
   Status `:sosc_holds` or `:sosc_fails`.

Every stage can also be called on its own.

## Options

All the options are keyword arguments of `madcheck` (see `MadCheckOptions`):

| Option | Default | Meaning |
|---|---|---|
| `kkt_tol` | `1e-4` | maximum KKT residual of the input point |
| `scs_tol`, `scs_factor` | `1e-6`, `100.0` | complementarity threshold `τ = max(scs_tol, scs_factor·√μ̂)` |
| `active_set_method` | `ApproximatePrimalDualActiveSetLPEC(HiGHS.Optimizer)` | active set detection |
| `crossover_tol` | `1e-10` | tolerance of Newton's method |
| `max_newton_iter` | `20` | Newton iterations per crossover |
| `max_active_set_updates` | `5` | corrections of the active set during the crossover |
| `feasibility_tol` | `1e-8` | violation above which a dropped constraint is added back |
| `degeneracy_method` | `DegenJacQR()` | identification of dependent constraints (`DegenJacSVD`, `DegenHunterJac`, `DegenJacDulmageMendelsohn`) |
| `mfcq_method` | `MFCQDirectionPrimal(HiGHS.Optimizer)` | direction condition of the MFCQ |
| `sosc_tol` | `1e-8` | threshold on the smallest eigenvalue of the reduced Hessian |
| `linear_solver` | `MadCore.MumpsSolver` | MadCore linear solver for the KKT systems |

## Other tools

- `check_feasibility`: solve the ℓ₂ (`L2FeasibilityMethod`) or elastic ℓ₁ (`L1FeasibilityMethod`, `FeasL1Model`) feasibility problem.
- `check_dulmage_mendelsohn`: Dulmage–Mendelsohn decomposition of the active Jacobian (Parker et al., 2023).
