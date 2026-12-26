# Driver: per stage, generate → assemble → symmetrize → normalize → solve.

using Printf

_parity(::NoSymmetry) = 0
_parity(s::Exchange) = s.sign

"""
Hamiltonian used for generation. Split log variables (the new logarithmic form) generate the function set in the βσ = 0
ring (Eqs. 28 and 29 of JCP 127, 224104 give the same index set; the M_n of Table IV log1 and Table V agree at all stages).
"""
_generation_hamiltonian(sys, lv::LogVariable, hd, ::Type{T}) where {T} =
    lv.split ? HamiltonianData(sys, LogVariable(0.0), T; L=hd.L, unnatural=hd.unnatural) : hd

"Result of one stage."
Base.@kwdef struct StageResult{T}
    n::Int
    M::Int                    # number of generated functions
    Msolved::Int              # dimension after symmetrization (M_n of the papers); the solved matrix is smaller by nexact
    E::T
    error::Float64            # difference from the reference (NaN without one)
    solution::Solution{T}
    basis::Vector{Key}
    t_build::Float64
    t_solve::Float64
    nexact::Int = 0           # exact linear dependencies removed before assembly (drop_exact)
    states::Vector{Solution{T}} = Solution{T}[]   # with nstates > 1, all states from the bottom (states[1] = solution)
    errors::Vector{Float64} = Float64[]           # difference from the reference per state
    t_states::Vector{Float64} = Float64[]         # solve time per state (states[1] is t_solve)
    estimates::Vector{Float64} = Float64[]        # reference-free error estimate per state (`tail_estimate`)
    bound::Vector{Bool} = Bool[]                  # E below the dissociation threshold (bound for certain, E being an upper bound)
    order::NTuple{3,Int} = (1, 2, 3)              # internal particle a = input particle order[a] (`orient`)
end

"""
    tail_estimate(Δ, Δprev) -> Float64

Reference-free error estimate E_n − E_∞ ≈ Δ r/(1−r) (Δ = E_{n−1} − E_n, r = Δ/Δprev, assuming the remaining stages decrease
geometrically). NaN unless r ∈ (0, 1). On ground and excited states of He and H⁻ with references (n ≥ 4, 130 points) the
ratio estimate/true error has median 0.99 and 5–95% range 0.85–1.33.
"""
function tail_estimate(Δ::Real, Δprev::Real)
    (isfinite(Δ) && isfinite(Δprev) && Δ > 0 && Δprev > 0) || return NaN
    r = Δ / Δprev
    0 < r < 1 || return NaN
    Δ * r / (1 - r)
end

"Format a high-precision value with nd decimals (without going through Float64)."
fmt(x, nd::Int=21) = setprecision(BigFloat, max(256, ceil(Int, nd * 3.33) + 64)) do
    Printf.format(Printf.Format("%.$(nd)f"), _tobig(x))
end

function Base.show(io::IO, r::StageResult)
    @printf(io, "StageResult(n=%d, M=%d→%d, E=%s, err=%.3e, %s, build %.1fs, solve %.1fs)",
            r.n, r.M, r.Msolved, fmt(r.E, 25), r.error, r.solution.method, r.t_build, r.t_solve)
end
function Base.show(io::IO, ::MIME"text/plain", rs::AbstractVector{<:StageResult})
    println(io, length(rs), " stages:")
    # est: reference-free error estimate (— without two previous stages); err: difference from the reference (— without one);
    # ΔE: change from the previous stage; solved = dimension after symmetrization − exact dependencies
    @printf(io, "%4s %7s %7s  %-32s %11s %11s %11s  %-18s %9s %9s\n", "n", "M", "solved", "E", "est", "err", "ΔE", "method",
            "build[s]", "solve[s]")
    for (i, r) in enumerate(rs)
        est = isempty(r.estimates) || isnan(r.estimates[1]) ? "—" : @sprintf("%.3e", r.estimates[1])
        err = isnan(r.error) ? "—" : @sprintf("%.3e", r.error)
        dE = i == 1 ? "—" : @sprintf("%.3e", Float64(r.E - rs[i-1].E))
        above = !isempty(r.bound) && !r.bound[1] ? "  above threshold" : ""
        @printf(io, "%4d %7d %7d  %-32s %11s %11s %11s  %-18s %9.1f %9.1f%s\n", r.n, r.M, r.Msolved - r.nexact, fmt(r.E, 28), est,
                err, dE, r.solution.method, r.t_build, r.t_solve, above)
    end
end

# Stage n=0 is ψ₀ itself (the seed set); the generation chain (gen) for n ≥ 1 does not depend on whether n=0 is solved.
# Returns (input of the next stage, set solved at this stage).
_stage_range(stages) = (0 in stages ? 0 : 1):maximum(stages)

# With stage_offsets, map the sets added during generation (the exchange α ↔ β) to the number of the original set.
function _set_parents(es::ExponentSets, nes0::Int)
    par = zeros(Int, length(es))
    for i in 1:length(es)
        j = findfirst(k -> (es.α[k], es.β[k], es.γ[k]) == (es.α[i], es.β[i], es.γ[i]) ||
                           (es.β[k], es.α[k], es.γ[k]) == (es.α[i], es.β[i], es.γ[i]), 1:nes0)
        j === nothing && throw(ArgumentError("stage_offsets: the generated set $((es.α[i], es.β[i], es.γ[i])) is not the exchange image of an original set"))
        par[i] = j
    end
    par
end
# Seed components: Exchange adds the mirror a ↔ L−a itself, so a = 0 only; without symmetrization a = 0 and L (`_maxcomp`)
_seed_comps(::Symmetry, L) = 0:0
_seed_comps(::NoSymmetry, L) = unique([0, L])
"Two particles much heavier than the third, or Gaussian factors in r₁₂: components beyond the default ones matter for L ≥ 2 (hint only)."
_molecular(sys, es) = _gaussian(es) || (m = sort([Float64(_big(() -> exact(BigFloat, x))) for x in sys.masses]); m[2] > 50 * m[1])
function _stage_basis(rule, hd, es, gen, n, symmetry)
    n == 0 && return gen, symmetrize_basis(symmetry, gen, es, _maxcomp(hd))
    b = symmetrize_basis(symmetry, next_stage(rule, hd, es, gen, n; parity=_parity(symmetry)), es, _maxcomp(hd))
    b, b
end

_check_component_stages(L, unnatural, stage_offsets, seed_components) =
    L < 1 || unnatural ? throw(ArgumentError("component_stages requires L ≥ 1 and natural parity")) :
    stage_offsets !== nothing || seed_components !== nothing ? throw(ArgumentError("component_stages cannot be combined with stage_offsets or seed_components")) : nothing
"Stages of the components W_0..W_L at stage n (−1: no functions)."
function _component_stages(f, n::Int, L::Int)
    s = collect(Int, f(n)); length(s) <= L + 1 || (s = s[1:L+1])
    any(>=(0), s) || throw(ArgumentError("component_stages($n) = $s leaves no functions"))
    [s; fill(-1, L + 1 - length(s))]
end
# The functions of W_k are those of stage s_k: the generated keys without their component (every component gets the same ones).
# `chain[m]` keeps stage m, because later stages drop dependent keys.
function _component_basis!(chain, f, rule, hd, es, gen, ngen::Int, n::Int, symmetry)
    st = _component_stages(f, n, hd.L)
    if !haskey(chain, 0); _, b = _stage_basis(rule, hd, es, gen, 0, symmetry); chain[0] = b; end
    while ngen < maximum(st)
        ngen += 1; gen, chain[ngen] = _stage_basis(rule, hd, es, gen, ngen, symmetry)
    end
    space(s) = unique!(sort!([t[1:6] for t in chain[s]]))
    sort!(Key[(t..., k - 1) for k in eachindex(st) if st[k] >= 0 for t in space(st[k])]), gen, ngen
end
"Coefficients on the components W_k → keys and coefficients on 𝒴_a."
function _to_products(basis::Vector{Key}, c::AbstractVector{T}, hd) where {T}
    L = hd.L; W = [[T(numerator(x)) / T(denominator(x)) for x in Angular.body_coefficients(L, k, hd.body.w)] for k in 0:L]
    d = Dict{Key,T}()
    for (t, x) in zip(basis, c), a in 0:L; key = Key((t[1:6]..., a)); d[key] = get(d, key, zero(T)) + W[t[7]+1][a+1] * x; end
    ks = sort!(collect(keys(d))); ks, T[d[k] for k in ks]
end

# Excited states start from `start_energies` while a state's last decrease is above _ROUGH_DE·|E| and M ≤ _ROUGH_MAX_M.
const _ROUGH_DE = 1e-7
const _ROUGH_MAX_M = 8000

"""
    run_fc(sys, es; stages, T, rule, engine, logvar, symmetry, solver, normalize, reference, io, ndigits, ...)

Solve system `sys` by the FC method with exponent sets `es` (the caller's object is not modified). `stages` is the set of
stages n (number of FC iterations) to solve; the result is a vector of `StageResult`.

- `T`: the number type: `Wide256` (261 bits) by default, or `Wide512`, another `WideFloat`, `Float64x4`, or `BigFloat` at the current
  `precision(BigFloat)`. Kernels are computed in the same precision (`engine = KernelQuadrature(T)`).
- `reference`: reference energy as a string (a Float64 is limited to 16 digits and triggers a warning); with `nstates > 1`
  a vector of strings per state.
- `progress = 30`: print assembly progress every 30 seconds.
- `drop_exact = true`: remove exact linear dependencies from σ = r₁ + r₂ by integer arithmetic before assembly (the span is
  unchanged; `StageResult.nexact` counts them). When the smallest eigenvalue of S (`r.solution.smin`) approaches eps·M of
  the working precision, the near dependence will exhaust the working precision at the next stage.
- `auto_precision = true`: instead of warning, re-solve the remaining stages, kernels included, in more bits (extrapolated from λmin):
  in the first of 364, 512, 676 and 1024 bits that suffices for the next three stages, or in BigFloat above that or with
  `T = BigFloat`. The working precision does not change the result, so this is automatic. Bits are capped at `max_bits` (1024 by default); a stage that fails at the cap stops the run.
- `jump_ratio`: if E suddenly drops by more than this multiple of the previous decrease, a spurious eigenvalue is suspected
  and the stage is re-solved once with twice the bits; if that gives the same, the run stops.
- `max_mem_gb`: stages whose matrices (about `_MEM_FACTOR` = 2.2 × M² elements) would exceed it are not assembled.
  On a stop, the results so far are returned.
- `E0`, `dE0`: upper bound of the first stage's eigenvalue (e.g. the previous E) and its decrease; with them the first stage
  already uses inverse iteration on H − σS (later stages use the previous E automatically).
- `nstates = k`: the lowest k states of the symmetry (excited states by lifted inverse iteration, `solve_excited`;
  `r.states`, `r.errors`). The first stage without previous energies starts from Float64 eigenvalues of L⁻¹HL⁻ᵀ; without `E0`,
  lower stages are solved as warm-up (not in the results).
- `spill = :auto` (packed matrices only): per stage, the first storage whose estimate fits `max_mem_gb`: `:none` (all in RAM),
  `:H`, `:HS` (H, or H and S, in memory-mapped files in `spill_dir`, deleted on creation), `:HSL` (the Cholesky storage too, factored out of
  core within `ooc_budget_gb`; default 1/8 of a matrix, or what `max_mem_gb` leaves with `:auto`). `:H` and `:HS` are bit-identical to RAM, `:HSL` agrees up to rounding.
  The storage chosen is printed when it is not RAM. `spill_evict = true` also drops the pages from the page cache.
- `component_stages` (default none; L ≥ 1, natural parity, the two heavy particles first): a function `n -> (s₀, s₁, …)`. The angular components become
  W_k = R^{L−k} ρ^k with R the vector between particles 1 and 2 and ρ that from their center of mass to particle 3 (`BodyFrame`),
  and W_k gets the functions of stage s_k (0: the seeds; none for a missing or negative s_k). For two heavy particles in the
  electronic ground state the components with k ≥ 1 enter only through 1/m, and `n -> (n, n - 1, min(1, n - 1))` gives nearly the energy
  of the full stage n from far fewer functions: at L = 4 about a third. `n -> ntuple(_ -> n, L + 1)` spans the full space of stage n.
  All components are generated (`seed_components=0:L`). Saved wave functions are converted to the components u₁^a u₂^{L−a};
  `StageResult.basis` has k in the place of a.
- `stage_offsets` (default none): set k uses the functions of stage n + stage_offsets[k] (non-negative integers, one per set), which
  distributes the basis over the sets and changes the function space. Sets added by generation may only be exchange images.
- `on_matrices`: function called with the matrices and basis of each stage as a NamedTuple (used by `complex_rotation`).
- `packed` (default: true for WideFloat and BigFloat): assemble and solve with packed lower triangles (`WidePacked`, `SymPacked`; 1/3 to 3/8 of the
  memory).
- `L ≥ 1`: total angular momentum with natural parity; seed components a = 0 ((l₁,l₂) = (0,L)), a = 0 and L without
  symmetrization; `seed_components` (e.g. `0:L`) overrides. `unnatural = true`: unnatural parity ((−1)^{L+1}, l₁ + l₂ = L + 1,
  𝒴_a = (z₁u₂ − z₂u₁) u₁^a u₂^{L−1−a}, a = 0..L−1). `symmetry` is the exchange sign of the spatial wave function.
- Basis order: the previous stage's basis comes first in its previous order, new functions after (in key order), so the
  leading block of the matrix is the previous stage's matrix. `reuse_factor = true` then carries the Cholesky factor of
  H − σS over and factors only the new columns (`chol_lower_ozaki!(A; done=m)`, work ∝ M³ − m³). This applies to packed,
  Ozaki-size matrices, no exchange projection, nstates = 1 and a previous energy, and needs `FCRule(dedup=false)`.
"""
function run_fc(sys::ThreeBody, es0::ExponentSets; T::Type=Wide256, kwargs...)
    # A keyword T is only a DataType to the compiler; without this barrier it infers the solver for an arbitrary T (minutes of startup)
    Base.inferencebarrier(_run_fc)(T, sys, es0; kwargs...)
end

function _run_fc(::Type{T}, sys::ThreeBody, es0::ExponentSets;
                stages=1:3, rule::FCRule=FCRule(),
                engine::KernelEngine=KernelQuadrature(T), logvar::LogVariable=LogVariable(),
                symmetry::Symmetry=NoSymmetry(), solver::Solver=default_solver(),
                normalize::Bool=true, reference=nothing, io::IO=stdout, ndigits::Int=21,
                ntasks::Int=Threads.nthreads(), outdir=nothing, checkpoint::Bool=outdir !== nothing,
                resume::Bool=true, save_wavefunction::Bool=outdir !== nothing, progress::Real=0,
                drop_exact::Bool=true, auto_precision::Bool=true, max_bits::Int=1024, max_mem_gb::Real=_default_mem_gb(),
                jump_ratio::Real=100,
                E0=nothing, dE0=nothing,
                packed::Union{Nothing,Bool}=nothing, nstates::Int=1, context=nothing, threshold=:auto, L::Int=0,
                seed_components=nothing, unnatural::Bool=false, spill::Symbol=:auto, spill_dir::AbstractString=tempdir(),
                spill_evict::Bool=false, ooc_budget_gb::Real=0, reuse_factor::Bool=true, on_matrices=nothing, stage_offsets=nothing, component_stages=nothing,
                _order::NTuple{3,Int}=(1, 2, 3), _retry_stage::Int=0) where {T}
    spill in (:auto, :none, :H, :HS, :HSL) || throw(ArgumentError("spill must be :auto, :none, :H, :HS or :HSL"))
    usepacked = packed !== false && T <: Union{BigFloat,WideFloat}
    canspill = usepacked                                          # only packed matrices can be on disk
    sys_in = sys
    sys, es0, π = orient(sys, es0, symmetry; io=io)    # reorder internally if the identical pair is not at 1, 2
    order = π == (1, 2, 3) ? _order : π
    es = copy(es0)
    check_symmetry(symmetry, sys)
    isone(logvar.w2) || symmetry isa NoSymmetry || throw(ArgumentError("w₂ ≠ 1 breaks the exchange invariance of σ; use NoSymmetry"))
    isone(logvar.w2) || !_gaussian(es0) || throw(ArgumentError("the r₁₂ Gaussian elements require w₂ = 1"))
    isone(logvar.w2) || L == 0 || throw(ArgumentError("w₂ ≠ 1 requires L = 0"))
    check_exponents(es)
    body = component_stages !== nothing
    body && _check_component_stages(L, unnatural, stage_offsets, seed_components)
    hd = HamiltonianData(sys, logvar, T; L=L, unnatural=unnatural, body=body)
    xsym = _component_symmetry(symmetry, hd); Lc = _mirror(hd)
    bw = binary_warning(es; shifts=[m for (_, m, _) in hd.expo])
    bw === nothing || (println(io, "warning: ", bw); flush(io))
    hdgen = _generation_hamiltonian(sys, logvar, hd, T)
    # context: integral memory shared with other runs (same T, engine, logvar; auto_exponents reuses it across candidates)
    ctx = context === nothing ? IntegralContext(T, engine, logvar) : context
    ctx isa IntegralContext{T} || throw(ArgumentError("context does not match T=$T"))
    cptag = sprint() do h
        describe(h, sys); describe(h, logvar); println(h, " T=", T); describe(h, engine)
        L > 0 && println(h, " L=", L)
        unnatural && println(h, " unnatural")
        body && println(h, " components W_k")
    end
    reference isa Union{Float64,Float32} &&
        @warn "reference is a $(typeof(reference)), limited to 16 digits; pass a string"
    _ref1(r) = r === nothing ? nothing : (r isa AbstractString ? exact(T, r) : T(r))
    refs = reference isa AbstractVector ? [_ref1(r) for r in reference] : [_ref1(reference)]
    ref = refs[1]
    nstates >= 1 || throw(ArgumentError("nstates ≥ 1 required"))

    # dissociation threshold (two-body subsystems): computed for :auto, a number is used as is, nothing disables the check
    th = threshold === :auto ? thresholds(sys_in) : threshold      # printed in the input numbering
    Eth = th isa Thresholds ? th.E : th === nothing ? Inf : Float64(th)
    hdr = sprint() do h
        println(h, "=== ThreeBodyFC run ===")
        describe(h, sys)
        println(h, "exponents α=", es.α, " β=", es.β, " γ=", es.γ, _gaussian(es) ? " η=$(es.η) (r₁₂ Gaussian)" : "")
        describe(h, logvar); println(h, "  T=", T, " eps=", Float64(eps(T)),
                T === BigFloat ? "  precision=$(precision(BigFloat))" : "", "  threads=", Threads.nthreads(),
                "  normalize=", normalize, "  stages=", collect(stages))
        describe(h, rule); describe(h, engine); describe(h, symmetry); describe(h, solver)
        ref === nothing || println(h, "reference=", join([r === nothing ? "—" : fmt(r, ndigits) for r in refs], ", "))
        nstates > 1 && println(h, "nstates=", nstates)
        L > 0 && println(h, "L=", L, unnatural ? " (unnatural parity, components 𝒴_a = (z₁u₂ − z₂u₁) u₁^a u₂^{L−1−a}, a = 0..L−1)" :
                                       body ? " (natural parity)" : " (natural parity, components 𝒴_a = u₁^a u₂^{L−a}, a = 0..L)")
        body && println(h, "component_stages: components W_k = R^{L-k} ρ^k; stages of k = 0.. per n: ", join(["$n => $(_component_stages(component_stages, n, L))" for n in stages], ", "))
        !body && L >= 2 && !unnatural && seed_components === nothing && _molecular(sys, es) &&
            println(h, "  hint: only the seed components a = ", join(_seed_comps(symmetry, L), ", "), " are used; for molecules with L ≥ 2 `seed_components=0:$L` usually converges much faster")
        th isa Thresholds && describe(h, th)
        outdir === nothing || println(h, "outdir=", outdir, " checkpoint=", checkpoint, " resume=", resume)
        spill === :none || (spill === :auto && !canspill) || println(h, "spill=", spill, " spill_dir=", spill_dir, " spill_evict=", spill_evict,
                spill === :HSL ? (ooc_budget_gb > 0 ? @sprintf(" ooc_budget_gb=%.2f", ooc_budget_gb) : " ooc_budget_gb=auto (1/8 of a matrix)") : "",
                Base.JLOptions().heap_size_hint == 0 ? "" : @sprintf("  heap-size-hint=%.1f GB", Base.JLOptions().heap_size_hint / 1e9))
    end
    print(io, hdr); flush(io)
    outdir === nothing || _write_header(outdir, hdr)

    results = StageResult{T}[]
    gen = seed_basis(rule, es, body ? (0:L) : seed_components === nothing ? _seed_comps(symmetry, _maxcomp(hd)) : seed_components)
    _vec(x) = x === nothing ? nothing : x isa AbstractVector ? collect(x) : [x]
    Eprevs = E0 === nothing ? nothing : T.(_vec(E0))       # previous energies per state (shift guides)
    dEprevs = _vec(dE0)                                    # previous decreases per state
    Eprev = Eprevs === nothing ? nothing : Eprevs[1]
    dEprev = dEprevs === nothing ? nothing : dEprevs[1]
    sminprev = NaN
    ordprev = Key[]                 # basis order of the previous stage (placed first in the next)
    fac = nothing; fackeys = Key[]  # factor of H − σS of the previous stage (L, σ, reused) and its basis
    ddnote = Ref(false)             # printed the dedup hint
    # Excited states without previous energies: solve lower stages first as warm-up (otherwise the first requested stage
    # starts from P = L⁻¹HL⁻ᵀ, two extra M³ solves). Only the starting point of the iteration changes, so this is automatic.
    warm = (nstates > 1 && E0 === nothing && _retry_stage == 0) ? [m for m in _stage_range(stages) if 1 <= m < minimum(stages)] : Int[]
    # Re-solve the remaining stages `rest` with `bits` bits in the type Tn (kernels too). `retry` is the stage that hit the wall.
    function _rerun(rest, bits, retry)
        Tn = _raised_type(T, bits)
        if context === nothing           # the integral memory so far is not reused; release it first
            Integrals._clear!(ctx.store); Integrals._clear!(ctx.tables); Integrals._clear!(ctx.elems)
        end
        _release!()
        setprecision(BigFloat, Tn === BigFloat ? bits : precision(BigFloat)) do
            run_fc(sys, es0; stages=rest, T=Tn, rule=rule, engine=KernelQuadrature(Tn), logvar=logvar,
                   symmetry=symmetry, solver=solver, normalize=normalize, reference=reference, io=io, ndigits=ndigits,
                   ntasks=ntasks, outdir=outdir === nothing ? nothing : joinpath(outdir, _raised_name(Tn, bits)),
                   checkpoint=checkpoint, resume=resume, packed=packed,
                   save_wavefunction=save_wavefunction, progress=progress, drop_exact=drop_exact, auto_precision=true,
                   nstates=nstates, threshold=th, _order=order, _retry_stage=retry, L=L, seed_components=seed_components, unnatural=unnatural,
                   max_bits=max_bits, max_mem_gb=max_mem_gb, jump_ratio=jump_ratio, spill=spill, spill_dir=spill_dir, spill_evict=spill_evict,
                   ooc_budget_gb=ooc_budget_gb, reuse_factor=reuse_factor, on_matrices=on_matrices, stage_offsets=stage_offsets, component_stages=component_stages,
                   # if no stage was solved in this call (nested re-solves), pass on the E0, dE0 received, so that the jump
                   # detector still works at the last precision
                   E0=isempty(results) ? E0 : [x.E for x in results[end].states],
                   dE0=length(results) >= 2 ? Float64.([x.E for x in results[end-1].states] .- [x.E for x in results[end].states]) :
                       length(results) == 1 ? (E0 === nothing ? nothing : Float64.(T.(_vec(E0)) .- [x.E for x in results[end].states][1:length(_vec(E0))])) : dE0)
        end
    end
    # stage_offsets: set k uses the functions of stage n + offsets[k]; the generation chain runs max(offsets) stages ahead
    nes0 = length(es); chain = Dict{Int,Vector{Key}}(); ngen = 0
    if stage_offsets !== nothing
        length(stage_offsets) == nes0 || throw(ArgumentError("stage_offsets has length $(length(stage_offsets)), but there are $nes0 sets"))
        all(>=(0), stage_offsets) || throw(ArgumentError("stage_offsets must be ≥ 0"))
        0 in stages && throw(ArgumentError("stage_offsets requires stages without 0"))
        println(io, "stage_offsets=", collect(stage_offsets), " (set k uses stage n + offsets[k]; the function space differs from plain FC)"); flush(io)
    end
    for n in _stage_range(stages)
        if body
            basis, gen, ngen = _component_basis!(chain, component_stages, rule, hdgen, es, gen, ngen, n, symmetry)
        elseif stage_offsets === nothing
            gen, basis = _stage_basis(rule, hdgen, es, gen, n, symmetry)
        else
            while ngen < n + maximum(stage_offsets)
                ngen += 1
                gen, chain[ngen] = _stage_basis(rule, hdgen, es, gen, ngen, symmetry)
            end
            par = _set_parents(es, nes0)
            basis = Key[t for k in 1:nes0 for t in chain[n + stage_offsets[k]] if par[t[6]] == k]
        end
        basis = _prefix_order(ordprev, basis); ordprev = basis      # previous functions first, in their previous order
        iswarm = n in warm
        (n in stages || iswarm) || continue
        t0 = time(); c0 = cputime()
        Mgen, Mgen_sym = length(basis), _symdim(xsym, basis, es, Lc)
        nexact = 0
        # d is a power of s = r₁ + r₂ if split, otherwise of σ = r₁ + r₂ + βσ r₁₂ (the dependence expansion uses that variable)
        drop_exact && ((basis, nexact) = exact_independent(basis, es, xsym, Lc; c2=logvar.w2, c12=logvar.split ? 0.0 : logvar.βσ))
        Mdim = _symdim(xsym, basis, es, Lc)
        sp = spill === :auto ? (canspill ? _auto_spill(T, Mdim, max_mem_gb, ooc_budget_gb) : :none) : spill
        oocb = _ooc_budget(sp, T, Mdim, max_mem_gb, ooc_budget_gb, spill === :auto)
        need = _need_gb(sp, T, Mdim, oocb; packed=usepacked)
        ooc = sp === :HSL ? OOCSolve(String(spill_dir), oocb, spill_evict ? :cache : :rss) : nothing
        spill_dirs = sp === :none ? (nothing, nothing) : (String(spill_dir), sp in (:HS, :HSL) ? String(spill_dir) : nothing)
        if need > max_mem_gb
            println(io, @sprintf("stop: stage n=%d has M=%d and needs about %.3g GB in %s%s (max_mem_gb=%.3g GB)", n, Mdim, need,
                                 T === BigFloat ? "BigFloat $(precision(BigFloat)) bits" : string(T),
                                 sp === :none ? "" : " even with spill=:$sp", max_mem_gb))
            flush(io); return results
        end
        if sp !== :none
            dneed = _disk_gb(sp, T, Mdim, nstates); davail = Base.Filesystem.diskstat(spill_dir).available / 1e9
            if dneed > 0.9 * davail
                println(io, @sprintf("stop: stage n=%d with spill=:%s needs about %.0f GB in %s (%.0f GB free); choose a larger spill_dir", n, sp,
                                     dneed, spill_dir, davail))
                flush(io); return results
            end
            spill === :auto && !iswarm && println(io, @sprintf("spill=auto: stage n=%d (M=%d) would need about %.3g GB in RAM (max_mem_gb=%.3g GB) → :%s (about %.3g GB, disk %.3g GB)",
                                                               n, Mdim, _need_gb(:none, T, Mdim, 0.0), max_mem_gb, sp, need, dneed))
            if sp === :HSL && !iswarm && solver isa CholeskyInverseIteration && Eprev !== nothing
                solver.factor_S && println(io, "hint: with spill=:HSL, factor_S=false in CholeskyInverseIteration saves the factorization of S ",
                                           "(same E; loses smin and the check that S is positive definite)")
                solver.etol_rel == 0 && println(io, "hint: with spill=:HSL each inverse iteration reads three matrices; etol_rel=1e-6 stops once E ",
                                                "changes by less than 1e-6 of the previous stage's decrease (2–3 iterations)")
            end
        end
        # carry the previous factor over if the leading block is the previous basis and the extra matrix fits
        if fac !== nothing
            mprev = size(fac.L, 1); fgb = _packed_gb(T, mprev)
            usable = reuse_factor && sp !== :HSL && Mdim == length(basis) && length(basis) > mprev && view(basis, 1:mprev) == fackeys &&
                     Eprev !== nothing
            # The old σ is farther from the new E; the per-iteration contraction is (E − σ)/gap, so the iteration count grows as
            # 1/log(contraction). With a gap of 1e-3|E|, skip the reuse if it would need more than 1.33× the iterations of the usual σ.
            if usable
                gap = 1e-3 * abs(Float64(Eprev)); dold = Float64(Eprev - fac.σ); dnew = 2 * (dEprev === nothing ? 1e-6 : Float64(dEprev))
                usable = 0 < dold < gap && 0 < dnew < gap && log(dold / gap) / log(dnew / gap) >= 0.75
            end
            usable && need + fgb > max_mem_gb &&
                (println(io, @sprintf("stage n=%d: carrying the previous factor (%.3g GB) would exceed max_mem_gb=%.3g GB; not reused", n, fgb, max_mem_gb)); usable = false)
            usable || (fac = nothing; fackeys = Key[]; _release!())
        end
        close_exponent_sets!(hd, es, basis)
        # Check that the elements fit the exponent range of Float64-based types (for high L the diagonal of S can exceed 1e500).
        # Assemble a few diagonal elements at the extremes; if out of range, switch to BigFloat without assembling.
        if !(T <: Union{BigFloat,WideFloat})
            lo, hi = _magnitude_probe(hd, ctx, es, basis, ntasks)
            if !(_MAG_LO < lo && hi < _MAG_HI)
                bits = max(256, 64 * cld(_bits(T), 64))
                what = isfinite(lo) && isfinite(hi) ? @sprintf("diagonal magnitudes 1e%.0f to 1e%.0f", lo, hi) : "non-finite or zero diagonal"
                if auto_precision && bits <= max_bits
                    println(io, "stage n=$n: ", what, " outside the exponent range of $T (about 1e$(_MAG_LO) to 1e$(_MAG_HI)); ",
                            "switching to ", _raised_label(_raised_type(T, bits), bits))
                    flush(io)
                    more = _rerun([m for m in stages if m >= n], bits, 0)
                    return StageResult[results; more]
                end
                println(io, "warning: stage n=$n: ", what, " outside the exponent range of $T; ", auto_precision ? "max_bits=$max_bits" : "auto_precision=false",
                        ", not switching (pass T=BigFloat)"); flush(io)
            end
        end
        loaded = (outdir !== nothing && resume) ? _load_checkpoint(outdir, n, basis, es, cptag) : nothing
        # Normalize while filling (packed, no checkpoint: checkpoints hold the unnormalized H, S; equal to diagonal_normalize up to rounding).
        # With its own integral memory, the last stage releases the memory during assembly.
        dsc = normalize && loaded === nothing && !(checkpoint && !iswarm) ? Ref{Any}(nothing) : nothing
        H, S, C = loaded === nothing ? assemble_projected(symmetry, hd, ctx, es, basis; ntasks=ntasks, progress=progress, io=io,
                                                                    packed=usepacked,
                                                                    release_cache=context === nothing && n == maximum(stages),
                                                                    spill_dirs=spill_dirs, dscale=dsc) : loaded
        loaded === nothing && checkpoint && !iswarm && _save_checkpoint(outdir, n, basis, es, H, S, C, cptag)
        D = dsc === nothing ? nothing : dsc[]
        normalize && D === nothing && ((H, S, D) = diagonal_normalize(H, S))
        # D is the normalizing diagonal (H, S are already normalized), nothing without normalization
        on_matrices === nothing || iswarm || on_matrices((; n=n, H=H, S=S, D=D, hd=hd, ctx=ctx, es=es, basis=basis, symmetry=symmetry,
                                                         ntasks=ntasks, io=io))
        if sp !== :none && H isa Packed        # sync the pages touched by the assembly and drop them (moves a loaded checkpoint to disk)
            spill!(H, spill_dirs[1]; evict=spill_evict); spill_evict ? evict!(H) : release_pages!(H)
            sp in (:HS, :HSL) && (spill!(S, spill_dirs[2]; evict=spill_evict); spill_evict ? evict!(S) : release_pages!(S))
        end
        _release!(size(S, 1))                     # release assembly scratch before solving
        t1 = time(); c1 = cputime()
        curbits = _bits(T)
        canraise = auto_precision && drop_exact && curbits < max_bits
        # Carry the factor to the next stage (packed, no projection, ground state only, more stages to come).
        # dedup = true drops some previous keys at the next stage, so the leading block would differ: print a hint once instead.
        dd = rule isa FCRule && rule.dedup && rule.collect === :monomial
        kp0 = reuse_factor && solver isa CholeskyInverseIteration && H isa Packed && C === nothing && sp !== :HSL &&
              nstates == 1 && n < maximum(stages)
        if kp0 && dd && !ddnote[] && solver.ozaki_min <= size(S, 1)
            println(io, "hint: FCRule(dedup=false) lets the next stage reuse this factorization (it spans the same space)")
            ddnote[] = true
        end
        kp = kp0 && !dd ? Ref{Any}(nothing) : nothing
        fac !== nothing && C !== nothing && (fac = nothing)
        okw = solver isa CholeskyInverseIteration ? (; ooc=ooc, reuse=fac, keep=kp) : (;)
        fac = nothing; fackeys = Key[]
        sol = solve(solver, H, S; σ0=Eprev, δ0=dEprev, okw...)
        okw = (;)                                 # drop the reference to the previous factor
        sol.method === :cholesky_failed && println(io, "stage n=$n: Cholesky path failed (", sol.note, "); ",
                                                   canraise ? "raising the precision" : "precision cap max_bits=$max_bits")
        # Unusual drop: variational energies decrease nearly geometrically. A drop of more than jump_ratio times the previous
        # decrease suggests a spurious eigenvalue.
        jump = (isfinite(sol.E) && Eprev !== nothing && dEprev !== nothing && dEprev > 0) ?
               Float64(Eprev - sol.E) / dEprev : NaN
        suspicious = jump > jump_ratio
        suspicious && println(io, @sprintf("stage n=%d: E dropped by %.1e times the previous decrease (suspected spurious eigenvalue)", n, jump))
        t2 = time(); c2 = cputime()
        sols = Solution{T}[sol]; tst = [t2 - t1]
        # if the ground state hit the precision wall, this stage is re-solved, so excited states are skipped
        chol = solver isa CholeskyInverseIteration
        if nstates > 1 && !((chol && sol.method !== :cholesky) || (auto_precision && drop_exact && suspicious))
            if !chol                                            # an explicit non-Cholesky solver (checks at small M)
                te = time()
                append!(sols, canonical_roots(H, S, nstates)[2:end])
                append!(tst, fill((time() - te) / (nstates - 1), nstates - 1))
            else
                known = Eprevs !== nothing && length(Eprevs) >= nstates
                # While the energies still change much from stage to stage, the previous ones are poor shifts (over 100
                # iterations per state); Float64 eigenvalues of P are better and cheap for such small M.
                rough = known && size(S, 1) <= _ROUGH_MAX_M && (dEprevs === nothing || length(dEprevs) < nstates ||
                        any(j -> !(abs(dEprevs[j]) <= _ROUGH_DE * abs(Eprevs[j])), 2:nstates))
                g = known && !rough ? nothing : start_energies(solver, H, S, nstates)
                rough && g !== nothing && length(g.E) >= nstates && (known = false)
                σs = known ? Eprevs : g === nothing ? T[] : T.(g.E)
                _release!(size(S, 1))
                work = _work_like(S, ooc)
                for j in 2:min(nstates, length(σs))
                    te = time()
                    d = !known ? g.δ : dEprevs === nothing || length(dEprevs) < j ? nothing : dEprevs[j]
                    push!(sols, solve_excited(solver, H, S, sols; σ0=σs[j], δ0=d, work=work, ooc=ooc))
                    push!(tst, time() - te)
                end
                work = nothing
            end
        end
        Msolve = size(S, 1)
        if kp !== nothing && kp[] !== nothing && sol.method === :cholesky
            fac = kp[]; fackeys = copy(basis)
        end
        kp = nothing
        H = S = nothing; _release!(Msolve)
        err = ref === nothing ? NaN : Float64(sol.E - ref)
        errs = [j <= length(refs) && refs[j] !== nothing ? Float64(sols[j].E - refs[j]) : NaN for j in eachindex(sols)]
        ests = [Eprevs !== nothing && dEprevs !== nothing && j <= min(length(Eprevs), length(dEprevs)) ?
                tail_estimate(Float64(Eprevs[j] - sols[j].E), dEprevs[j]) : NaN for j in eachindex(sols)]
        bnd = [Float64(x.E) < Eth for x in sols]
        r = StageResult{T}(n=n, M=Mgen, Msolved=Mgen_sym, E=sol.E, error=err, solution=sol,
                           basis=copy(basis), t_build=t1 - t0, t_solve=t2 - t1, nexact=nexact,
                           states=sols, errors=errs, t_states=tst, estimates=ests, bound=bnd, order=order)
        iswarm || push!(results, r)
        if outdir !== nothing && !iswarm
            _append_result(outdir, r, length(es), c1 - c0, c2 - c1, loaded !== nothing)
            if save_wavefunction && sol.method !== :cholesky_failed
                for (k, sk) in enumerate(sols)
                    sk.method === :cholesky_failed && continue
                    x = D === nothing ? sk.c : D .* sk.c
                    kx, x = body ? _to_products(basis, C === nothing ? x : C * x, hd) : (basis, C === nothing ? x : C * x)
                    _save_wavefunction(outdir, n, kx, es, x, sk.E, order, L, unnatural; state=k)
                end
            end
        end
        # quadrature floor: kernels accepted at the step cap above tolerance (cumulative); nonzero means elements lost digits
        _capnote(e) = e isa KernelQuadrature && e.ncapped[] > 0 ? @sprintf("kq_capped=%d(+%.1fdig) ", e.ncapped[], e.capexcess[]) : ""
        _tail(j) = (j <= length(refs) && refs[j] !== nothing ? @sprintf(" err=%+.6e", errs[j]) : "") * (bnd[j] ? "" : " above_threshold")
        iswarm && @printf(io, "warm-up stage n=%d M=%d (starting point for excited states, not in the results) E=%s\n", n, r.Msolved, join([fmt(x.E, 20) for x in sols], " "))
        iswarm || @printf(io, "STAGE n=%d M=%d Msolved=%d exact_dep=%d E=%s est=%.3e%s method=%s residual=%.3e conv=%s nit=%d drop=%d smin=%.1e sets=%d build=%.1fs solve=%.1fs%s %s\n",
                n, r.M, r.Msolved, r.nexact, fmt(sol.E, ndigits), ests[1], _tail(1), sol.method, sol.residual, sol.converged,
                sol.iterations, sol.ndropped, sol.smin, length(es), r.t_build, r.t_solve, loaded === nothing ? "" : " (resumed)", _capnote(ctx.engine) * sol.note)
        for j in (iswarm ? (2:1) : (2:length(sols)))
            x = sols[j]
            @printf(io, "STATE n=%d k=%d E=%s est=%.3e%s method=%s residual=%.3e conv=%s nit=%d solve=%.1fs %s\n",
                    n, j, fmt(x.E, ndigits), ests[j], _tail(j), x.method, x.residual, x.converged, x.iterations, tst[j], x.note)
        end
        flush(io)
        # Hit the wall at this stage (or E is suspicious, or an excited state failed for lack of precision): re-solve from here.
        # With an explicitly non-Cholesky solver (e.g. CanonicalCut), method !== :cholesky is not a wall.
        exfail = canraise && n != _retry_stage && any(x -> x.method === :excited_failed, @view sols[2:end])
        exfail && println(io, "stage n=$n: excited states failed (", join([x.note for x in sols[2:end] if x.method === :excited_failed], "; "), "); raising the precision from this stage")
        hit = (chol && sol.method !== :cholesky) || suspicious || exfail
        rest = [m for m in stages if hit ? m >= n : m > n]
        # excited states lose digits first: their residuals grow about as 1/λmin(S); raise before the stage where they would miss `restol`
        exnear = canraise && !hit && nstates > 1 && chol && isfinite(sminprev) && sminprev > sol.smin > 0 &&
                 solver.etol_rel == 0 && maximum(x -> x.residual, sols) * (sminprev / sol.smin) >= max(solver.restol, sqrt(Float64(eps(T))))
        exnear && !isempty(rest) && println(io, "stage n=$n: the excited states would run out of digits at the next stage")
        wall = suspicious || exfail || exnear || (chol && _precision_wall(sol, sminprev, T, n, Msolve, drop_exact; warn=!auto_precision || isempty(rest), engine=ctx.engine))
        # stop: the stage failed and the precision cannot be raised, or E stays suspicious after raising it
        if (sol.method === :cholesky_failed && !canraise) || (suspicious && (n == _retry_stage || !canraise))
            iswarm || pop!(results)
            binhint = binary_warning(es0) === nothing ? "" : "; exponents are not on a binary grid (rounded Float64 sums across sets can break S), retry with `binary_exponents(es)`"
            println(io, "stop: stage n=$n ", suspicious ? (n == _retry_stage ?
                    "still drops unusually after raising the precision (not a precision problem; suspect the elements or amplification by near dependence" * binhint * ")" :
                    "drops unusually and " * (auto_precision ? "cannot be re-solved at the cap max_bits=$max_bits" : "auto_precision=false") *
                    " (suspected spurious eigenvalue" * binhint * ")") :
                    "failed and " * (!auto_precision ? "auto_precision=false ($(curbits) bits)" :
                                     !drop_exact ? "drop_exact=false ($(curbits) bits)" :
                                     "the precision cannot be raised beyond max_bits=$max_bits ($(curbits) bits); raise max_bits or use fewer exponent sets") *
                    # the elements have no more digits than the kernels, so raising only the working precision does not help
                    (_kernel_eps(ctx.engine) > 0 && isfinite(sminprev) && sminprev < 1e9 * _kernel_eps(ctx.engine) ?
                     @sprintf("; the previous smallest eigenvalue of S, %.1e, is near the kernel precision (%.1e): use engine=KernelQuadrature(BigFloat)", sminprev, _kernel_eps(ctx.engine)) : ""))
            flush(io); return results
        end
        if auto_precision && wall && !isempty(rest) && canraise
            cur = curbits
            # failed excited states on a factored S: the extrapolated bits first; if this stage fails again (_retry_stage = −n), twice the bits
            guess = exfail && !suspicious && sol.method === :cholesky && isfinite(sol.smin) && _retry_stage != -n
            double = hit && !guess
            if double
                λlast = NaN
                bits = T <: WideFloat ? 64 * (2cur ÷ 65) : 64 * ceil(Int, 2cur / 64)      # 261, 521 → 512, 1024
            else
                ratio = isfinite(sminprev) && sminprev > sol.smin ? sol.smin / sminprev : 1e-11
                # at most three stages ahead: the next wall is announced in time, and stages far ahead may not be reached
                nlast = max(minimum(rest), min(maximum(rest), n + 3))
                λlast = sol.smin * ratio^(nlast - n)
                digits = -log10(λlast) + log10(8 * Msolve) + 20
                step = T === BigFloat ? 64 : 1
                bits = max(step * ceil(Int, digits * log2(10) / step), cur + 64)
            end
            if bits > max_bits
                println(io, "  estimated $bits bits exceed max_bits=$max_bits; using $max_bits",
                        double ? "" : " (stage n=$nlast is not expected to be reached)")
                bits = max_bits
            end
            hit && !iswarm && pop!(results)
            println(io, "raising the precision: stages n=$(join(rest, ",")) in ", _raised_label(_raised_type(T, bits), bits), " (", double ? "wall hit at this stage, doubling the bits)" : "smallest eigenvalue of S at stage n=$nlast about $(@sprintf("%.1e", λlast)))")
            logvar.split && println(io, "  note: the angular grid of the split log variable is validated to 1e-63")
            flush(io)
            more = _rerun(rest, bits, double ? n : hit ? -n : 0)
            return StageResult[results; more]
        end
        sminprev = sol.smin
        # failed excited states (E = NaN) keep the previous E (an upper bound, used as the next shift guide)
        Enow = [isnan(x.E) && Eprevs !== nothing && j <= length(Eprevs) ? Eprevs[j] : x.E for (j, x) in enumerate(sols)]
        dEprevs = Eprevs === nothing || length(Eprevs) != length(Enow) ? nothing : Float64.(Eprevs .- Enow)
        Eprevs = Enow
        dEprev = dEprevs === nothing ? nothing : dEprevs[1]
        Eprev = sol.E
    end
    results
end

"The previous order prev (those present in b) first, then the rest of b in b's order."
function _prefix_order(prev::Vector{Key}, b::Vector{Key})
    isempty(prev) && return b
    inb = Set(b); front = Key[k for k in prev if k in inb]
    isempty(front) && return b
    seen = Set(front)
    [front; Key[k for k in b if !(k in seen)]]
end

# Drop the threads' last-task references (assembly tables, Cholesky storage), run a full GC and return freed heap to the
# OS (malloc_trim, Linux). Only on the root task (not when auto_exponents evaluates candidates in parallel). With `M`, small
# matrices skip it.
_release!() = current_task() === Base.roottask ? (release_task_refs(); GC.gc(); _trim_heap(); nothing) : nothing
_release!(M::Integer) = M >= _RELEASE_MIN ? _release!() : nothing
const _RELEASE_MIN = 2000
_trim_heap() = (Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0); nothing)

const _bits = Integrals._workbits

# Magnitude range (log10) in which Float64-exponent types (Float64x4 etc.) keep all digits of the elements: below Float64's
# 1e308 with a margin for sums, and above 1e-244 so that the last limb (relative 1e-64) does not underflow.
const _MAG_LO, _MAG_HI = -220, 280
# (min, max) of log10 of the S and H diagonals of the functions likely to be extreme; (−Inf, Inf) if non-finite or S_ii = 0.
# Candidates per (exponent set) × (component: all, min, max): the functions of largest and smallest degree
# b[1]+b[2]+b[3]+b[4] (signed power of σ), ties broken by the power of ln σ.
function _magnitude_probe(hd, ctx, es, basis::Vector{Key}, ntasks::Int)
    fs = (b -> (b[1] + b[2] + b[3] + b[4], b[5]),)
    cmin, cmax = extrema(x -> x[7], basis)
    cand = Set{Int}()
    for k in unique(x[6] for x in basis), csel in (c -> true, ==(cmin), ==(cmax))
        ids = findall(b -> b[6] == k && csel(b[7]), basis)
        isempty(ids) && continue
        for f in fs
            v = f.(basis[ids])
            push!(cand, ids[argmax(v)], ids[argmin(v)])
        end
    end
    cand = sort!(collect(cand))
    # Only diagonals are needed, so assemble one function at a time, each with `ntasks` tasks. Assemblies sharing `ctx` must not
    # run concurrently: elements read the kernel store without locks.
    out = Vector{NTuple{3,Float64}}(undef, length(cand))
    for c in eachindex(cand)
        H, S = assemble(hd, ctx, es, basis[[cand[c]]]; ntasks=ntasks)
        h, s_ = H[1, 1], S[1, 1]
        out[c] = (isfinite(s_) && isfinite(h) && !iszero(s_)) ?
                 (log10(abs(Float64(s_))), iszero(h) ? NaN : log10(abs(Float64(h))), 0.0) : (NaN, NaN, 1.0)
    end
    any(o -> o[3] != 0, out) && return (-Inf, Inf)
    vals = filter(!isnan, [x for o in out for x in o[1:2]])
    minimum(vals), maximum(vals)
end

"""
Type with at least `bits` bits that replaces the working type T: the first of `_WIDE_STEPS` that is wide enough, above that BigFloat.
T = BigFloat stays.
"""
function _raised_type(::Type{T}, bits::Integer) where {T}
    T === BigFloat && return BigFloat
    for W in _WIDE_STEPS; bits <= precision(W) && return W; end
    BigFloat
end
const _WIDE_STEPS = (Wide256, WideFloat{8}, Wide512, WideFloat{14}, Wide1024)      # 261, 365, 521, 677, 1041 bits
_raised_name(::Type{W}, _) where {W<:WideFloat} = W === Wide256 ? "Wide256" : W === Wide512 ? "Wide512" : W === Wide1024 ? "Wide1024" : "Wide$(precision(W) - 1)"
_raised_name(::Type{BigFloat}, bits) = "bigfloat_$bits"
_raised_label(::Type{Tn}, bits) where {Tn} = Tn === BigFloat ? "BigFloat $bits bits (about $(floor(Int, bits * log10(2))) digits)" :
    "$(_raised_name(Tn, bits)) (about $(floor(Int, precision(Tn) * log10(2))) digits)"

# Memory estimates: H, S and the Cholesky storage take about 1.5·M² elements, 2.2·M² with heap overhead. A BigFloat element is
# 56 + bits/8 bytes.
_elem_bytes(::Type{T}) where {T} = T === BigFloat ? 56 + precision(BigFloat) ÷ 8 : sizeof(T)
const _MEM_FACTOR = 2.2
_matrix_gb(::Type{T}, M::Integer; packed::Bool=true) where {T} =      # packed WideFloat: three triangles and a tenth
    packed && T <: WideFloat ? 3.3 * _packed_gb(T, M) : _MEM_FACTOR * Float64(M)^2 * _elem_bytes(T) / 1e9
_default_mem_gb() = 0.5 * Sys.total_memory() / 1e9

# RAM (GB) per storage. Solving keeps 3 (:none), 2 (:H) or 1 (:HS) matrices, i.e. 1, 2/3, 1/3 of _matrix_gb; :HSL the Cholesky budget and
# scratch. In RAM the left-looking Cholesky also keeps the residues of L. No storage goes below the assembly peak `_build_gb`.
function _need_gb(sp::Symbol, ::Type{T}, M::Integer, oocb::Real; packed::Bool=true) where {T}
    solve = sp === :none ? _matrix_gb(T, M; packed=packed) : sp === :H ? _matrix_gb(T, M) * 2 / 3 : sp === :HS ? _matrix_gb(T, M) / 3 :
            oocb / 1e9 + _matrix_gb(T, M) * 0.2 / _MEM_FACTOR
    sp === :HSL || (solve += _crt_left_gb(T, M, T === BigFloat ? precision(BigFloat) : HighPrecisionLinearAlgebra.nbits_of(T)))
    max(solve, _build_gb(T, M))
end
"GB of one packed lower triangle."
_packed_gb(::Type{T}, M::Integer) where {T} = Float64(M) * (M + 1) / 2 * (T <: Union{BigFloat,WideFloat} ? sympacked_elbytes(_bits(T)) : sizeof(T)) / 1e9
"Disk space (GB): one matrix for :H, two for :HS, three for :HSL plus one for excited states."
_disk_gb(sp::Symbol, ::Type{T}, M::Integer, nstates::Int) where {T} =
    _packed_gb(T, M) * (sp === :H ? 1 : sp === :HS ? 2 : sp === :HSL ? 3 + (nstates > 1) : 0)
"""
Budget (bytes) of the out-of-core Cholesky: `ooc_budget_gb` if positive; with spill = :auto half of what `max_mem_gb` leaves (between 1/16 and
one matrix); otherwise 1/8 of a matrix.
"""
function _ooc_budget(sp::Symbol, ::Type{T}, M::Integer, max_mem_gb::Real, ooc_budget_gb::Real, auto::Bool) where {T}
    sp === :HSL || return 0.0
    ooc_budget_gb > 0 && return 1e9 * ooc_budget_gb
    one = 1e9 * _packed_gb(T, M)
    auto || return one / 8
    clamp(0.5e9 * (max_mem_gb - _matrix_gb(T, M) * 0.2 / _MEM_FACTOR), one / 16, one)
end
"First storage whose estimate fits max_mem_gb (:none → :H → :HS → :HSL); :HSL if none does (the caller then stops)."
function _auto_spill(::Type{T}, M::Integer, max_mem_gb::Real, ooc_budget_gb::Real) where {T}
    for sp in (:none, :H, :HS)
        _need_gb(sp, T, M, 0.0) <= max_mem_gb && return sp
    end
    :HSL
end

"Peak of the assembly (GB): element table, integral memory, Hφ; c·M^1.5 bounds measurements for BigFloat (0 for other types)."
_build_gb(::Type{T}, M::Integer) where {T} = T === BigFloat ? _BUILD_C[] * Float64(M)^1.5 / 1e9 : 0.0
const _BUILD_C = Ref(10930.0)    # tests set it to 0 so that the solve estimate alone chooses the storage

"Relative precision of the kernels of a quadrature with a fixed number type; 0 for BigFloat (follows the precision) and other engines."
_kernel_eps(::KernelQuadrature{Q}) where {Q} = Q === BigFloat ? 0.0 : Float64(eps(Q))
_kernel_eps(_) = 0.0

# Precision wall. After removing exact dependencies S is positive definite in exact arithmetic, so a failing Cholesky or an
# unconverged residual means near dependence (λmin of S reached eps·M). λmin decreases by a nearly constant ratio per stage,
# so the next stage is extrapolated from the previous ratio and the wall is announced one stage ahead.
function _precision_wall(sol::Solution, sminprev::Float64, ::Type{T}, n::Int, M::Int, drop_exact::Bool;
                         warn::Bool=true, engine=nothing) where {T}
    drop_exact || return false
    hint = T === BigFloat ? "raise setprecision(BigFloat, …)" : T <: WideFloat && precision(T) >= precision(Wide1024) ? "use T=BigFloat (with setprecision)" :
           "use T=$(_raised_name(_raised_type(T, 2 * (_bits(T) - 1)), 0))"
    T === BigFloat && _kernel_eps(engine) > Float64(eps(T)) &&
        (hint = "the kernel quadrature has fewer digits (elements to ~$(@sprintf("%.0e", _kernel_eps(engine)))), so raising only the working precision does not help; use engine=KernelQuadrature(BigFloat) (automatic with auto_precision=true)")
    ε = Float64(eps(T))
    if sol.method !== :cholesky
        warn && @warn "stage n=$n: S is not tractable in the working precision even after removing exact dependencies ($(sol.method)); near dependence exhausts the precision. Without enough digits E is not even an upper bound, so check that E is stable when raising the precision. $hint" maxlog = 1
        return true
    end
    s = sol.smin
    isfinite(s) || return false
    next = isfinite(sminprev) && sminprev > s ? s * (s / sminprev) : s * 1e-6
    if s < 1e3 * M * ε || next < 10 * 2M * ε
        f(x) = @sprintf("%.1e", x)
        warn && @warn "stage n=$n: smallest eigenvalue of S ≈ $(f(s)) (previous $(f(sminprev))); the next stage's estimate $(f(next)) reaches eps·M ($(f(2M * ε))), so the working precision will not suffice. $hint" maxlog = 1
        return true
    end
    false
end

"""
    count_basis(sys, es; stages, T, rule, logvar, symmetry, io) -> Vector{NamedTuple}

Only generate the bases and return M per stage (and the dense H, S memory). No assembly or solve; for planning.
"""
function count_basis(sys::ThreeBody, es0::ExponentSets; stages=1:5, T::Type=Wide256,
                     rule::FCRule=FCRule(), logvar::LogVariable=LogVariable(),
                     symmetry::Symmetry=NoSymmetry(), io::IO=stdout, L::Int=0, unnatural::Bool=false, component_stages=nothing)
    sys, es0, _ = orient(sys, es0, symmetry; io=io)
    es = copy(es0)
    hd = _generation_hamiltonian(sys, logvar, HamiltonianData(sys, logvar, T; L=L, unnatural=unnatural), T)
    bytes = T === BigFloat ? 16 + 8 * cld(precision(BigFloat), 64) + 40 : sizeof(T)
    body = component_stages !== nothing; body && _check_component_stages(L, unnatural, nothing, nothing)
    gen = seed_basis(rule, es, body ? (0:L) : _seed_comps(symmetry, _maxcomp(hd))); chain = Dict{Int,Vector{Key}}(); ngen = 0
    out = NamedTuple[]
    for n in _stage_range(stages)
        body ? ((basis, gen, ngen) = _component_basis!(chain, component_stages, rule, hd, es, gen, ngen, n, symmetry)) : ((gen, basis) = _stage_basis(rule, hd, es, gen, n, symmetry))
        n in stages || continue
        M = length(basis)
        gb = 2 * M^2 * bytes / 1e9
        push!(out, (n=n, M=M, sets=length(es), HS_GB=gb))
        @printf(io, "n=%d M=%d sets=%d  H+S ≈ %.2f GB (%s)\n", n, M, length(es), gb, T)
    end
    out
end

"""
    optimize_alpha(sys, n; bracket, es, tol, io, kwargs...) -> (α, E, evals)

Minimize E of stage n over the exponent α (golden section in `bracket = (lo, hi)`, assumed unimodal). `es(α)` builds the
exponent sets (default: one set with α = β, γ = 0). Other keywords go to `run_fc`. Warns if the minimum is at an end.
"""
function optimize_alpha(sys::ThreeBody, n::Int; bracket::Tuple{Real,Real}, es=α -> ExponentSets([α], [α], [0.0]),
                        tol::Real=1e-4, io::IO=stdout, kwargs...)
    evals = Tuple{Float64,Any}[]
    function f(α)
        E = run_fc(sys, es(α); stages=n:n, io=devnull, kwargs...)[end].E
        push!(evals, (α, E))
        @printf(io, "  n=%d α=%.6f E=%s\n", n, α, fmt(E, 25)); flush(io)
        E
    end
    lo, hi = Float64.(bracket)
    g = (sqrt(5) - 1) / 2
    x1 = hi - g * (hi - lo); x2 = lo + g * (hi - lo)
    f1 = f(x1); f2 = f(x2)
    while hi - lo > tol
        if f1 < f2
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo); f1 = f(x1)
        else
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo); f2 = f(x2)
        end
    end
    αb, Eb = f1 < f2 ? (x1, f1) : (x2, f2)
    (αb - bracket[1] < 2tol || bracket[2] - αb < 2tol) &&
        @warn "minimum at the end of $(bracket) (α=$αb); widen the bracket"
    (α=αb, E=Eb, evals=evals)
end

"""
    optimize_exponents(sys, n, x0; make_es, feasible, step, tol, maxeval, io, kwargs...) -> (x, E, evals)

Minimize E of stage n over the exponent vector `x` (Nelder–Mead). `make_es(x)` builds the exponent sets, e.g. two mirrored
sets `x -> ExponentSets([x[1], x[2]], [x[2], x[1]], [0.0, 0.0])`. It may also return `(es, kw)` with extra `run_fc`
keywords, e.g. `x -> (ExponentSets([x[1]], [x[1]], [0.0]), (; logvar=LogVariable(x[2]; split=true)))`. Energies are
compared in the working precision. `step` is the initial simplex size and `tol` the convergence size (relative to x);
points with `feasible(x) == false` are rejected without evaluation. Other keywords go to `run_fc`.
"""
function optimize_exponents(sys::ThreeBody, n::Int, x0::AbstractVector{<:Real}; make_es, feasible=x -> true,
                            step::Real=0.1, tol::Real=1e-3, maxeval::Int=200, io::IO=stdout, kwargs...)
    evals = Tuple{Vector{Float64},Any}[]
    function f(x)
        (any(<=(0), x) || !feasible(x)) && return nothing
        m = make_es(x)
        es, kw = m isa ExponentSets ? (m, (;)) : m
        E = run_fc(sys, es; stages=n:n, io=devnull, kwargs..., kw...)[end].E
        push!(evals, (copy(x), E))
        @printf(io, "  n=%d x=%s E=%s\n", n, round.(x; digits=6), fmt(E, 25)); flush(io)
        E
    end
    better(a, b) = b === nothing || (a !== nothing && a < b)
    d = length(x0)
    pts = [Float64.(collect(x0))]
    for i in 1:d
        x = copy(pts[1]); x[i] *= 1 + step; push!(pts, x)
    end
    vals = Any[f(x) for x in pts]
    while length(evals) < maxeval
        ord = sortperm(1:d+1; lt=(i, j) -> better(vals[i], vals[j]))
        pts = pts[ord]; vals = vals[ord]
        maximum(maximum(abs.(p .- pts[1]) ./ abs.(pts[1])) for p in pts) < tol && break
        c = sum(pts[1:d]) / d
        xr = c .+ (c .- pts[end]); fr = f(xr)
        if better(fr, vals[1])
            xe = c .+ 2 .* (c .- pts[end]); fe = f(xe)
            pts[end], vals[end] = better(fe, fr) ? (xe, fe) : (xr, fr)
        elseif better(fr, vals[d])
            pts[end], vals[end] = xr, fr
        else
            xc = c .+ 0.5 .* (pts[end] .- c); fc = f(xc)
            if better(fc, vals[end])
                pts[end], vals[end] = xc, fc
            else
                for i in 2:d+1
                    pts[i] = pts[1] .+ 0.5 .* (pts[i] .- pts[1]); vals[i] = f(pts[i])
                end
            end
        end
    end
    ib = 1
    for k in 2:d+1
        better(vals[k], vals[ib]) && (ib = k)
    end
    (x=pts[ib], E=vals[ib], evals=evals)
end

"""
    energy_error(E, ref) -> Float64

`E − ref` subtracted in the working precision, then converted to Float64 (ref preferably a string).
"""
function energy_error(E, ref)
    setprecision(BigFloat, 512) do
        Float64(_tobig(E) - (ref isa AbstractString ? parse(BigFloat, ref) : _tobig(ref)))
    end
end

"""
    hermiticity(sys, es; logvar, T, basis) -> Float64

Asymmetry max|H − Hᵀ| / max|H| of the raw (unsymmetrized) H. About eps of the working precision if the action of H and the
integrals are consistent; the first check after adding a potential, log variable or exponent set. The default basis is a
small set with d ≠ 0 and logarithms (A, B, C ∈ 0:1, d ∈ −1:1, j ∈ 0:1, exponent set 1).
"""
function hermiticity(sys::ThreeBody, es0::ExponentSets; logvar::LogVariable=LogVariable(), T::Type=Wide256,
                     basis::Vector{Key}=Key[(A, B, C, d, j, 1, 0) for A in 0:1 for B in 0:1 for C in 0:1 for d in -1:1
                                            for j in 0:1 if A + B + C + d >= 0])
    check_exponents(es0)
    hd = HamiltonianData(sys, logvar, T); ctx = IntegralContext(T, KernelQuadrature(T), logvar)
    M = length(basis)
    H1 = assemble(hd, ctx, copy(es0), basis; rows=1:M-1)[1]       # a subset of rows is not symmetrized
    H2 = assemble(hd, ctx, copy(es0), basis; rows=M:M)[1]
    H = vcat(H1, H2)
    Float64(maximum(abs.(H - transpose(H))) / maximum(abs.(H)))
end

# ---------------------------------------------------------------------------
# Default mode: run with only the system
# ---------------------------------------------------------------------------

"Hydrogen-like decay κ = μ|c| from the attractive Coulomb term between particle i (1 or 2) and particle 3; nothing if absent."
function _hydrogenic_decay(sys::ThreeBody, i::Int)
    pow = i == 1 ? (-1, 0, 0) : (0, -1, 0)
    c = sum((_parse_rat(t.c) for t in sys.terms if t.pow == pow); init=0 // 1)
    c < 0 || return nothing
    m(s) = s == "Inf" ? Inf : Float64(_big(() -> exact(BigFloat, s)))
    mi, m3 = m(sys.masses[i]), m(sys.masses[3])
    μ = isinf(m3) ? mi : isinf(mi) ? m3 : mi * m3 / (mi + m3)
    isfinite(μ) || return nothing
    μ * Float64(-c)
end
_dyadic(x; bits=20) = round(x * 2.0^bits) / 2.0^bits     # non-binary exponents break S through rounded sums

"""
    default_exponents(sys) -> ExponentSets

Default exponent sets: hydrogen-like decays κᵢ = μᵢ₃ |qᵢq₃| from the attractive Coulomb terms with particle 3, and two sets
with 1 and 1/4 times κ₂ on the side of particle 2 (for a diffuse outer particle); κ = 1 without such a term.
"""
function default_exponents(sys::ThreeBody)
    κ = [something(_hydrogenic_decay(sys, i), 1.0) for i in 1:2]
    ExponentSets(fill(_dyadic(κ[1]), 2), [_dyadic(κ[2] * s) for s in (1.0, 0.25)], zeros(2))
end

"Exchange(+1) if there is an exchange-symmetric identical pair (reordered internally if needed), otherwise NoSymmetry()."
default_symmetry(sys::ThreeBody) = exchange_order(sys) === nothing ? NoSymmetry() : Exchange(+1)

"""
    default_sets(sys; symmetry, nstates=1, L=0, unnatural=false) -> (es, rule, inrange)

Exponent sets used by `run_fc(sys)`, the first that applies:
1. `theory_sets` for two-electron atoms with Z ≥ 2 (:thK13; for the highest requested root, ground and excited states);
2. `set_rule` for ground states with L = 0 inside its tested range (H⁻, Ps⁻, muonic molecules, …; :v2–:v7);
3. `default_exponents`, two sets from the hydrogen-like decays (:simple), when no rule is known for the system.
`inrange` tells whether the system lies in the range where the rule was tested (false for :simple).
"""
function default_sets(sys::ThreeBody; symmetry::Symmetry=default_symmetry(sys), nstates::Int=1, L::Int=0, unnatural::Bool=false)
    sysi, _, π = orient(sys, nothing, symmetry; io=devnull)       # exponents in internal numbering, returned in input numbering
    back(es) = permute(es, _inverse(π))
    if !unnatural && symmetry isa Exchange && _two_electron_atom(sysi)
        trip = symmetry.sign < 0
        th = theory_sets(sysi; n=nstates + max(L, Int(trip)), L=L, spin=trip ? :triplet : :singlet)
        return (es=back(th.es), rule=th.rule, inrange=th.inrange)
    end
    if !unnatural && L == 0 && nstates == 1 && !(symmetry isa Exchange && symmetry.sign < 0)
        r = try set_rule(sysi; symmetry=symmetry) catch e; e isa ArgumentError ? nothing : rethrow() end
        r === nothing || !r.inrange || r.w2 !== nothing || return (es=back(r.es), rule=r.family, inrange=true)
    end
    (es=back(default_exponents(sysi)), rule=:simple, inrange=false)
end

# Two electrons and a much heavier nucleus with integer Z ≥ 2, attractive hydrogen-like pairs with particle 3
function _two_electron_atom(sys::ThreeBody)
    m1, m2, m3 = (parse(Float64, x) for x in sys.masses)
    m1 == m2 && m3 >= 1000 * m1 || return false
    κ = _hydrogenic_decay(sys, 1)
    (κ === nothing || _hydrogenic_decay(sys, 2) === nothing) && return false
    Z = κ / (isfinite(m3) ? m1 * m3 / (m1 + m3) : m1)
    round(Int, Z) >= 2 && abs(Z - round(Z)) < 1e-6 && _hydrogenic_pair(pair_potentials(sys)[1][1]) !== nothing
end

"""
    run_fc(sys; sets=:rule, kwargs...)

Default mode: exponent sets (`default_sets`) and symmetry (`default_symmetry`) from the system, printed first. `sets=:simple` uses the two
sets of `default_exponents` instead. Other keywords as in `run_fc(sys, es; ...)` (`stages` defaults to 1:3).
"""
function run_fc(sys::ThreeBody; symmetry=nothing, sets::Symbol=:rule, io::IO=stdout, kwargs...)
    sym = symmetry === nothing ? default_symmetry(sys) : symmetry
    d = _default_sets(sys, sym, sets; kwargs...)
    println(io, "default mode: exponents α=", d.es.α, " β=", d.es.β, " γ=", d.es.γ, ", symmetry ",
            sym isa Exchange ? "exchange($(sym.sign < 0 ? "−" : "+"))" : "none")
    println(io, "exponent sets: ", d.rule === :simple ? "two simple sets" * (sets === :simple ? "" : " (no rule for this system; auto_basis or auto_exponents can find better ones)") :
            "rule $(d.rule)" * (d.inrange ? "" : " (outside the range where the rule was tested)"))
    r = run_fc(sys, d.es; symmetry=sym, io=io, merge((; auto_precision=true), kwargs)...)
    println(io, "next: more stages (stages=1:5)", d.rule === :simple ? ", optimize exponents (auto_exponents, optimize_exponents)" : "",
            _logvar_hint(sys, sym, get(kwargs, :logvar, LogVariable())))
    r
end
function _default_sets(sys, sym, sets::Symbol; nstates::Int=1, L::Int=0, unnatural::Bool=false, kwargs...)
    sets === :rule && return default_sets(sys; symmetry=sym, nstates=nstates, L=L, unnatural=unnatural)
    sets === :simple || throw(ArgumentError("sets must be :rule or :simple"))
    sysi, _, π = orient(sys, nothing, sym; io=devnull)
    (es=permute(default_exponents(sysi), _inverse(π)), rule=:simple, inrange=false)
end

# The default log variable stays ln(r₁+r₂) (one-dimensional kernels for any exponents); ln(r₁+r₂+r₁₂) changes the function
# space, so it is only suggested for the systems where it helped.
function _logvar_hint(sys::ThreeBody, sym::Symmetry, lv::LogVariable)
    lv.split && return ""
    coul = all(_hydrogenic_decay(sys, i) !== nothing for i in 1:2)
    sym isa Exchange && coul ? "; for Coulomb systems with an identical pair, also try logvar=NewLog() (ln(r₁+r₂+r₁₂))" : ""
end

"Size estimate of the default mode (same exponent sets and symmetry as `run_fc(sys)`)."
function count_basis(sys::ThreeBody; symmetry=nothing, sets::Symbol=:rule, kwargs...)
    sym = symmetry === nothing ? default_symmetry(sys) : symmetry
    count_basis(sys, _default_sets(sys, sym, sets; kwargs...).es; symmetry=sym, kwargs...)
end
