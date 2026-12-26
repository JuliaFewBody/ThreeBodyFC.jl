# Assembly of H and S.
#
#   S_ij = ⟨φ_i|φ_j⟩,   H_ij = ⟨φ_i|H|φ_j⟩ = Σ_{(m,k',c) ∈ Hφ_j} c ⟨φ_i|m e^{−(k')}⟩
#
# The element integrals are tabulated first (each distinct element computed once) and the matrices are filled by lookup.

"Create, sequentially before assembly, the exponent sets that ExpTerm maps basis functions to (the parallel part does not modify es)."
function close_exponent_sets!(hd::HamiltonianData, es::ExponentSets, basis::Vector{Key})
    for key in basis, (_, mu, _) in hd.expo
        shifted_set!(es, key[6], mu)
    end
    es
end

"""
    assemble(hd, ctx, es, basis; rows, ntasks) -> (H, S)

`H[r, j] = ⟨φ_{rows[r]}|H|φ_j⟩`, likewise `S` (size length(rows) × M).
If `rows` is everything, symmetric matrices are returned (for each pair i < j only the side with fewer Hφ terms is computed).
If `rows` is a subset, the raw unsymmetrized H is returned (used by `hermiticity`).
With `packed=true` and BigFloat or WideFloat, the result is the packed lower triangle (`SymPacked`, `WidePacked`; 1/3 to 3/8 of the memory).
`progress > 0` prints the fraction of finished columns, elapsed and remaining time to `io` every `progress` seconds.
`dscale = Ref{Any}(nothing)` normalizes by the diagonal of S while filling and stores D = diag(S)^{−1/2} in `dscale[]`.
`spill_dirs = (dirH, dirS)` (packed only) puts H and/or S in memory-mapped files in these directories.

An element is determined by "row basis (A,B,C,d,j,k) + column term shift (x,y,z,dd,R,jl,k')". Four steps:
1. List the distinct column shifts and the distinct elements (`ElementTable`).
2. For elements not in memory (`ctx.elems`), collect the kernels they need and compute those first in parallel (`prefetch`).
3. Compute the missing elements in parallel (heaviest first); values also go to `ctx.elems` for the next stage.
4. Fill the matrices, eight rows at a time (no hashing, no integrals).
"""
function assemble(hd::HamiltonianData{T}, ctx::IntegralContext{T}, es::ExponentSets, basis::Vector{Key};
                  rows::AbstractVector{Int}=1:length(basis),
                  ntasks::Int=Threads.nthreads(), cache_cap::Int=5_000_000, progress::Real=0, io::IO=stdout,
                  prefetch::Bool=true, packed::Bool=false, release_cache::Bool=false,
                  spill_dirs::NTuple{2,Union{Nothing,String}}=(nothing, nothing), dscale=nothing) where {T}
    tab = _filled_table(hd, ctx, es, basis; rows=rows, ntasks=ntasks, cache_cap=cache_cap, prefetch=prefetch,
                        release_cache=release_cache)
    _fill(tab, [(j, 0, 0) for j in eachindex(basis)], ntasks; symmetric=rows == 1:length(basis), packed=packed, progress=progress, io=io,
          spill_dirs=spill_dirs, dscale=dscale)
end

"Steps 1–3: build and fill the element table for rows `rows` × all columns."
function _filled_table(hd::HamiltonianData{T}, ctx::IntegralContext{T}, es::ExponentSets, basis::Vector{Key};
                       rows::AbstractVector{Int}, ntasks::Int, cache_cap::Int=5_000_000, prefetch::Bool=true,
                       release_cache::Bool=false) where {T}
    close_exponent_sets!(hd, es, basis)
    Hφ = _apply_all(hd, es, basis, hd.split ? Mono6 : Mono)
    if hd.L > 0 || _gaussian(es)
        tab = _element_table_direct(Hφ, es, basis, rows, ntasks, hd.L, ctx; unnatural=hd.unnatural, body=hd.body)   # fills the values too
    else
        tab = _element_table(Hφ, es, basis, rows, ntasks)
        _compute_elements!(tab, ctx, ntasks, cache_cap; prefetch=prefetch && !ctx.split)
    end   # also with one task (batched computation per table is faster than one by one)
    if release_cache
        # Last stage: the integral memory (kernels and elements) is not needed again, so release it before allocating the
        # matrices. It is comparable in size to H+S; GC alone leaves the space in the heap, so malloc_trim returns it to the OS.
        Integrals._clear!(ctx.store); Integrals._clear!(ctx.tables); Integrals._clear!(ctx.elems)
        _release!(length(basis))
    end
    tab
end

"Timer that counts finished columns and prints progress every `interval` seconds (nothing if `interval ≤ 0`)."
function _progress_timer(done::Threads.Atomic{Int}, M::Int, interval::Real, io::IO)
    interval > 0 || return nothing
    t0 = time()
    Timer(interval; interval=interval) do _
        d = done[]; el = time() - t0
        rest = d == 0 ? "?" : string(round(Int, el * (M - d) / d))
        @printf(io, "  assembly %3d%% (%d/%d columns) elapsed %ds remaining ~%ss\n", round(Int, 100d / M), d, M, round(Int, el), rest)
        flush(io)
    end
end

function _apply_all(hd::HamiltonianData{T}, es::ExponentSets, basis::Vector{Key}, ::Type{K}) where {T,K}
    Hφ = Vector{Vector{Tuple{K,Int,Int,T}}}(undef, length(basis))
    Threads.@threads for jj in eachindex(basis)
        Hφ[jj] = apply_H(hd, es, basis[jj]; grow=false)
    end
    Hφ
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

# --- Element table ----------------------------------------------------------------
#
# An element is determined by row basis b = (A,B,C,d,j,k) + column term shift o = (x,y,z,dd,R,jl,k'); its key is the same 8-tuple as
# in memory (`ctx.elems`):
#     (A+x+1, B+y+1, C+z+1, d+dd, (j+jl) + 4R, α_k+α_k', β_k+β_k', γ_k+γ_k')   (exponents as Float64 bits)
# (the S shift of column j is φ_j's own (A_j,B_j,C_j,d_j,0,j_j,k_j); log1 terms have R = 0). The number of distinct shifts |U|
# is orders of magnitude below the number of column terms.

"Element table: element `_index(index, u, r)` belongs to shift u and row r."
struct ElementTable{T,I}
    index::I
    keys::Vector{NTuple{8,Int}}               # index → key
    vals::Vector{T}                           # index → value (filled by _compute_elements!)
    sofs::Vector{Int32}                       # S shift of column j
    hterms::Vector{Vector{Tuple{Int32,T}}}    # H terms of column j (shift, coefficient)
end
ElementTable{T}(index::I, args...) where {T,I} = ElementTable{T,I}(index, args...)
"Table of single elements, without rows and columns."
_element_list(::Type{T}, keys::Vector{NTuple{8,Int}}) where {T} =
    ElementTable{T}(nothing, keys, Vector{T}(undef, length(keys)), Int32[], Vector{Tuple{Int32,T}}[])

# A key is a power part (the first five) and an exponent part (the last three). Both are numbered for all sums of a row and a shift.
struct _PlaceIndex
    rp::Vector{Int32}; rk::Vector{Int32}      # row → its power part, its exponent set
    up::Vector{Int32}; uk::Vector{Int32}      # shift → its power part, its exponent set
    power::Matrix{Int32}                      # power parts of shift and row → number of the sum
    exps::Matrix{Int32}                       # exponent sets of row and shift → number of the sum
    place::Matrix{Int32}                      # numbers of both sums → element
end
Base.@propagate_inbounds _index(x::_PlaceIndex, u, r) = x.place[x.power[x.up[u], x.rp[r]], x.exps[x.rk[r], x.uk[u]]]
Base.@propagate_inbounds _index(x::Matrix{Int32}, u, r) = x[u, r]
_nrows(x::_PlaceIndex) = length(x.rp); _nshifts(x::_PlaceIndex) = length(x.up)
_nrows(x::Matrix) = size(x, 2); _nshifts(x::Matrix) = size(x, 1)

_offset(m::Mono, kk, aa) = (m[1], m[2], m[3], m[4], 0, m[5], kk, aa)
_offset(m::Mono6, kk, aa) = (m[1], m[2], m[3], m[4], m[5], m[6], kk, aa)

# Use every 16th lock: SpinLocks are allocated 16 B apart, four per cache line, and contended lines bounce between threads.
# All are kept alive while every 16th is used (freeing the others would let other small objects into the gaps).
_spaced_locks(n::Int) = [Threads.SpinLock() for _ in 1:16n]

"Distinct shifts of the columns, sorted by exponent set, with the numbers of the S shifts and the H terms."
function _shifts(Hφ::Vector{Vector{Tuple{K,Int,Int,T}}}, basis::Vector{Key}, ntasks::Int) where {K,T}
    M = length(basis); found = [Set{NTuple{8,Int}}() for _ in 1:ntasks]
    sof(b) = (b[1], b[2], b[3], b[4], 0, b[5], b[6], b[7])
    @sync for (t, c) in enumerate(Iterators.partition(1:M, cld(M, ntasks)))
        Threads.@spawn for j in c
            push!(found[t], sof(basis[j])); for (m, kk, aa, _) in Hφ[j]; push!(found[t], _offset(m, kk, aa)); end
        end
    end
    offs = sort!(collect(reduce(union!, found)); by=o -> (o[7], o[8], reverse(o[1:6])))     # in the order of the elements in the table
    id = Dict(o => Int32(i) for (i, o) in enumerate(offs))
    hterms = Vector{Vector{Tuple{Int32,T}}}(undef, M)
    Threads.@threads for j in 1:M; hterms[j] = [(id[_offset(m, kk, aa)], c) for (m, kk, aa, c) in Hφ[j]]; end
    offs, Int32[id[sof(b)] for b in basis], hterms
end

"(number of each, list by number) of the distinct values, in order."
_numbered(xs) = (l = sort!(unique(xs)); d = Dict(x => Int32(i) for (i, x) in enumerate(l)); (Int32[d[x] for x in xs], l))

function _element_table(Hφ::Vector{Vector{Tuple{K,Int,Int,T}}}, es::ExponentSets, basis::Vector{Key}, rows, ntasks::Int) where {K,T}
    offs, sofs, hterms = _shifts(Hφ, basis, ntasks)
    rp, rps = _numbered([(b[1], b[2], b[3], b[4], b[5]) for b in (basis[r] for r in rows)])
    up, ups = _numbered([(o[1] + 1, o[2] + 1, o[3] + 1, o[4], o[6] + 4o[5]) for o in offs])
    rk, uk = [Int32(basis[r][6]) for r in rows], [Int32(o[7]) for o in offs]
    α, β, γ = es.α, es.β, es.γ; nk = length(α)
    pairs, exps = _numbered(vec([map(v -> reinterpret(Int, v[k] + v[l]), (α, β, γ)) for k in 1:nk, l in 1:nk])); eid = reshape(pairs, nk, nk)
    # Sums of power parts by their position in the box of all possible sums: positions add up as the powers do
    lo = ntuple(i -> minimum(x -> x[i], rps) + minimum(x -> x[i], ups), Val(5))
    len = ntuple(i -> maximum(x -> x[i], rps) + maximum(x -> x[i], ups) - lo[i] + 1, Val(5))
    step = cumprod((1, len[1:4]...)); pos(x) = sum(x .* step)
    lr, lu = pos.(rps), pos.(ups) .- pos(lo) .+ 1
    number = zeros(Int32, prod(len))
    for x in lr, y in lu; @inbounds number[x+y] = 1; end
    powers = NTuple{5,Int}[]
    for i in eachindex(number); number[i] == 0 || (push!(powers, Tuple(CartesianIndices(len)[i]) .+ lo .- 1); number[i] = length(powers)); end
    power = Matrix{Int32}(undef, length(ups), length(rps))
    Threads.@threads for p in eachindex(lr); for q in eachindex(lu); @inbounds power[q, p] = number[lr[p]+lu[q]]; end; end
    # The sums in use, for every pair of a list of row parts and a list of shift parts (the lists of most exponent sets are the same)
    lists(x, k) = (l = [Int32[] for _ in 1:nk]; for (a, b) in zip(x, k); push!(l[b], a); end; _numbered(map(y -> unique!(sort!(y)), l)))
    (rl, rls), (ul, uls) = lists(rp, rk), lists(up, uk)
    used = [fill(false, length(powers)) for _ in rls, _ in uls]
    Threads.@threads for i in CartesianIndices(used)
        w = used[i]; for p in rls[i[1]], q in uls[i[2]]; @inbounds w[power[q, p]] = true; end
    end
    # the elements, one exponent part after the other
    place = zeros(Int32, length(powers), length(exps)); count = zeros(Int, length(exps))
    Threads.@threads for e in eachindex(exps)
        c = @view place[:, e]; n = 0
        for i in unique((rl[k], ul[l]) for l in 1:nk, k in 1:nk if eid[k, l] == e); c .|= used[i...]; end
        for p in eachindex(c); c[p] == 0 || (c[p] = (n += 1)); end
        count[e] = n
    end
    keys = Vector{NTuple{8,Int}}(undef, sum(count)); base = cumsum([0; count])
    Threads.@threads for e in eachindex(exps)
        for p in eachindex(powers)
            place[p, e] == 0 || (place[p, e] += base[e]; keys[place[p, e]] = (powers[p]..., exps[e]...))
        end
    end
    ElementTable{T}(_PlaceIndex(rp, rk, up, uk, power, eid, place), keys, Vector{T}(undef, length(keys)), sofs, hterms)
end

# Direct table (L ≥ 1 or the r₁₂ Gaussian). Values are filled when the table is built (no kernel prefetch of _compute_elements!).
# L ≥ 1: each pair of row component a and column term component c is multiplied by the angular weight W_ac = Σ w r₁^p r₂^q r₁₂^s
# (`Angular.angular_weight`). Gaussian (η > 0): elements from `element_gauss`, with the Q tables per (a, c, η) built first in
# parallel and only read afterwards. Keys are the 8-tuple plus (η, a, c); values are Σ w × element(A+p, B+q, C+s, …).
function _element_table_direct(Hφ, es::ExponentSets, basis::Vector{Key}, rows, ntasks::Int, L::Int, ctx::IntegralContext{T};
                               unnatural::Bool=false, body=nothing) where {T}
    R = length(rows); offs, sofs, hterms = _shifts(Hφ, basis, ntasks)
    nU = length(offs)
    idx = Matrix{Int32}(undef, nU, R)
    α, β, γ, η = es.α, es.β, es.γ, es.η
    # key → index with per-shard dictionaries in parallel
    ns = 256
    shards = [Dict{NTuple{11,Int},Int32}() for _ in 1:ns]; locks = _spaced_locks(ns)
    @sync for c in Iterators.partition(1:R, cld(R, 4ntasks))
        Threads.@spawn for r in c
            b = basis[rows[r]]
            @inbounds for u in 1:nU
                o = offs[u]
                key = (b[1] + o[1] + 1, b[2] + o[2] + 1, b[3] + o[3] + 1, b[4] + o[4], b[5] + o[6] + 4o[5],
                       reinterpret(Int, α[b[6]] + α[o[7]]), reinterpret(Int, β[b[6]] + β[o[7]]), reinterpret(Int, γ[b[6]] + γ[o[7]]),
                       reinterpret(Int, η[b[6]] + η[o[7]]), b[7], o[8])
                sh = Int(hash(key) % ns) + 1
                lk = locks[16sh]; lock(lk); d = shards[sh]; id = get!(d, key, Int32(length(d) + 1)); unlock(lk)
                idx[u, r] = Int32(sh - 1) << 23 | id
            end
        end
    end
    maximum(length, shards) < 2^23 || error("too many distinct elements (at most 2^23 per shard)")
    base = cumsum([0; length.(shards)[1:end-1]])
    keys = Vector{NTuple{11,Int}}(undef, sum(length, shards))
    for sh in 1:ns, (k, id) in shards[sh]; keys[base[sh]+id] = k; end
    Threads.@threads for r in 1:R
        @inbounds for u in 1:nU
            x = idx[u, r]
            idx[u, r] = Int32(base[(x >> 23) + 1]) + (x & Int32(2^23 - 1))
        end
    end
    # angular weights only for component pairs that occur in the keys (stage n uses ~n components at the ends)
    W = Dict((a, c) => [(p, T(w)) for (p, w) in (L == 0 ? [((0, 0, 0), 1 // 1)] : body === nothing ? Angular.angular_weight(L, a, c; unnatural=unnatural) : Angular.body_weight(L, a, c, body.w))]
             for (a, c) in unique((k[10], k[11]) for k in keys))
    # Gaussian tables: p, q ranges per (a, c, η), including the shifts by W
    need = Dict{NTuple{3,Int},NTuple{4,Int}}()
    need3 = Dict{NTuple{4,Int},NTuple{5,Int}}()                    # α ≠ β: (a, b, c, η) → ranges of C, m, q
    for k in keys
        iszero(reinterpret(Float64, k[9])) && continue
        k[5] == 0 || throw(ArgumentError("the r₁₂ Gaussian requires no logarithm (j = 0)"))
        for ((p, q, s), _) in W[(k[10], k[11])]
            if k[6] != k[7]
                local g3 = (k[6], k[7], k[8], k[9]); local AB = k[1] + p + k[2] + q
                local o3 = get(need3, g3, (typemax(Int), typemin(Int), 0, typemax(Int), typemin(Int)))
                need3[g3] = (min(o3[1], k[3] + s), max(o3[2], k[3] + s), max(o3[3], AB), min(o3[4], k[4]), max(o3[5], k[4] + AB))
                continue
            end
            (pr, qr) = gauss_range(k[1] + p, k[2] + q, k[3] + s, k[4])
            g = (k[6], k[8], k[9])
            o = get(need, g, (typemax(Int), typemin(Int), typemax(Int), typemin(Int)))
            need[g] = (min(o[1], pr[1]), max(o[2], pr[2]), min(o[3], qr[1]), max(o[4], qr[2]))
        end
    end
    glist = collect(need)
    gtabs = Vector{GaussTable{T}}(undef, length(glist))
    _first_alone(length(glist), i -> _gauss_wide(T, glist[i][2][3])) do i
        local g, r_ = glist[i]
        gtabs[i] = gauss_table(T, reinterpret(Float64, g[1]), reinterpret(Float64, g[2]), reinterpret(Float64, g[3]),
                               (r_[1], r_[2]), (r_[3], r_[4]))    # α = β, so e^{−a r₁ − a r₂} = e^{−a s}
    end
    gtab = Dict(glist[i][1] => gtabs[i] for i in eachindex(glist))
    glist3 = collect(need3)
    gtabs3 = Vector{GaussTable3{T}}(undef, length(glist3))
    _first_alone(length(glist3), i -> _gauss_wide(T, glist3[i][2][4])) do i
        local g, r_ = glist3[i]
        gtabs3[i] = gauss_table3(T, reinterpret(Float64, g[1]), reinterpret(Float64, g[2]), reinterpret(Float64, g[3]),
                                 reinterpret(Float64, g[4]), (r_[1], r_[2]), r_[3], (r_[4], r_[5]))
    end
    gtab3 = Dict(glist3[i][1] => gtabs3[i] for i in eachindex(glist3))
    vals = Vector{T}(undef, length(keys))
    if all(k -> iszero(reinterpret(Float64, k[9])), keys)
        # No Gaussian: collect the 8-tuple elements shifted by the angular weights without duplicates, compute them with the
        # L = 0 machinery (kernel prefetch, grouping by J, heaviest first), then sum.
        # Elements whose angular integral vanishes exactly are skipped: if the σ and r₁₂ exponents do not depend on x = cos θ₁₂
        # (βσ = 0, not split, γ sum 0) and the basis power C = k[3] − 1 of r₁₂ is even with 0 ≤ C < 2 l_min(a, c), then
        # ∫ r₁₂^C W_ac dx = 0 (mirror pairs have (L+1)(L+2)/2 terms whose sum cancels to 0).
        xfree = !ctx.split && isone(ctx.λ) && body === nothing      # W_k: few terms, no cancellation at large l_min
        lmin = Dict(ac => (L == 0 || !xfree ? 0 : Angular.angular_lmin(L, ac...; unnatural=unnatural)) for ac in Base.keys(W))
        zeroel(k) = xfree && iszero(reinterpret(Float64, k[8])) && (C = k[3] - 1; C >= 0 && iseven(C) && C < 2lmin[(k[10], k[11])])
        # Odd C and even C ≥ 2 l_min use partial waves (Sack's expansion, src/partialwave.jl): one-dimensional quadrature per
        # Legendre component of W, with a term count independent of L and no cancellation. Only l_min > 0 (a ≠ c) and powers of
        # ln σ ≤ 2. `_PW_ENABLED[] = false` switches back to the monomial path (for checks).
        comps = Dict(ac => (L >= 1 && xfree && _PW_ENABLED[] ? Angular.legendre_components(L, ac...; unnatural=unnatural) : nothing) for ac in Base.keys(W))
        pwel(k) = xfree && iszero(reinterpret(Float64, k[8])) && comps[(k[10], k[11])] !== nothing && k[5] <= 2 &&
                  (C = k[3] - 1; C >= -1)
        loc = [Set{NTuple{8,Int}}() for _ in 1:ntasks]
        @sync for (t, c) in enumerate(Iterators.partition(eachindex(keys), cld(length(keys), ntasks)))
            Threads.@spawn for i in c
                local k = keys[i]
                (zeroel(k) || pwel(k)) && continue
                for ((p, q, s), _) in W[(k[10], k[11])]
                    push!(loc[t], (k[1] + p, k[2] + q, k[3] + s, k[4], k[5], k[6], k[7], k[8]))
                end
            end
        end
        bkeys = sort!(collect(reduce(union!, loc)))
        bid = Dict(k => Int32(i) for (i, k) in enumerate(bkeys))
        btab = _element_list(T, bkeys)
        isempty(bkeys) || _compute_elements!(btab, ctx, ntasks, 5_000_000; prefetch=!ctx.split)
        Threads.@threads for i in eachindex(keys)
            local k = keys[i]
            local v = zero(T)
            zeroel(k) && (vals[i] = v; continue)
            if pwel(k)
                vals[i] = pw_element(ctx, comps[(k[10], k[11])], k[1] + 1, k[2] + 1, k[3] - 1, k[4], k[5],
                                     reinterpret(Float64, k[6]), reinterpret(Float64, k[7]))
                continue
            end
            for ((p, q, s), w) in W[(k[10], k[11])]
                v += w * btab.vals[bid[(k[1] + p, k[2] + q, k[3] + s, k[4], k[5], k[6], k[7], k[8])]]
            end
            vals[i] = v
        end
        return ElementTable{T}(idx, NTuple{8,Int}[], vals, sofs, hterms)
    end
    next = Threads.Atomic{Int}(1)
    lock(ctx.store.excl) do      # writes to the kernel store: not while another assembly reads it without locks
        @sync for _ in 1:ntasks
            Threads.@spawn begin
                local ec = ElementCache{T}()
                while (i = Threads.atomic_add!(next, 1)) <= length(keys)
                    local k = keys[i]
                    local v = zero(T)
                    local gt = iszero(reinterpret(Float64, k[9])) ? nothing :
                               k[6] == k[7] ? gtab[(k[6], k[8], k[9])] : gtab3[(k[6], k[7], k[8], k[9])]
                    for ((p, q, s), w) in W[(k[10], k[11])]
                        v += w * (gt === nothing ?
                                  _element_from_key!(ec, ctx, (k[1] + p, k[2] + q, k[3] + s, k[4], k[5], k[6], k[7], k[8])) :
                                  element_gauss(gt, ctx.binom, k[1] + p, k[2] + q, k[3] + s, k[4]))
                    end
                    vals[i] = v
                end
            end
        end
    end
    ElementTable{T}(idx, NTuple{8,Int}[], vals, sofs, hterms)
end

"Element from its key (taken from `ctx.elems` if present)."
function _element_from_key!(ec::ElementCache{T}, ctx::IntegralContext{T}, key::NTuple{8,Int}) where {T}
    A, B, C, D, code, ab, bb, cb = key
    a, b, c = reinterpret(Float64, ab), reinterpret(Float64, bb), reinterpret(Float64, cb)
    ctx.split ? element_split!(ec, ctx, A, B, C, D, code >> 2, code & 3, a, b, c) : element!(ec, ctx, A, B, C, D, code, a, b, c)
end

"""
Fill the values of the table: for elements not in memory, compute the needed kernels first in parallel (`prefetch`), then the
elements in parallel (`elements_by_sets`). Concurrent calls on the same context take turns (`store.excl`).
"""
_compute_elements!(tab::ElementTable, ctx::IntegralContext, ntasks::Int, cache_cap::Int; prefetch::Bool=true) =
    lock(() -> _compute_elements_excl!(tab, ctx, ntasks, cache_cap; prefetch=prefetch), ctx.store.excl)
function _compute_elements_excl!(tab::ElementTable{T}, ctx::IntegralContext{T}, ntasks::Int, cache_cap::Int; prefetch::Bool=true) where {T}
    nE = length(tab.keys)
    missing_ = [Int[] for _ in 1:ntasks]
    @sync for (t, c) in enumerate(Iterators.partition(1:nE, cld(nE, ntasks)))
        Threads.@spawn for id in c
            v = _store_get(ctx.elems, tab.keys[id])
            v === nothing ? push!(missing_[t], id) : (tab.vals[id] = v)
        end
    end
    all(isempty, missing_) && return tab
    wt(k) = k[1] + k[2] + k[3] + abs(k[4]) + 4(k[5] & 3)
    # hand out the items heaviest first with an atomic counter; each task returns its local memory
    run(f, list) = begin
        next = Threads.Atomic{Int}(1)
        ecs = [ElementCache{T}(; cap=cache_cap) for _ in 1:ntasks]
        @sync for t in 1:ntasks
            Threads.@spawn begin
                ec = ecs[t]
                while (i = Threads.atomic_add!(next, 1)) <= length(list)
                    f(ec, list[i])
                end
            end
        end
        ecs
    end
    if ctx.split
        # split elements (element_split! and below) do not use the Laplace kernels, so there is no kernel prefetch.
        ecs = run((ec, id) -> (tab.vals[id] = _element_from_key!(ec, ctx, tab.keys[id])), sort!(reduce(vcat, missing_); by=id -> wt(tab.keys[id]), rev=true))
        get(ENV, "TBFC_ECDIAG", "") == "1" && _ecdiag(ecs, ctx)
        return tab
    end
    # The elements by their exponents. Those differing only in J (same (A,B,C,D; a,b,c)) use the same kernels and share the sums, so each
    # group is done once: ids[s][groups[s][k]] is group k of set s, by J.
    parts = Vector{Dict{NTuple{3,Int},Vector{Int}}}(undef, length(missing_))
    Threads.@threads for t in eachindex(missing_)
        d = Dict{NTuple{3,Int},Vector{Int}}(); for id in missing_[t]; push!(get!(() -> Int[], d, tab.keys[id][6:8]), id); end
        parts[t] = d
    end
    bys = foldl((x, y) -> mergewith!(append!, x, y), parts); es = sort!(collect(keys(bys))); ids = [bys[e] for e in es]
    shapes = [NTuple{5,Int}[] for _ in es]; groups = [UnitRange{Int}[] for _ in es]
    Threads.@threads :dynamic for s in eachindex(es)
        v = sort!(ids[s]; by=id -> tab.keys[id][1:5]); i = 1
        while i <= length(v)
            k = tab.keys[v[i]]; j = i; while j < length(v) && tab.keys[v[j+1]][1:4] == k[1:4]; j += 1; end
            push!(shapes[s], (k[1:4]..., tab.keys[v[j]][5])); push!(groups[s], i:j); i = j + 1
        end
    end
    fill!(s, k, v) = for id in @view ids[s][groups[s][k]]; tab.vals[id] = _store_put!(ctx.elems, tab.keys[id], v[tab.keys[id][5]+1]); end
    abc(s) = reinterpret.(Float64, es[s])
    if !prefetch                                # one at a time (for checks); the same values
        run((ec, (s, k)) -> fill!(s, k, elements_upto!(ec, ctx, shapes[s][k]..., abc(s)...)), sort!([(s, k) for s in eachindex(es) for k in eachindex(shapes[s])]; by=((s, k),) -> wt(shapes[s][k]), rev=true))
        return tab
    end
    elements_by_sets(fill!, ctx, ctx.tables, [(abc(s), shapes[s]) for s in eachindex(es)], ntasks)
    tab
end

"Diagnostics (TBFC_ECDIAG=1): entries and size (GB) of each field of the task-local memories (first task and total) and of the shared stores."
function _ecdiag(ecs, ctx)
    for f in (:store, :elems, :monos, :angys, :dpows, :epsgs, :perims)
        hasfield(typeof(ctx), f) || continue
        st = getfield(ctx, f)
        @printf("  shared %-6s %10d entries %8.3f GB (cap %d)\n", f, sum(length, st.shards), sum(Base.summarysize, st.shards) / 1e9, st.cap)
    end
    for f in fieldnames(typeof(ecs[1]))
        v = getfield(ecs[1], f); v isa AbstractDict || continue
        n1 = length(v); s1 = Base.summarysize(v) / 1e9
        nall = sum(ec -> length(getfield(ec, f)), ecs)
        @printf("  memory %-6s first %9d entries %7.3f GB, all %d %10d entries\n", f, n1, s1, length(ecs), nall)
    end
    flush(stdout)
end

# --- Filling the matrices ---------------------------------------------------------
#
# A function is φ_j, or φ_j + s φ_j' with exchange symmetry. H_ab = Σ_u ⟨φ_a|u⟩ c_u over the terms (u, c_u) of Hφ_b; eight rows a are done
# together: their elements for all shifts u are laid side by side, and a term is one operation on eight numbers. H is symmetric up to
# rounding, so of each pair the function with fewer terms is the column (`symmetric`). Sums carry the digits of the kernel sums.
struct _Function{W}
    u::Vector{Int32}; c::Vector{W}            # terms of Hφ
    s::NTuple{3,Int32}                        # S shifts of φ_j and φ_j', sign s (0 without the second)
end
function _Function{W}(tab::ElementTable, (j, j2, sgn)) where {W}
    t = [(u, _towide(W, c)) for (u, c) in tab.hterms[j]]
    sgn == 0 || append!(t, [(u, sgn * _towide(W, c)) for (u, c) in tab.hterms[j2]])
    sort!(t; by=first, alg=MergeSort)
    u = Int32[]; c = W[]
    for (v, x) in t; !isempty(u) && u[end] == v ? (c[end] += x) : (push!(u, v); push!(c, x)); end
    _Function{W}(u, c, (tab.sofs[j], sgn == 0 ? 0 : tab.sofs[j2], sgn))
end
@inline function _shift_sum(f::_Function{W}, w) where {W}
    x = WideVec(zero(W))
    @inbounds for t in eachindex(f.u); x += loadgroup(w, f.u[t]) * WideVec(f.c[t]); end
    s = loadgroup(w, f.s[1])
    f.s[3] == 0 || (s2 = loadgroup(w, f.s[2]); s = f.s[3] > 0 ? s + s2 : s - s2)
    x, s
end

_store!(A::SymPacked, i, j, x) = (_put!(_el(A, i, j), x); nothing)
_store!(A::WidePacked, i, j, x) = _store!(A.P, i, j, x)
_packed(::Type{BigFloat}, n; kw...) = SymPacked(n; precision=precision(BigFloat), kw...)
_packed(::Type{WideFloat{D}}, n; kw...) where {D} = WidePacked{D}(n; kw...)
_store!(A::Matrix{T}, i, j, x) where {T} = (@inbounds A[i, j] = _fromwide(T, x); nothing)
"Copy the lower triangle to the upper one."
function _mirror!(A::Matrix)
    n = size(A, 1); nb = 64
    Threads.@threads :dynamic for J in 1:nb:n
        for I in J:nb:n, j in J:min(J + nb - 1, n), i in max(I, j + 1):min(I + nb - 1, n); @inbounds A[j, i] = A[i, j]; end
    end
    A
end

"""
    _fill(tab, list, ntasks; symmetric, packed, progress, io, spill_dirs, dscale) -> (H, S)

`list`: the functions (j, 0, 0) or (j, j', s) that are the columns. With `symmetric` they are also the rows, in the same order.
"""
function _fill(tab::ElementTable{T}, list, ntasks::Int; symmetric::Bool, packed::Bool=false, progress::Real=0, io::IO=stdout,
               spill_dirs::NTuple{2,Union{Nothing,String}}=(nothing, nothing), dscale=nothing) where {T}
    V = _kq_vector(T); W = eltype(V)
    R, N = _nrows(tab.index), length(list)
    vals = Vector{W}(undef, length(tab.vals)); Threads.@threads for i in eachindex(vals); vals[i] = _towide(W, tab.vals[i]); end
    funs = Vector{_Function{W}}(undef, N); Threads.@threads for j in 1:N; funs[j] = _Function{W}(tab, list[j]); end
    order = symmetric ? sortperm(funs; by=f -> length(f.u)) : collect(1:N)
    D = W[]
    if symmetric && dscale !== nothing
        D = Vector{W}(undef, N)
        Threads.@threads for a in 1:N
            u, u2, sgn = funs[a].s; x = vals[_index(tab.index, u, a)]
            sgn == 0 || (x += sgn * vals[_index(tab.index, u2, a)])
            D[a] = inv(sqrt(x))
        end
        dscale[] = T[_fromwide(T, x) for x in D]
    end
    H, S = symmetric && packed && T <: Union{BigFloat,WideFloat} ? map(d -> _packed(T, N; dir=d), spill_dirs) :
           (Matrix{T}(undef, R, N), Matrix{T}(undef, R, N))
    _fill_rows!(H, S, tab.index, vals, funs, order, D, V, ntasks, symmetric, progress, io)
    symmetric && H isa Matrix && (_mirror!(H); _mirror!(S))
    (H, S)
end
function _fill_rows!(H, S, index, vals::Vector{W}, funs::Vector{_Function{W}}, order, D, ::Type{V}, ntasks, symmetric, progress, io) where {W,V}
    R, N, U = _nrows(index), length(funs), _nshifts(index)
    done = Threads.Atomic{Int}(0); timer = _progress_timer(done, R, progress, io)
    next = Threads.Atomic{Int}(cld(R, 8))     # the last rows first: they have the most columns
    @sync for _ in 1:ntasks
        Threads.@spawn begin
            w = V(undef, 8U)
            while (g = Threads.atomic_sub!(next, 1)) >= 1
                rows = 8g-7:min(8g, R)
                at(q) = symmetric ? order[q] : q
                lanes(f, z) = WideVec{length(z.c.d)}(join_lanes(ntuple(l -> (@inline; l <= length(rows) ? f(at(rows[l])).c : z.c), Val(8))))
                @inbounds for u in 1:U; storegroup!(w, lanes(a -> (@inline; @inbounds vals[_index(index, u, a)]), zero(W)), u); end
                scale = isempty(D) ? WideVec(one(W)) : lanes(a -> D[a], one(W))
                for q in 1:(symmetric ? last(rows) : N)
                    b = at(q); x, s = _shift_sum(funs[b], w)
                    isempty(D) || (d = scale * WideVec(D[b]); x *= d; s *= d)
                    for (l, p) in enumerate(rows)
                        symmetric && p < q && continue
                        i, j = symmetric ? (max(at(p), b), min(at(p), b)) : (p, b)
                        _store!(H, i, j, x[l]); _store!(S, i, j, s[l])
                    end
                end
                Threads.atomic_add!(done, length(rows))
            end
        end
    end
    timer === nothing || close(timer)
    nothing
end
