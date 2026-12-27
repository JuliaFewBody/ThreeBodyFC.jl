# Integrals: element integrals
#
#   I(A,B,C,D,J; a,b,c) = ∫ r₁^A r₂^B r₁₂^C σ^D (ln σ)^J e^{−a r₁ − b r₂ − c r₁₂} dr₁ dr₂ dr₁₂
#
# The volume element r₁r₂r₁₂ is included by the caller (A,B,C + 1). The constant 8π² is dropped (cancels in Rayleigh quotients).
#
# In perimetric coordinates r₁ = v+w, r₂ = u+w, r₁₂ = u+v (Jacobian 2) the exponential separates into
# −ρu u − ρv v − ρw w (ρu = b+c, ρv = a+c, ρw = a+b), and σ = λ(c_u u + v + c_w w) with
# λ = 1+βσ, c_u = (w₂+βσ)/λ, c_w = (1+w₂)/λ (σ = r₁ + w₂ r₂ + βσ r₁₂; c_u = 1, c_w = 2/λ for w₂ = 1). Negative powers and logarithms of σ use the Laplace form
#     σ̃^{−R} = Γ(R)^{−1} ∫ t^{R−1} e^{−tσ̃} dt
# which reduces them to one-dimensional kernels
#     K_j(κ; Nu,Nv,Nw) = ∫₀^∞ t^κ (ln t)^j (ρu+c_u t)^{−Nu} (ρv+t)^{−Nv} (ρw+c_w t)^{−Nw} dt
# The kernel method is a pluggable engine (`KernelQuadrature`, …).
#
# Lowest-level submodule, independent of the FC method (generation, systems, symmetry). The log variable comes as values (βσ, split).
# Choices that do not change results (closed radial forms for a = b, two-dimensional quadrature for a ≠ b, …) are made here from the exponents.

module Integrals

using MultiFloats
using Printf
using SIMD: Vec
using WideFloats: Wide256, WideFloat, WideVec, WideVector, carryfixed, fromfixed, groups, join_lanes, loadgroup, mulfixed, storegroup!
using HighPrecisionLinearAlgebra: mpfr_mul!, mpfr_add!, mpfr_sub!, mpfr_div!, mpfr_mul_si!, mpfr_set!

export KernelEngine, KernelQuadrature, kernels, IntegralContext, ElementCache, element!, element_split!, elements_upto!,
       prefetch_kernels!, describe, GaussTable, gauss_table, element_gauss, gauss_weights, gauss_range, GaussTable3, gauss_table3

"Bits of the working type."
_workbits(::Type{T}) where {T} = T === BigFloat ? precision(BigFloat) : T <: WideFloat ? precision(T) : round(Int, -log2(Float64(eps(T))))

"An extended-precision value as BigFloat (Float64x4 exactly, as the sum of its limbs)."
_tobig(x) = hasproperty(x, :_limbs) ? sum(BigFloat.(x._limbs)) : BigFloat(x)

# --- MPFR constants
# exp, log and Ei of BigFloat take ln 2, π and γ from caches that all threads share behind a read-write lock. When a thread
# recomputes a constant at a higher precision, it allocates while it holds the lock; if the garbage collector starts there, the
# threads that wait for the lock never reach a safepoint and the process hangs. So one task fills the caches well above the
# working precision before threads use them. `Ei` works internally at up to a few times the precision of its argument.
const _MPFR_WARM = Threads.Atomic{Int}(0)
const _MPFR_WARM_LOCK = ReentrantLock()
__init__() = (_MPFR_WARM[] = 0; nothing)      # a value stored by precompilation would not match the caches of this process
function _warm_mpfr_constants(bits::Int=precision(BigFloat))
    _MPFR_WARM[] >= bits && return nothing
    lock(_MPFR_WARM_LOCK) do
        _MPFR_WARM[] >= bits && return nothing
        z = BigFloat(; precision=8bits + 4096)
        ccall((:mpfr_const_euler, :libmpfr), Int32, (Ref{BigFloat}, Int32), z, 0)
        ccall((:mpfr_const_log2, :libmpfr), Int32, (Ref{BigFloat}, Int32), z, 0)
        ccall((:mpfr_const_pi, :libmpfr), Int32, (Ref{BigFloat}, Int32), z, 0)
        _MPFR_WARM[] = bits
        return nothing
    end
end

# --- Constants at integer arguments (computed in BigFloat with 64 bits more than the working precision, at least 1152, then rounded to T)
# Their precision must follow the working precision: fixed 512-bit constants produced spurious eigenvalues once the smallest
# eigenvalue of S fell below their error.
_bigprec() = max(1152, precision(BigFloat) + 64)
_big(f) = setprecision(f, BigFloat, _bigprec())
_euler() = BigFloat(Base.MathConstants.eulergamma)     # MPFR computes it at the current precision
gamma_inv(::Type{T}, R::Int) where {T} = T(_big(() -> inv(BigFloat(factorial(BigInt(R - 1))))))
digamma_int(::Type{T}, R::Int) where {T} = T(_big(() -> sum((inv(BigFloat(i)) for i in 1:R-1); init=BigFloat(0)) - _euler()))
trigamma_int(::Type{T}, R::Int) where {T} = T(_big(() -> BigFloat(π)^2 / 6 - sum((inv(BigFloat(i))^2 for i in 1:R-1); init=BigFloat(0))))
euler_gamma(::Type{T}) where {T} = T(_big(_euler))
pi2over6(::Type{T}) where {T} = T(_big(() -> BigFloat(π)^2 / 6))
factT(::Type{T}, n::Int) where {T} = T(factorial(BigInt(n)))
"""
The tables n!, 1/Γ(R), ψ(R), ψ₁(R), ln n! and C(n, k) up to `nmax`: the same numbers as the functions above give one by one, but every
sum goes on from the one before.
"""
function _integer_tables(::Type{T}, nmax::Int) where {T}
    binom = zeros(T, nmax + 1, nmax + 1); row = [BigInt(1)]                   # row n of Pascal's triangle
    for n in 0:nmax
        for k in 0:n÷2; binom[n+1, k+1] = x = T(row[k+1]); binom[n+1, n-k+1] = x; end
        row = [k == 0 || k == n + 1 ? BigInt(1) : row[k] + row[k+1] for k in 0:n+1]
    end
    fact = [BigInt(1)]; for n in 1:nmax; push!(fact, fact[n] * n); end
    invΓ, ψ, ψ1, lnfact = _big() do
        γ = _euler(); z = BigFloat(π)^2 / 6; h = BigFloat(0); h2 = BigFloat(0); l = BigFloat(0); x = ntuple(_ -> BigFloat[], 4)
        for n in 0:nmax                                                      # h = Σ 1/i, h2 = Σ 1/i², l = Σ ln i for i ≤ n
            if n > 0; y = inv(BigFloat(n)); h += y; h2 += y^2; n > 1 && (l += log(BigFloat(n))); end
            push!(x[4], l); n < nmax && (push!(x[1], inv(BigFloat(fact[n+1]))); push!(x[2], h - γ); push!(x[3], z - h2))
        end
        x
    end
    map(v -> T[T(x) for x in v], (fact, invΓ, ψ, ψ1, lnfact))..., binom      # (rounded with the precision of the caller)
end

# =============================================================================
# Kernel engines
# =============================================================================
abstract type KernelEngine end

"""
    KernelQuadrature(Q; h, slo, shi, cut)

Kernels by the trapezoidal rule in s = ln t. The integrand is positive (no cancellation), so the precision of `Q` is reached.
`Q = Float64x4`: h = 1/12 (discretization error e^{−2π²/h} ≈ 1e-103), s ∈ [−190, 200], cut = 170.
`Q = WideFloat{D}` (default `Wide256`) or `BigFloat` with b bits (`precision(BigFloat)` at construction): h = 2π²/(b ln 2 + 100), cut = b ln 2 + 20,
s ∈ ±(b ln 2 + 35) (truncation below 2^{−b} e^{−20}). The margin 100 in h covers the prefactor of the discretization error
(about 2^{m−1} h^{−(m−1)} for a pole of order m). The discretization error is estimated per kernel and the step refined if
needed (`kernels` halves it; the assembly prefetch refines by quarter octaves). `cut` drops nodes below e^{−cut} of the peak;
the peak and the kept range are found with Float64 shadows and only that range is computed (the log of the integrand
is concave in s, so the kept nodes form one interval). Tables and sums use a `WideFloat` with at least 45 bits more than `Q`,
eight nodes at a time. One table per (ρu, ρv, ρw, c_w) is shared.
"""
struct KernelQuadrature{Q} <: KernelEngine
    h::Float64
    slo::Float64
    shi::Float64
    cut::Float64
    L::Float64          # truncation/range reference e^{−L} (BigFloat: 2^{−b} e^{−20})
    logtol::Float64     # acceptance threshold of the discretization error estimate (log; eps/10 of the working precision)
    maxlevel::Int       # refine the step down to h/2^ℓ (table level q in quarter octaves: step h/2^{q/4}, q ≤ 4 maxlevel)
    tables::Dict{Tuple{Float64,Float64,Float64,Float64,Float64,Int},Any}       # (ρu, ρv, ρw, c_w, c_u, level)
    building::Dict{Tuple{Float64,Float64,Float64,Float64,Float64,Int},Threads.Event}   # tables being built (by one task only)
    lock::ReentrantLock
    nrefined::Threads.Atomic{Int}   # kernels whose step was refined (diagnostic)
    ncapped::Threads.Atomic{Int}    # kernels accepted at maxlevel with the estimate above threshold (quadrature floor, diagnostic)
    capexcess::Threads.Atomic{Float64}   # largest excess in digits (log10) among those
end
function KernelQuadrature(::Type{Q}=Wide256; h=nothing, slo=nothing, shi=nothing, cut=nothing, maxlevel::Int=6) where {Q}
    lne = _workbits(Q) * log(2)      # −ln eps
    L = lne + 20
    free = Q <: Union{BigFloat,WideFloat}
    hx = h === nothing ? (free ? 2π^2 / (lne + 100) : Q === Float64x4 ? 1 / 12 : 1 / 16) : Float64(h)
    cx = cut === nothing ? (free ? L : Q === Float64x4 ? 170.0 : 300.0) : Float64(cut)
    lo = slo === nothing ? (free ? -(L + 15) : -190.0) : Float64(slo)
    hi = shi === nothing ? (free ? L + 15 : 200.0) : Float64(shi)
    KernelQuadrature{Q}(hx, lo, hi, cx, L, -lne - log(10), maxlevel, Dict{Tuple{Float64,Float64,Float64,Float64,Float64,Int},Any}(),
                        Dict{Tuple{Float64,Float64,Float64,Float64,Float64,Int},Threads.Event}(), ReentrantLock(),
                        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Float64}(0.0))
end
describe(io::IO, e::KernelQuadrature{Q}) where {Q} =
    @printf(io, "kernel=quadrature Q=%s h=%.6g s=[%.1f,%.1f] cut=%.1f tol=e^%.0f maxlevel=%d\n",
            Q, e.h, e.slo, e.shi, e.cut, e.logtol, e.maxlevel)

struct _KQTable{V<:WideVector}
    h::Float64      # step (s_i = slo + (i−1)h exactly)
    s::V; t::V; iu::V; iv::V; iw::V          # s, t = eˢ, 1/(ρu+c_u t), 1/(ρv+t), 1/(ρw+c_w t)
    s64::Vector{Float64}; lnu64::Vector{Float64}; lnv64::Vector{Float64}; lnw64::Vector{Float64}      # s and −ln of iu, iv, iw
end
_kq_vector(::Type{BigFloat}) = WideVector{cld(precision(BigFloat) + 45, 52) + 1}       # the size follows the precision at run time
_kq_vector(::Type{Float64}) = WideVector{3}
_kq_vector(::Type{WideFloat{D}}) where {D} = WideVector{D + 1}
_kq_vector(::Type{MultiFloat{Float64,N}}) where {N} = WideVector{N + 2}
_kq_tabletype(::Type{Q}) where {Q} = Q === BigFloat ? _KQTable : _KQTable{_kq_vector(Q)}

"A value of the working type as a WideFloat, and back."
_towide(::Type{W}, x::MultiFloat) where {W<:WideFloat} = sum(W, x._limbs)
_towide(::Type{W}, x::Real) where {W<:WideFloat} = W(x)
_fromwide(::Type{T}, a::WideFloat) where {T} = T(a)
function _fromwide(::Type{Q}, a::WideFloat) where {N,Q<:MultiFloat{Float64,N}}
    q = zero(Q)
    for _ in 1:N; x = Float64(a); q += x; a -= x; end
    q
end

# One table per (ρu, ρv, ρw, c_w, step level). Other tasks wanting the same table wait for it to be built (building it
# simultaneously in all tasks piles up allocations and stalls in GC).
function _kq_table(e::KernelQuadrature{Q}, ρu, ρv, ρw, cw, level::Int=0, cu=1) where {Q}   # level in quarter octaves
    key = (Float64(ρu), Float64(ρv), Float64(ρw), Float64(cw), Float64(cu), level)
    tb, ev = lock(e.lock) do
        t = get(e.tables, key, nothing)
        t === nothing || return (t, nothing)
        ev = get(e.building, key, nothing)
        ev === nothing || return (nothing, ev)
        e.building[key] = Threads.Event()
        (nothing, nothing)
    end
    tb === nothing || return tb::_kq_tabletype(Q)
    if ev !== nothing
        wait(ev)
        return _kq_table(e, ρu, ρv, ρw, cw, level, cu)
    end
    try
        tb = _kq_build(e, Q(ρu), Q(ρv), Q(ρw), Q(cw), _kq_h(e, level), Q(cu))
        lock(() -> (e.tables[key] = tb), e.lock)
    finally
        ev = lock(() -> pop!(e.building, key), e.lock)
        notify(ev)
    end
    tb::_kq_tabletype(Q)
end

# node values are built by all threads
_kq_build(e::KernelQuadrature{Q}, ρu::Q, ρv::Q, ρw::Q, cw::Q, h::Float64, cu::Q=one(Q)) where {Q} = _kq_build(e, _kq_vector(Q), ρu, ρv, ρw, cw, h, cu)
function _kq_build(e::KernelQuadrature{Q}, ::Type{V}, ρu::Q, ρv::Q, ρw::Q, cw::Q, h::Float64, cu::Q) where {Q,V}
    W = eltype(V)
    n = 8cld(round(Int, (e.shi - e.slo) / h) + 1, 8)        # whole groups of eight, so that every number in the tables is a node
    s, t, iu, iv, iw = (V(undef, n) for _ in 1:5); s64, lnu64, lnv64, lnw64 = (Vector{Float64}(undef, n) for _ in 1:4)
    pu, pv, pw, ku, kw = map(x -> WideVec(_towide(W, x)), (ρu, ρv, ρw, cu, cw))
    @sync for c in Iterators.partition(1:groups(s), cld(groups(s), 4Threads.nthreads()))
        Threads.@spawn for g in c
            for i in 8(g-1)+1:8g
                s[i] = W(e.slo) + (i - 1) * W(h); s64[i] = s[i]
                lnu64[i] = _ln64(ρu, cu, s64[i]); lnv64[i] = _ln64(ρv, 1, s64[i]); lnw64[i] = _ln64(ρw, cw, s64[i])
            end
            x = exp(loadgroup(s, g)); storegroup!(t, x, g)
            storegroup!(iu, inv(pu + ku * x), g); storegroup!(iv, inv(pv + x), g); storegroup!(iw, inv(pw + kw * x), g)
        end
    end
    _KQTable{V}(h, s, t, iu, iv, iw, s64, lnu64, lnv64, lnw64)
end
_ln64(ρ, c, s::Float64) = _ln64(Float64(ρ), Float64(c), s)                  # ln(ρ + c eˢ), also where eˢ is outside the range of Float64
_ln64(ρ::Float64, c::Float64, s::Float64) = s > 0 ? s + log(c + ρ * exp(-s)) : ρ > 0 ? log(ρ + c * exp(s)) : s + log(c)

# peak Emax (Float64), the interval lo:hi of nodes within e^{−cut} of it, and the peak node imax.
@inline _kq_E(tb::_KQTable, i, k1, Nu, Nv, Nw) = @inbounds k1 * tb.s64[i] - Nu * tb.lnu64[i] - Nv * tb.lnv64[i] - Nw * tb.lnw64[i]
# imax (the first maximum of a full forward scan) is found by bisection and a scan of a window around the peak.
# E(s) = k₁ s − Σ N ln(ρ + c eˢ) is strictly concave in s (each term has second derivative −N ρ c eˢ/(ρ + c eˢ)² < 0). With δ the
# difference between computed and exact values, scan outward from the bisection point p to the first node L (R on the right)
# with E < E(p) − τ. By concavity Ẽ(i) ≤ Ẽ(L) for i beyond L (else Ẽ(L) ≥ min(Ẽ(i), Ẽ(p)) = Ẽ(p), contradicting
# E(L) ≥ E(p) − 2δ > E(p) − τ), so E(i) < E(p) − τ + 2δ < E(p) cannot be the maximum. τ = 1e-9 S (S bounds the size of the
# terms) is orders of magnitude above δ ≲ 10 eps S.
function _kq_range(tb::_KQTable, k1::Int, Nu::Int, Nv::Int, Nw::Int, cut::Float64)
    n = length(tb.s64)
    E(i) = _kq_E(tb, i, k1, Nu, Nv, Nw)
    a, b = 1, n                                    # first i in [a, b] with E(i+1) − E(i) ≤ 0 (n if none)
    while a < b
        m = (a + b) >>> 1
        E(m + 1) - E(m) <= 0 ? (b = m) : (a = m + 1)
    end
    p = a; Ep = E(p)
    S = 1.0 + k1 * max(abs(tb.s64[1]), abs(tb.s64[n])) + Nu * max(abs(tb.lnu64[1]), abs(tb.lnu64[n])) +
        Nv * max(abs(tb.lnv64[1]), abs(tb.lnv64[n])) + Nw * max(abs(tb.lnw64[1]), abs(tb.lnw64[n]))   # ln(ρ + c eˢ) is monotonic
    τ = 1e-9 * S
    L = p; while L > 1 && E(L - 1) >= Ep - τ; L -= 1; end
    R = p; while R < n && E(R + 1) >= Ep - τ; R += 1; end
    Emax = -Inf; imax = L
    for i in L:R
        Ei = E(i)
        Ei > Emax && (Emax = Ei; imax = i)
    end
    lo = imax; hi = imax
    while lo > firstindex(tb.s64) && _kq_E(tb, lo - 1, k1, Nu, Nv, Nw) >= Emax - cut; lo -= 1; end
    while hi < lastindex(tb.s64) && _kq_E(tb, hi + 1, k1, Nu, Nv, Nw) >= Emax - cut; hi += 1; end
    (Emax, lo, hi, imax)
end

# The integrand is a product of powers f = [t^{κ+1} (ρu+c_u t)^{−Nu}] · [(ρv+t)^{−Nv} (ρw+c_w t)^{−Nw}]. In the
# batched computation per table (`_kernels_batch!`) each bracket becomes a table, so one product per node remains (the
# one-at-a-time `_kq_sum` does the same operations in the same order).
@inline _kq_pair(x::WideVector, k::Int, y::WideVector, n::Int, g::Int) = loadgroup(x, g)^k * loadgroup(y, g)^n

# Sums of one kernel over its groups of eight nodes, as integers: digit vectors with the common exponent `top`, exact except that the
# products are cut below the lowest digit. Node m counts from the end of the groups added so far.
struct _KQSums{L}
    top::Int
    s0::NTuple{L,Int64}; s1::NTuple{L,Int64}; s2::NTuple{L,Int64}; ev::NTuple{L,Int64}     # Σ f, Σ m f, Σ m² f, Σ f over the even nodes
end
# Integrands are below e^{Emax} (1 + tiny); a product can have two leading zero digits.
_kq_sums(::Type{WideFloat{D}}, Emax::Float64) where {D} = (z = ntuple(_ -> 0, Val(D + 2)); _KQSums(floor(Int, Emax / (52 * log(2)) + 1e-6) + 2, z, z, z, z))

const _KQ_BLOCK = 16           # groups added without carries: Σ r(r+1)/2 = 816 for r = 1:16, times 2^52
"""
`a` with the groups g1:g2 (at most `_KQ_BLOCK` of them, following those added before) of the integrand x(g)·y(g) added.

Without multiplications: with r = g₂ − g + 1 counting groups from the last one, C = Σ f, E = Σ r f, G = Σ r(r+1)/2 f for each of the
eight, and node l of a group is m = l − 8r from the end.
"""
@inline function _kq_add(a::_KQSums{L}, x::F1, y::F2, g1::Int, g2::Int) where {L,F1,F2}
    C = E = G = ntuple(_ -> Vec{8,UInt64}(0), Val(L - 1))
    for g in g1:g2
        C = _addv(C, mulfixed(x(g), y(g), a.top)); E = _addv(E, C); G = _addv(G, E)
    end
    c, e, g = carryfixed(C), carryfixed(E), carryfixed(G); n = 8 * (g2 - g1 + 1)
    w = Vec(ntuple(identity, Val(8))); even = Vec(ntuple(l -> iseven(l) ? 1 : 0, Val(8)))
    c0 = ntuple(k -> (@inline; sum(c[k])), Val(L)); ce = ntuple(k -> (@inline; sum(c[k] * even)), Val(L))
    c1 = ntuple(k -> (@inline; sum(c[k] * w - (e[k] << 3))), Val(L))
    c2 = ntuple(k -> (@inline; sum(c[k] * (w * w) - ((e[k] * w) << 4) + (((g[k] << 1) - e[k]) << 6))), Val(L))
    V = Val(L)
    _KQSums{L}(a.top, _carry(k -> (@inline; a.s0[k] + c0[k]), V), _carry(k -> (@inline; a.s1[k] - n * Int128(a.s0[k]) + c1[k]), V),
               _carry(k -> (@inline; a.s2[k] - 2n * Int128(a.s1[k]) + n^2 * Int128(a.s0[k]) + c2[k]), V), _carry(k -> (@inline; a.ev[k] + ce[k]), V))
end
@inline _addv(x::NTuple{L}, y::NTuple{L}) where {L} = ntuple(k -> (@inline; x[k] + y[k]), Val(L))
# The digits f(k)
@inline _carry(f::F, v::Val) where {F} = carryfixed(ntuple(k -> (@inline; Int128(f(k))), v))

"""
(Σ f, Σ s f, Σ s² f, Σ f over even nodes) from the sums `a` over groups up to g2; jc is the peak node. Nodes are equally spaced in s
(s_j = s_c + mh, m = j − jc). Node i is number l of group g with i = 8(g − 1) + l.
"""
function _kq_finish(tb::_KQTable{WideVector{D}}, a::_KQSums{L}, g2::Int, jc::Int) where {D,L}
    n = Int128(8g2 - jc); W = WideFloat{D}; v = Val(L)
    s0, ev = fromfixed(W, a.s0, a.top + 1), fromfixed(W, a.ev, a.top + 1)
    s1 = fromfixed(W, _carry(k -> (@inline; a.s1[k] + n * a.s0[k]), v), a.top + 1)
    s2 = fromfixed(W, _carry(k -> (@inline; a.s2[k] + 2n * a.s1[k] + n^2 * a.s0[k]), v), a.top + 1)
    sc = tb.s[jc]; h = W(tb.h); s1 *= h
    (s0, sc * s0 + s1, sc * (sc * s0 + 2s1) + h * h * s2, ev)
end
# The sums over the groups of eight that contain the nodes lo:hi (the integers do not depend on how the groups are divided into blocks)
function _kq_sum(tb::_KQTable{WideVector{D}}, k1::Int, Nu::Int, Nv::Int, Nw::Int, Emax::Float64, lo::Int, hi::Int, jc::Int) where {D}
    a = _kq_sums(WideFloat{D}, Emax); g2 = cld(hi, 8)
    for g in cld(lo, 8):_KQ_BLOCK:g2
        a = _kq_add(a, g -> _kq_pair(tb.t, k1, tb.iu, Nu, g), g -> _kq_pair(tb.iv, Nv, tb.iw, Nw, g), g, min(g + _KQ_BLOCK - 1, g2))
    end
    _kq_finish(tb, a, g2, jc)
end

"""
    kernels(engine, T, κ, Nu, Nv, Nw, ρu, ρv, ρw, cw, cu=1) -> (K₀, K₁, K₂)

Kernels for j = 0, 1, 2 together (the same integrand with (ln t)^j weights, so node evaluations are shared).
Compares the sum with step h and the sum over even nodes (step 2h): relative difference δ. The discretization error is
ε(h) = P(h) e^{−2π²/h}, so δ ≈ ε(2h); the prefactor P grows like h^{−(m−1)} for a pole of order m = Nu+Nv+Nw, hence
ε(h) ≈ δ e^{−π²/h} 2^{m−1}. If that exceeds eps/10 of the working precision, the table with half the step is used. The
rounding floor of the sum is about 100 eps, so accepted kernels lie within it.
"""
function kernels(e::KernelQuadrature{Q}, ::Type{T}, κ::Int, Nu::Int, Nv::Int, Nw::Int,
                 ρu::T, ρv::T, ρw::T, cw::T, cu::T=one(T)) where {Q,T}
    k1 = κ + 1
    for level in 0:4:4e.maxlevel                  # halve the step each time
        tb = _kq_table(e, ρu, ρv, ρw, cw, level, cu)
        r = _kq_accept(e, T, level, Nu, Nv, Nw, _kq_sum(tb, k1, Nu, Nv, Nw, _kq_range(tb, k1, Nu, Nv, Nw, e.cut)...)...)
        r === nothing || return r
    end
end

"Step h/2^{q/4} of table level q (quarter octaves; exactly h over a power of 2 when q is a multiple of 4)."
_kq_h(e::KernelQuadrature, q::Int) = e.h / 2^(q / 4)

"Estimate ln ε(h) of the discretization error (see `kernels`)."
_kq_logerr(e::KernelQuadrature, q, m, a0, ev) = log(Float64(abs((a0 - 2ev) / a0))) - π^2 / _kq_h(e, q) + (m - 1) * log(2)

# expected acceptance level for a kernel with ln ε = le at level q: ε(h') = ε(h) e^{2π²/h − 2π²/h'} (h/h')^{m−1} (prefactor ∝ h^{−(m−1)})
function _kq_nextlevel(e::KernelQuadrature, q, m, le)
    h = _kq_h(e, q)
    for q2 in q+1:4e.maxlevel
        h2 = _kq_h(e, q2)
        le + 2π^2 / h - 2π^2 / h2 + (m - 1) * log(h / h2) <= e.logtol && return q2
    end
    4e.maxlevel
end

# (K₀, K₁, K₂) if the sum at step level `level` (quarter octaves) is accepted, nothing if the step must be refined
function _kq_accept(e::KernelQuadrature, ::Type{T}, level, Nu, Nv, Nw, a0, a1, a2, ev) where {T}
    h = _kq_h(e, level)
    le = _kq_logerr(e, level, Nu + Nv + Nw, a0, ev)
    if le <= e.logtol || level >= 4e.maxlevel
        level > 0 && Threads.atomic_add!(e.nrefined, 1)
        if !(le <= e.logtol)          # accepted at the step cap (or NaN): the kernel error exceeds the working-precision threshold
            Threads.atomic_add!(e.ncapped, 1)
            Threads.atomic_max!(e.capexcess, isfinite(le) ? (le - e.logtol) / log(10) : Inf)
        end
        return (_fromwide(T, a0 * h), _fromwide(T, a1 * h), _fromwide(T, a2 * h))
    end
    nothing
end

"Memory of a task of `_kernels_batch!`: its tables, and for every kernel its sums and the last group added."
mutable struct _KQMemory{V,S}
    buf::V
    sums::Vector{S}
    upto::Vector{Int}
    used::Bool
end
_KQMemory{V,S}(buf::V) where {V,S} = _KQMemory{V,S}(buf, S[], Int[], false)

# Kernels of one table (ρu, ρv, ρw, c_w) together. The integrand is a product of two pairs [t^{κ+1}(ρu+c_u t)^{−Nu}] and
# [(ρv+t)^{−Nv}(ρw+c_w t)^{−Nw}]; the nodes are divided into blocks of `_KQ_BLOCK` groups, and for each block a task tabulates the powers and
# pairs that the kernels need there (one product per node and kernel remains) and adds the block to its own sums, so that everything it reads
# again is still in the cache. The sums are integers: the result does not depend on the division and is bit-identical to `kernels`. Kernels not
# accepted at step h (needing finer tables) are returned with their expected level for a redo. `work` keeps the memory for the next batch.
function _kernels_batch!(st, e::KernelQuadrature, items, cw::T, ntasks::Int, q::Int=0, cu::T=one(T), work::Ref{Any}=Ref{Any}(nothing)) where {T}
    _, (_, _, _, _, ρu, ρv, ρw) = items[1]
    _kernels_batch!(st, e, _kq_table(e, ρu, ρv, ρw, cw, q, cu), items, T, ntasks, q, work)
end
function _kernels_batch!(st, e::KernelQuadrature, tb::_KQTable{V}, items, ::Type{T}, ntasks::Int, q::Int, work::Ref{Any}) where {V,T}
    isempty(items) && return Tuple{eltype(items),Int}[]
    rng = Vector{Tuple{Float64,Int,Int,Int}}(undef, length(items))      # per kernel (Emax, lo, hi, peak)
    _kq_tasks(length(items), 256, ntasks) do _, is
        for i in is; κ, Nu, Nv, Nw = items[i][2]; rng[i] = _kq_range(tb, κ + 1, Nu, Nv, Nw, e.cut); end
    end
    # The groups needed of every pair (side 1: t, 1/u; side 2: 1/v, 1/w) and of every power (base 1 to 4)
    need = Dict{NTuple{3,Int},UnitRange{Int}}(); needp = Dict{NTuple{2,Int},UnitRange{Int}}()
    widen!(d, k, r) = (o = get(d, k, r); d[k] = min(first(o), first(r)):max(last(o), last(r)))
    for (i, it) in enumerate(items)
        κ, Nu, Nv, Nw = it[2]; r = cld(rng[i][2], 8):cld(rng[i][3], 8)
        widen!(need, (1, κ + 1, Nu), r); widen!(need, (2, Nv, Nw), r)
    end
    for ((side, a, b), r) in need; widen!(needp, (2side - 1, a), r); widen!(needp, (2side, b), r); end
    # Their places in the memory of a task: powers, pairs of side 1, pairs of side 2
    powers = collect(needp); np = length(powers); ip = Dict(k => i for (i, (k, _)) in enumerate(powers))
    ks = vcat((_kq_order(k for k in keys(need) if k[1] == side) for side in 1:2)...); ik = Dict(k => np + i for (i, k) in enumerate(ks))
    pairs = [(ip[(2side - 1, a)], ip[(2side, b)], need[(side, a, b)]) for (side, a, b) in ks]
    kern = [(κ = it[2][1]; (ik[(1, κ + 1, it[2][2])], ik[(2, it[2][3], it[2][4])], cld(rng[i][2], 8), cld(rng[i][3], 8), i)) for (i, it) in enumerate(items)]
    sort!(kern; by=k -> (k[1] ÷ _KQ_TILE, k[2] ÷ _KQ_TILE, k))                                     # kernels that share pairs together
    g0 = minimum(k -> k[3], kern); nb = cld(maximum(k -> k[4], kern) - g0 + 1, _KQ_BLOCK); nt = min(ntasks, nb)
    n = 8 * _KQ_BLOCK * (np + length(ks))
    M = _KQMemory{V,typeof(_kq_sums(eltype(V), 0.0))}; mem = (work[] isa Vector{M} ? work[] : (work[] = M[]))::Vector{M}
    while length(mem) < nt; push!(mem, M(V(undef, 0))); end
    foreach(x -> x.used = false, mem)
    _kq_tasks(nb, 1, nt) do t, bs
        x = mem[t]
        if !x.used                                # its first block
            8groups(x.buf) >= n || (x.buf = V(undef, n + n ÷ 4)); resize!(x.sums, length(kern)); resize!(x.upto, length(kern)); x.used = true
            for (j, k) in enumerate(kern); x.sums[j] = _kq_sums(eltype(V), rng[k[5]][1]); x.upto[j] = 0; end
        end
        for b in bs; _kq_block!(x.sums, x.upto, tb, x.buf, powers, pairs, kern, g0 + (b - 1) * _KQ_BLOCK, np); end
    end
    retry = [Tuple{eltype(items),Int}[] for _ in 1:ntasks]
    _kq_tasks(length(kern), 64, ntasks) do t, js
        for j in js
            _, _, _, g2, i = kern[j]; a = nothing
            for s in 1:nt
                (!mem[s].used || mem[s].upto[j] == 0) && continue
                x = _kq_shift(mem[s].sums[j], 8 * (g2 - mem[s].upto[j])); a = a === nothing ? x : _kq_plus(a, x)
            end
            key, (_, Nu, Nv, Nw, _, _, _) = items[i]; m = Nu + Nv + Nw; v = _kq_finish(tb, a, g2, rng[i][4])
            r = _kq_accept(e, T, q, Nu, Nv, Nw, v...)
            r === nothing ? push!(retry[t], (items[i], _kq_nextlevel(e, q, m, _kq_logerr(e, q, m, v[1], v[4])))) : _store_put!(st, key, r)
        end
    end
    reduce(vcat, retry)
end
const _KQ_TILE = 32
# pairs in an order in which neighbours are needed on nearly the same nodes and in the same kernels
_kq_order(ks) = sort!(collect(ks); by=k -> k[1] == 1 ? (k[3] - k[2], k[2]) : (k[2] + k[3], k[2]))
"The groups g:g+_KQ_BLOCK-1 of all kernels: tables of the powers and pairs in `buf`, then the sums."
function _kq_block!(sums, upto, tb::_KQTable{WideVector{D}}, buf::WideVector{D}, powers, pairs, kern, g::Int, np::Int) where {D}
    bases = (tb.t, tb.iu, tb.iv, tb.iw); h = g + _KQ_BLOCK - 1; at(k) = (k - 1) * _KQ_BLOCK - g + 1        # table k has group i at at(k) + i
    for (k, ((s, m), r)) in enumerate(powers), i in max(g, first(r)):min(h, last(r)); storegroup!(buf, loadgroup(bases[s], i)^m, at(k) + i); end
    for (k, (x, y, r)) in enumerate(pairs), i in max(g, first(r)):min(h, last(r)); storegroup!(buf, loadgroup(buf, at(x) + i) * loadgroup(buf, at(y) + i), at(np + k) + i); end
    @inbounds for (j, (x, y, g1, g2, _)) in enumerate(kern)
        r1, r2 = max(g, g1), min(h, g2); r1 <= r2 || continue
        ox, oy = at(x), at(y); a = sums[j]
        upto[j] == 0 || upto[j] == r1 - 1 || (a = _kq_shift(a, 8 * (r1 - 1 - upto[j])))
        sums[j] = _kq_add(a, i -> (@inline; loadgroup(buf, ox + i)), i -> (@inline; loadgroup(buf, oy + i)), r1, r2); upto[j] = r2
    end
end
"The sums with the nodes counted from n nodes later on, and the sum of two such sums."
_kq_shift(a::_KQSums{L}, n::Int) where {L} = n == 0 ? a :
    _KQSums{L}(a.top, a.s0, _carry(k -> (@inline; a.s1[k] - n * Int128(a.s0[k])), Val(L)), _carry(k -> (@inline; a.s2[k] - 2n * Int128(a.s1[k]) + n^2 * Int128(a.s0[k])), Val(L)), a.ev)
_kq_plus(a::_KQSums{L}, b::_KQSums{L}) where {L} = (add(x, y) = _carry(k -> (@inline; Int128(x[k]) + y[k]), Val(L)); _KQSums{L}(a.top, add(a.s0, b.s0), add(a.s1, b.s1), add(a.s2, b.s2), add(a.ev, b.ev)))
"f(t, r) for the numbers 1:n in ranges r of `chunk` numbers, by at most `ntasks` tasks t."
function _kq_tasks(f::F, n::Int, chunk::Int, ntasks::Int) where {F}
    next = Threads.Atomic{Int}(1); go(t) = while (i = Threads.atomic_add!(next, chunk)) <= n; f(t, i:min(i + chunk - 1, n)); end
    nt = min(ntasks, cld(n, chunk))
    nt <= 1 ? go(1) : (@sync for t in 1:nt; Threads.@spawn go(t); end)
    nothing
end

# =============================================================================
# Element integrals
# =============================================================================
"""
Memo shared across tasks (kernels and element integrals). Values depend only on the key, so any task computes the same bits.
Sharded by hash with a lock per shard. When the total exceeds `cap`, all shards are emptied (bounded memory).
"""
struct SharedStore{K,V}
    shards::Vector{Dict{K,V}}
    inflight::Vector{Dict{K,Threads.Event}}    # keys being computed (so that several tasks do not compute the same key)
    locks::Vector{Threads.SpinLock}
    count::Threads.Atomic{Int}
    cap::Int
    waited_ns::Threads.Atomic{Int}    # total time spent waiting for other tasks (diagnostic)
    excl::ReentrantLock               # kernel store: held by one element computation at a time
end
SharedStore{K,V}(; nshards::Int=256, cap::Int=20_000_000) where {K,V} =
    SharedStore{K,V}([Dict{K,V}() for _ in 1:nshards], [Dict{K,Threads.Event}() for _ in 1:nshards],
                     [Threads.SpinLock() for _ in 1:nshards], Threads.Atomic{Int}(0), cap, Threads.Atomic{Int}(0),
                     ReentrantLock())
const KernelStore{T} = SharedStore{NTuple{7,Int},NTuple{3,T}}
const ElementStore{T} = SharedStore{NTuple{8,Int},T}

# The locked sections are only Dict get/setindex! (no exceptions), so no try/finally: try/finally or lock(f, l) boxes the
# return values (Float64x4 or kernel triples) and allocates on every read.
function _store_get(st::SharedStore{K,V}, key) where {K,V}
    i = Int(hash(key) % length(st.shards)) + 1
    lock(st.locks[i]); v = get(st.shards[i], key, nothing); unlock(st.locks[i])
    v
end
function _trim!(st::SharedStore)
    st.count[] > st.cap || return st
    for i in eachindex(st.shards)
        lock(st.locks[i]); empty!(st.shards[i]); unlock(st.locks[i])
    end
    Threads.atomic_xchg!(st.count, 0)
    st
end
# drop all memory (at the last stage, before packing; values remain only in the element table)
function _clear!(st::SharedStore)
    for i in eachindex(st.shards)
        lock(st.locks[i]); empty!(st.shards[i]); sizehint!(st.shards[i], 0); unlock(st.locks[i])
    end
    Threads.atomic_xchg!(st.count, 0)
    st
end
function _store_put!(st::SharedStore{K,V}, key, v::V) where {K,V}
    _trim!(st)
    i = Int(hash(key) % length(st.shards)) + 1
    lock(st.locks[i])
    haskey(st.shards[i], key) || (st.shards[i][key] = v; Threads.atomic_add!(st.count, 1))
    unlock(st.locks[i])
    v
end

# value of a key; if absent, one task computes f() and others asking for the same key wait for it
function _store_get!(f, st::SharedStore{K,V}, key) where {K,V}
    i = Int(hash(key) % length(st.shards)) + 1
    lock(st.locks[i])
    v = get(st.shards[i], key, nothing)
    if v !== nothing
        unlock(st.locks[i]); return v
    end
    ev = get(st.inflight[i], key, nothing)
    owner = ev === nothing
    owner && (ev = st.inflight[i][key] = Threads.Event())
    unlock(st.locks[i])
    if !owner
        t0 = time_ns(); wait(ev); Threads.atomic_add!(st.waited_ns, Int(time_ns() - t0))
        w = _store_get(st, key)
        return w === nothing ? f()::V : w      # emptied by cap while waiting (or the computation threw)
    end
    r = try
        f()::V
    catch
        lock(st.locks[i]); delete!(st.inflight[i], key); unlock(st.locks[i]); notify(ev)
        rethrow()
    end
    _store_put!(st, key, r)
    lock(st.locks[i]); delete!(st.inflight[i], key); unlock(st.locks[i]); notify(ev)
    r
end

# Kernels of the assembly. The power parts (κ, Nu, Nv, Nw) of the kernels are numbered once and are the same for all exponent sets, so
# that an element is a sum over a list of numbers, made once per (κ, A, B, C, m). The values of eight exponent sets lie side by side:
# the same element of all eight is one sum of `WideVec`s.
struct KernelTables{T,V<:WideVector}
    number::Dict{NTuple{4,Int},Int32}
    powers::Vector{NTuple{4,Int}}                        # by number
    lists::Dict{NTuple{5,Int},Vector{Int32}}             # (κ, A, B, C, m) → numbers of the kernels of the monomials, in their order
    place::Dict{NTuple{3,Int},Int}                       # (ρu, ρv, ρw) as Float64 bits → place: lane l of block b is 8(b − 1) + l
    ρ::Vector{NTuple{3,T}}                               # by place
    has::Vector{Vector{Bool}}                            # by place and number
    val::Vector{NTuple{3,V}}                             # by block: K₀, K₁, K₂ with group n for number n
end
KernelTables{T}() where {T} = KernelTables{T,_kq_vector(T)}(Dict{NTuple{4,Int},Int32}(), NTuple{4,Int}[], Dict{NTuple{5,Int},Vector{Int32}}(),
                                                          Dict{NTuple{3,Int},Int}(), NTuple{3,T}[], Vector{Bool}[], NTuple{3,_kq_vector(T)}[])
_clear!(t::KernelTables) = (foreach(d -> (empty!(d); sizehint!(d, 0)), (t.number, t.lists, t.place)); foreach(empty!, (t.powers, t.ρ, t.has, t.val)); t)
_trim!(t::KernelTables, cap::Int) = (length(t.powers) * length(t.place) > cap && _clear!(t); t)
function _store_put!(t::KernelTables{T,V}, key::NTuple{7,Int}, v::NTuple{3,T}) where {T,V}
    p = t.place[key[5:7]]; n = Int(t.number[key[1:4]])
    b, l = (p - 1) >> 3 + 1, (p - 1) & 7 + 1
    for j in 1:3; t.val[b][j][8(n-1)+l] = _towide(eltype(V), v[j]); end
    t.has[p][n] = true
    v
end
"Places for the exponent sets with the given ρ, and room for the kernels numbered so far."
function _make_room!(t::KernelTables{T,V}, sets) where {T,V}
    for (rk, ρ) in sets
        get!(t.place, rk) do
            push!(t.ρ, ρ); push!(t.has, Bool[]); length(t.ρ)
        end
    end
    n = length(t.powers)
    for h in t.has; m = length(h); resize!(h, n); h[m+1:end] .= false; end
    while 8length(t.val) < length(t.ρ); push!(t.val, ntuple(_ -> V(undef, 0), 3)); end
    Threads.@threads for b in eachindex(t.val)
        groups(t.val[b][1]) < n || continue
        t.val[b] = map(t.val[b]) do x
            y = V(undef, 8max(n, 3groups(x) ÷ 2)); for g in 1:groups(x); storegroup!(y, loadgroup(x, g), g); end; y
        end
    end
end

"(x, y) grid for a ≠ b: Gauss–Legendre nodes on [0,1] (shared by x and y) and φ, ln φ at the nodes."
struct ABGrid{T}
    n::Int
    x::Vector{T}
    w::Vector{T}
    φ::Vector{T}
    lnφ::Vector{T}
end

"""
    IntegralContext(T, engine; βσ=0.0, split=false, ...)

What the element integrals need. Each task gets its own `ElementCache`. The log variable is σ = r₁ + r₂ + βσ r₁₂;
`split=true` is the new logarithmic form (powers of s × ln σ). ThreeBodyFC calls `IntegralContext(T, engine, lv::LogVariable)`.
"""
struct IntegralContext{T,E<:KernelEngine}
    engine::E
    store::KernelStore{T}
    tables::KernelTables{T}   # kernels of the assembly (their digits follow from T, for BigFloat from the precision)
    elems::ElementStore{T}    # element integrals (shared across stages and tasks)
    λ::T
    lnλ::T
    cw::T
    γE::T
    π2o6::T
    fact::Vector{T}          # fact[n+1] = n!
    binom::Matrix{T}         # binom[n+1, k+1] = C(n,k)
    invΓ::Vector{T}          # invΓ[R] = 1/Γ(R)
    ψ::Vector{T}             # ψ[R]
    ψ1::Vector{T}            # ψ₁[R]
    lnfact::Vector{T}        # lnfact[n+1] = ln n!
    split::Bool              # LogVariable(split=true): s^d [ln σ]^j
    βs::T                    # βσ (angular part of split: φ(x) = 1 + βσ(1 − x))
    xleg::Vector{T}          # Gauss–Legendre nodes on [0,1] (angular part of split)
    wleg::Vector{T}
    φleg::Vector{T}          # φ(x) and ln φ(x) at the nodes
    lnφleg::Vector{T}
    abgrids::Dict{Int,ABGrid{T}} # (x, y) grids for a ≠ b (node count → grid), chosen by exponent ratio and built on demand (_abgrid)
    ablock::ReentrantLock
    nab::Int
    monos::SharedStore{NTuple{4,Int},Vector{Tuple{Int,Int,Int,T}}}   # monomial lists of the σ path (per A,B,C,m, shared across tasks)
    cu::T                    # coefficient of u in σ̃ = c_u u + v + c_w w (1 for w₂ = 1)
    # quantities on the split and a≠b grids (shared across tasks, read only; per-task copies multiplied the memory)
    angys::SharedStore{NTuple{6,Int},NTuple{3,Vector{T}}}
    dpows::SharedStore{NTuple{4,Int},Matrix{T}}
    epsgs::SharedStore{NTuple{3,Int},Tuple{Vector{T},Vector{T},Matrix{T},Matrix{T}}}
    # perimetric expansions (v+w)^A (u+w)^B (u+v)^C (per A,B,C, shared across tasks, read only; per-task copies duplicated
    # (A+1)(B+1)(C+1) values per term in every task)
    perims::SharedStore{NTuple{3,Int},Vector{Tuple{Int,Int,Int,T}}}
end

function IntegralContext(::Type{T}, engine::KernelEngine; βσ::Float64=0.0, split::Bool=false, w2::Float64=1.0, nmax::Int=300,
                         kernel_cap::Int=20_000_000, elem_cap::Int=20_000_000, nleg::Int=192, nab::Int=80) where {T}
    _warm_mpfr_constants()
    λb = _big(() -> 1 + BigFloat(βσ))     # 1+βσ without Float64 rounding
    split && w2 != 1 && throw(ArgumentError("split requires w₂ = 1"))
    cwb = _big(() -> (1 + BigFloat(w2)) / λb); cub = _big(() -> (BigFloat(w2) + BigFloat(βσ)) / λb)
    xl, wl = split ? gauss_legendre01(T, nleg) : (T[], T[])
    βb = _big(() -> BigFloat(βσ))
    φl = [T(_big(() -> 1 + βb * (1 - _tobig(x)))) for x in xl]
    lnφl = [T(_big(() -> log(1 + βb * (1 - _tobig(x))))) for x in xl]
    abgrids = Dict{Int,ABGrid{T}}()
    if split
        for m in (nab, round(Int, 1.6nab))     # defaults 80, 128; grids for exponent ratios above 10 are built on demand
            abgrids[m] = _make_abgrid(T, m, βb)
        end
    end
    fact, invΓ, ψ, ψ1, lnfact, binom = _integer_tables(T, nmax)
    IntegralContext{T,typeof(engine)}(engine, KernelStore{T}(; cap=kernel_cap), KernelTables{T}(), ElementStore{T}(; cap=elem_cap), T(λb), T(_big(() -> log(λb))), T(cwb),
                                      euler_gamma(T), pi2over6(T), fact, binom, invΓ, ψ, ψ1, lnfact,
                                      split, T(βb), xl, wl, φl, lnφl, abgrids, ReentrantLock(), nab,
                                      SharedStore{NTuple{4,Int},Vector{Tuple{Int,Int,Int,T}}}(; nshards=64, cap=typemax(Int)), T(cub),
                                      # capped by entry count; beyond it emptied and recomputed (same values)
                                      SharedStore{NTuple{6,Int},NTuple{3,Vector{T}}}(; nshards=64, cap=200_000),
                                      SharedStore{NTuple{4,Int},Matrix{T}}(; nshards=64, cap=4_000),
                                      SharedStore{NTuple{3,Int},Tuple{Vector{T},Vector{T},Matrix{T},Matrix{T}}}(; nshards=16, cap=2_000),
                                      SharedStore{NTuple{3,Int},Vector{Tuple{Int,Int,Int,T}}}(; nshards=64, cap=typemax(Int)))
end

"""
    gauss_legendre01(T, n) -> (x, w)

Gauss–Legendre nodes and weights on [0, 1], computed by Newton's method in BigFloat (`_bigprec()` bits) and rounded to T.
"""
function gauss_legendre01(::Type{T}, n::Int) where {T}
    # Newton starts from Float64 iterates, uses the ±z symmetry (half the roots), and distributes roots over threads.
    # The BigFloat recurrence uses in-place MPFR (no per-operation allocation or precision lookups), and the Newton precision
    # doubles 106 → 212 → … with only the last two iterations at full precision.
    function legp(z, n)
        p0 = one(z); p1 = z
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        p1, n * (z * p1 - p0) / (z * z - 1)
    end
    _big() do
        prec = precision(BigFloat)
        x = Vector{BigFloat}(undef, n); w = Vector{BigFloat}(undef, n)
        m = cld(n, 2)
        levels = Int[]; b = 106
        while b < prec
            push!(levels, b); b *= 2
        end
        append!(levels, (prec, prec))
        Threads.@threads for i in 1:m
            zf = cos(π * (i - 0.25) / (n + 0.5))
            for _ in 1:10
                p, pp = legp(zf, n); dz = p / pp; zf -= dz
                abs(dz) < 4eps() && break
            end
            local z, pp
            if isodd(n) && i == m
                z = BigFloat(0; precision=prec)
                pp = _legp_big!(z, n, ntuple(_ -> BigFloat(; precision=prec), 5))[2]
            else
                z = BigFloat(zf; precision=levels[1])
                k = 0
                while true
                    k += 1
                    lv = levels[min(k, length(levels))]
                    zl = BigFloat(z; precision=lv)
                    buf = ntuple(_ -> BigFloat(; precision=lv), 5)
                    p, pp = _legp_big!(zl, n, buf)
                    dz = BigFloat(; precision=lv); mpfr_div!(dz, p, pp)
                    mpfr_sub!(zl, zl, dz)
                    z = zl
                    # compare as BigFloat exponents (Float64 2.0^-(prec−12) underflows to 0 for prec > 1086)
                    k >= length(levels) && (iszero(dz) || exponent(dz) < 12 - prec) && break
                    k > length(levels) + 100 && error("gauss_legendre01: Newton does not converge (n = $n, root $i)")
                end
                pp = _legp_big!(z, n, ntuple(_ -> BigFloat(; precision=prec), 5))[2]
            end
            x[i] = (1 - z) / 2; w[i] = 1 / ((1 - z * z) * pp * pp)
            x[n+1-i] = (1 + z) / 2; w[n+1-i] = w[i]
        end
        (T.(x), T.(w))
    end
end

_mpfr_div_si!(z::BigFloat, x::BigFloat, k::Integer) =
    (ccall((:mpfr_div_si, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Int32), z, x, k, 0); z)
# P_n(z) and P_n'(z) with in-place MPFR (the 5 numbers in buf have z's precision; returns two of them)
function _legp_big!(z::BigFloat, n::Int, buf::NTuple{5,BigFloat})
    p0, p1, t, u, v = buf
    ccall((:mpfr_set_si, :libmpfr), Int32, (Ref{BigFloat}, Clong, Int32), p0, 1, 0)
    mpfr_set!(p1, z)
    for k in 2:n
        mpfr_mul!(t, z, p1); mpfr_mul_si!(t, t, 2k - 1)
        mpfr_mul_si!(u, p0, k - 1); mpfr_sub!(t, t, u); _mpfr_div_si!(t, t, k)
        p0, p1, t = p1, t, p0
    end
    # P_n' = n (z P_n − P_{n−1}) / (z² − 1)
    mpfr_mul!(u, z, p1); mpfr_sub!(u, u, p0); mpfr_mul_si!(u, u, n)
    mpfr_mul!(v, z, z); ccall((:mpfr_sub_si, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Int32), v, v, 1, 0)
    mpfr_div!(u, u, v)
    (p1, u)
end

"Task-local cache (elements and kernels), not shared between threads."
struct ElementCache{T}
    elem::Dict{NTuple{8,Int},T}
    kern::Dict{NTuple{7,Int},NTuple{3,T}}
    ang::Dict{NTuple{8,Int},T}       # angular part of split
    angy::Dict{NTuple{6,Int},NTuple{3,Vector{T}}}   # split, a≠b: y integrals per x node (k = 0,1,2)
    epsg::Dict{NTuple{3,Int},Tuple{Vector{T},Vector{T},Matrix{T},Matrix{T}}}   # split, a≠b: ln E₀, ln F, D, ln D
    wvec::Dict{NTuple{5,Int},Vector{T}}   # split, a≠b: w x^r (1−x)^P φ^{−R} (ln φ)^e at the x nodes (per grid size)
    term::Dict{NTuple{9,Int},T}           # split, a≠b: integral of one perimetric term (p,q,r,N,R,J; a,b,c)
    dpow::Dict{NTuple{4,Int},Matrix{T}}   # split, a≠b: D^m on the (x,t) grid
    wty::Dict{NTuple{3,Int},Vector{T}}    # split, a≠b: t weights w t^p (1−t)^q
    perim::Dict{NTuple{3,Int},Vector{Tuple{Int,Int,Int,T}}}   # perimetric expansions (per A,B,C)
    mono::Dict{NTuple{4,Int},Vector{Tuple{Int,Int,Int,T}}}    # σ path: perimetric expansion × σ̃^m as monomials (per A,B,C,m)
    cap::Int
    # split, a = b, c = 0 (s,t,u) path (_element_split_stu): sums with cancellation in BigFloat at working precision + 64 bits
    stuS::Dict{NTuple{5,Int},T}              # S_i(A,B,C,R) = Σ_k c_k/(k+1) Ω(C+k+1, R, i) (rounded to the working precision)
    stuc::Dict{NTuple{2,Int},Vector{BigFloat}}   # c_k/(k+1) (even k, per A,B, high precision)
    stuΩ::Dict{NTuple{3,Int},BigFloat}       # Ω(m,R,i) = ∫₀¹ y^m φ^{−R} (ln φ)^i, φ = 1 + βσ y (high precision)
    stuleg::Dict{Int,NTuple{4,Vector{BigFloat}}}   # high-precision Gauss–Legendre (per bit count): y, w, φ, ln φ
end
ElementCache{T}(; cap::Int=5_000_000) where {T} =
    ElementCache{T}(Dict{NTuple{8,Int},T}(), Dict{NTuple{7,Int},NTuple{3,T}}(), Dict{NTuple{8,Int},T}(),
                    Dict{NTuple{6,Int},NTuple{3,Vector{T}}}(), Dict{NTuple{3,Int},Tuple{Vector{T},Vector{T},Matrix{T},Matrix{T}}}(),
                    Dict{NTuple{5,Int},Vector{T}}(), Dict{NTuple{9,Int},T}(),
                    Dict{NTuple{4,Int},Matrix{T}}(), Dict{NTuple{3,Int},Vector{T}}(),
                    Dict{NTuple{3,Int},Vector{Tuple{Int,Int,Int,T}}}(),
                    Dict{NTuple{4,Int},Vector{Tuple{Int,Int,Int,T}}}(), cap,
                    Dict{NTuple{5,Int},T}(), Dict{NTuple{2,Int},Vector{BigFloat}}(), Dict{NTuple{3,Int},BigFloat}(),
                    Dict{Int,NTuple{4,Vector{BigFloat}}}())

@inline _bits(x::Float64) = reinterpret(Int64, x)

function _kernels_cached!(ec::ElementCache{T}, ctx::IntegralContext{T}, κ, Nu, Nv, Nw,
                          ρu::T, ρv::T, ρw::T, rkey::NTuple{3,Int}) where {T}
    key = (κ, Nu, Nv, Nw, rkey...)
    v = get(ec.kern, key, nothing)
    v === nothing || return v
    length(ec.kern) > ec.cap && empty!(ec.kern)
    v = _store_get!(() -> kernels(ctx.engine, T, κ, Nu, Nv, Nw, ρu, ρv, ρw, ctx.cw, ctx.cu), ctx.store, key)
    ec.kern[key] = v
    v
end

"Numbers of the kernels κ of the monomials of (A, B, C, m)."
_kernel_list!(t::KernelTables{T}, mono, key::NTuple{5,Int}) where {T} = get!(t.lists, key) do
    map(mono) do (P, Q, R, _)
        k = (key[1], P + 1, Q + 1, R + 1)
        get!(() -> (push!(t.powers, k); Int32(length(t.powers))), t.number, k)
    end
end

"The monomials (κ, A, B, C, m) whose kernels an element needs, or nothing."
_kernel_monomials(A, B, C, D, Jmax) = D < 0 ? (-D - 1, A, B, C, 0) : Jmax > 0 ? (0, A, B, C, D + 1) : nothing

"""
    elements_by_sets(f, ctx, tables, sets, ntasks)

Values of many elements: `sets` lists ((a, b, c), [(A, B, C, D, Jmax), …]), and f(i, k, (v₀, v₁, v₂)) receives those of element k of set i
as `elements_upto!` gives them, from several tasks. The missing kernels are computed first.
"""
function elements_by_sets(f::F, ctx::IntegralContext{T}, t::KernelTables{T,V}, sets, ntasks::Int) where {F,T,V}
    W = eltype(V)
    _trim!(t, ctx.store.cap)
    # monomials (shared) with their coefficients, then the numbers of their kernels
    need = Set{NTuple{5,Int}}(); monos = Set{NTuple{4,Int}}()
    for (_, shapes) in sets, (A, B, C, D, J) in shapes
        l = _kernel_monomials(A, B, C, D, J)
        l === nothing || (push!(need, l); push!(monos, l[2:5]))
        D >= 0 && push!(monos, (A, B, C, D))
    end
    ml = sort!(collect(monos); by=x -> (sum(x), x), rev=true); mv = Vector{_Monomials{T,W}}(undef, length(ml))
    _parallel(length(ml), ntasks, () -> ElementCache{T}()) do ec, i
        mv[i] = _Monomials{T,W}(_monomials!(ec, ctx, ml[i]...))
    end
    mono = Dict(zip(ml, mv))
    for l in sort!(collect(need)); _kernel_list!(t, mono[l[2:5]].list, l); end
    # missing kernels
    rkeys = [(_bits(b + c), _bits(a + c), _bits(a + b)) for ((a, b, c), _) in sets]
    _make_room!(t, [rk => _rhos(T, e...) for (rk, (e, _)) in zip(rkeys, sets)])
    places = [t.place[rk] for rk in rkeys]
    byplace = Dict{Int,Vector{Int}}(); for (i, p) in enumerate(places); push!(get!(() -> Int[], byplace, p), i); end
    at = sort!(collect(byplace); by=first); todo = Vector{Vector{Tuple{NTuple{7,Int},Tuple{Int,Int,Int,Int,T,T,T}}}}(undef, length(at))
    Threads.@threads for a in eachindex(at)                      # by table, without duplicates
        p, is = at[a]; has = t.has[p]; new = falses(length(has))
        for i in is, (A, B, C, D, J) in sets[i][2]
            l = _kernel_monomials(A, B, C, D, J)
            l === nothing || for n in t.lists[l]; has[n] || (new[n] = true); end
        end
        todo[a] = [((t.powers[n]..., rkeys[is[1]]...), (t.powers[n]..., t.ρ[p]...)) for n in findall(new)]
    end
    _prefetch_tables!(ctx, t, filter!(!isempty, todo), ntasks)
    # the sums: the elements (A, B, C, D) of a block of eight sets, with the sets that need them
    blocks = [Dict{NTuple{4,Int},Vector{NTuple{3,Int}}}() for _ in t.val]; pows = Vector{NTuple{3,Vector{WideVec{digits_of(V)}}}}(undef, length(blocks))
    used = unique!(sort!([(p - 1) >> 3 + 1 for p in places]))
    Threads.@threads for b in used
        top = 0
        for i in eachindex(sets)
            (places[i] - 1) >> 3 + 1 == b || continue
            for (k, (A, B, C, D, J)) in enumerate(sets[i][2])
                push!(get!(() -> NTuple{3,Int}[], blocks[b], (A, B, C, D)), (i, k, J)); top = max(top, A + B + C + max(D, 0) + 1)
            end
        end
        ρ = ntuple(j -> WideVec{digits_of(V)}(join_lanes(ntuple(l -> (p = 8(b - 1) + l; p <= length(t.ρ) ? _towide(W, t.ρ[p][j]) : one(W)).c, Val(8)))), Val(3))
        pows[b] = _invpowers(ρ, top)
    end
    jobs = sort!([(b, x) for b in used for x in blocks[b]]; by=((_, x),) -> (sum(x[1][1:3]) + abs(x[1][4])), rev=true)
    _parallel(length(jobs), ntasks, () -> nothing) do _, n
        b, ((A, B, C, D), users) = jobs[n]; J = maximum(last, users); l = _kernel_monomials(A, B, C, D, J)
        none = mono[ml[1]]; K = t.val[b]; num = l === nothing ? Int32[] : t.lists[l]
        v = _element_sums(ctx, _eight, l === nothing ? none : mono[l[2:5]], D < 0 ? none : mono[(A, B, C, D)], pows[b],
                          (n, _, _, _) -> (@inline; @inbounds g = num[n]; (loadgroup(K[1], g), loadgroup(K[2], g), loadgroup(K[3], g))), A, B, C, D, J)
        for (i, k, Ji) in users
            lane = (places[i] - 1) & 7 + 1
            f(i, k, _scale_sigma(ctx, D, Ji, map(x -> _fromwide(T, x[lane]), v)))
        end
    end
    nothing
end
digits_of(::Type{WideVector{D}}) where {D} = D

"g(memory(), i) for i in 1:n on ntasks tasks, in order as they become free; `memory()` is made once per task."
function _parallel(g::G, n::Int, ntasks::Int, memory::M) where {G,M}
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:ntasks
        Threads.@spawn begin
            m = memory()
            while (i = Threads.atomic_add!(next, 1)) <= n; g(m, i); end
        end
    end
end

"(ρu, ρv, ρw) = (b + c, a + c, a + b)."
function _rhos(::Type{T}, a::Float64, b::Float64, c::Float64) where {T}
    ρ = (T(b) + T(c), T(a) + T(c), T(a) + T(b))
    all(>(0), ρ) || throw(ArgumentError("divergent exponents (a,b,c)=($a,$b,$c)"))
    ρ
end

"""
    prefetch_kernels!(ctx, st, todo, ntasks) -> number of kernels computed

Compute the kernels `todo`, a list of (key, (κ, Nu, Nv, Nw, ρu, ρv, ρw)), with `ntasks` tasks into `st`. Quadrature is batched per table, several
tables side by side.
"""
function prefetch_kernels!(ctx::IntegralContext{T}, st, todo::Vector, ntasks::Int) where {T}
    if ctx.engine isa KernelQuadrature
        groups = Dict{NTuple{3,Float64},Vector{eltype(todo)}}()
        for kv in todo
            push!(get!(() -> eltype(todo)[], groups, (Float64(kv[2][5]), Float64(kv[2][6]), Float64(kv[2][7]))), kv)
        end
        return _prefetch_tables!(ctx, st, collect(values(groups)), ntasks)
    end
    sort!(todo; by=kv -> kv[2][2] + kv[2][3] + kv[2][4], rev=true)
    _kq_tasks(length(todo), 1, ntasks) do _, is
        for i in is
            key, (κ, Nu, Nv, Nw, ρu, ρv, ρw) = todo[i]
            _store_put!(st, key, kernels(ctx.engine, T, κ, Nu, Nv, Nw, ρu, ρv, ρw, ctx.cw, ctx.cu))
        end
    end
    length(todo)
end
"As `prefetch_kernels!`; `gs`: the kernels by (ρu, ρv, ρw)."
function _prefetch_tables!(ctx::IntegralContext, st, gs::Vector, ntasks::Int)
    n = sum(length, gs; init=0)
    ctx.engine isa KernelQuadrature || return n == 0 ? 0 : prefetch_kernels!(ctx, st, reduce(vcat, gs), ntasks)
    sort!(gs; by=length, rev=true)
    # tables side by side; the tasks that find none left help with the last ones
    left = Threads.Atomic{Int}(length(gs)); works = [Ref{Any}(nothing) for _ in 1:ntasks]
    _kq_tasks(length(gs), 1, ntasks) do t, is
        for i in is; _prefetch_table!(ctx, st, gs[i], () -> cld(ntasks, clamp(left[], 1, ntasks)), works[t]); Threads.atomic_sub!(left, 1); end
    end
    n
end
function _prefetch_table!(ctx::IntegralContext, st, g::Vector{KV}, tasks::F, work::Ref{Any}) where {KV,F}
    # The step level depends mostly on the pole order m: try a few kernels per m at level 0 and start the rest at the
    # expected level; kernels not accepted are redone together at a finer level chosen from the error estimate
    sort!(g; by=first)                            # choice of trial kernels independent of thread order (deterministic)
    m = [kv[2][2] + kv[2][3] + kv[2][4] for kv in g]; bym = Dict{Int,Vector{Int}}()      # kernels by their numbers in g
    for i in eachindex(g); push!(get!(() -> Int[], bym, m[i]), i); end
    sample = Int[]; rest = Int[]
    for v in values(bym)
        few = round.(Int, range(1, length(v); length=min(4, length(v))))
        for (i, k) in enumerate(v); push!(i in few ? sample : rest, k); end
    end
    qm = Dict{Int,Int}(); pending = Dict{Int,Vector{Int}}()
    function batch!(its, q)                       # those not accepted wait at their next level
        redo = _kernels_batch!(st, ctx.engine, view(g, its), ctx.cw, tasks(), q, ctx.cu, work); isempty(redo) && return redo
        number = Dict(g[i][1] => i for i in its)
        for (kv, q2) in redo; push!(get!(() -> Int[], pending, q2), number[kv[1]]); end
        redo
    end
    for (kv, q2) in batch!(sample, 0); l = kv[2][2] + kv[2][3] + kv[2][4]; qm[l] = max(get(qm, l, 0), q2); end
    for i in rest; push!(get!(() -> Int[], pending, get(qm, m[i], 0)), i); end
    while !isempty(pending); q = minimum(keys(pending)); batch!(pop!(pending, q), q); end
end

"Expansion of (v+w)^A (u+w)^B (u+v)^C as (power p of u, q of v, r of w, coefficient)."
_expand_perimetric(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int) where {T} =
    get!(ec.perim, (A, B, C)) do   # the task-local dictionary only references the shared table (no copy; no lock after the first access)
        _store_get!(() -> _expand_perimetric(ctx, A, B, C), ctx.perims, (A, B, C))   # shared across tasks
    end
function _expand_perimetric(ctx::IntegralContext{T}, A::Int, B::Int, C::Int) where {T}
    out = Tuple{Int,Int,Int,T}[]
    bn = ctx.binom
    for i in 0:A, k in 0:B, l in 0:C
        push!(out, (k + l, (A - i) + (C - l), i + (B - k), bn[A+1, i+1] * bn[B+1, k+1] * bn[C+1, l+1]))
    end
    out
end

"The element stored under `key` in the task's cache or in the memory shared by all tasks; `nothing` if it has to be computed."
function _known(ec::ElementCache, ctx::IntegralContext, key)
    v = get(ec.elem, key, nothing); v === nothing || return v
    length(ec.elem) > ec.cap && empty!(ec.elem)
    v = _store_get(ctx.elems, key); v === nothing ? nothing : (ec.elem[key] = v)
end

"""
    element!(ec, ctx, A,B,C,D,J, a,b,c) -> T

Element integral (powers include the volume element); the result is memoized in the task-local `ec`.
"""
function element!(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, D::Int, J::Int,
                  a::Float64, b::Float64, c::Float64) where {T}
    ctx.split && return element_split!(ec, ctx, A, B, C, D, 0, J, a, b, c)
    key = (A, B, C, D, J, _bits(a), _bits(b), _bits(c))
    v = _known(ec, ctx, key); v === nothing || return v
    v = _scale_sigma(ctx, D, J, _element_tilde(ec, ctx, A, B, C, D, J, a, b, c))[J+1]
    ec.elem[key] = _store_put!(ctx.elems, key, v)
end

"""
    elements_upto!(ec, ctx, A,B,C,D, Jmax, a,b,c) -> (v₀, v₁, v₂)

Elements J = 0..Jmax of the same (A,B,C,D; a,b,c) together (entries J > Jmax are 0). The monomial sums S₀, S₁, S₂ and the
kernel lookups are shared across J (bit-identical to `element!`: same summation order and the same formula per J). The
memory (`ec.elem`, `ctx.elems`) is not consulted; all J ≤ Jmax are stored. Not for `split` contexts.
"""
function elements_upto!(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, D::Int, Jmax::Int,
                        a::Float64, b::Float64, c::Float64) where {T}
    ctx.split && throw(ArgumentError("use element_split! in split contexts"))
    v = _scale_sigma(ctx, D, Jmax, _element_tilde(ec, ctx, A, B, C, D, Jmax, a, b, c))
    for J in 0:Jmax
        key = (A, B, C, D, J, _bits(a), _bits(b), _bits(c))
        length(ec.elem) > ec.cap && empty!(ec.elem)
        ec.elem[key] = _store_put!(ctx.elems, key, v[J+1])
    end
    v
end
# ⟨σ^D (ln σ)^J⟩ = λ^D Σ_k C(J,k) (ln λ)^{J−k} ⟨σ̃^D (ln σ̃)^k⟩ for J ≤ Jmax
function _scale_sigma(ctx::IntegralContext{T}, D::Int, Jmax::Int, t::NTuple{3,T}) where {T}
    isone(ctx.λ) && return t
    sc = D >= 0 ? ctx.λ^D : inv(ctx.λ^(-D))
    ntuple(3) do J1
        J = J1 - 1
        J > Jmax && return zero(T)
        acc = zero(T)
        for k in 0:J
            acc += T(binomial(J, k)) * ctx.lnλ^(J - k) * t[k+1]
        end
        sc * acc
    end
end

"⟨σ̃^D (ln σ̃)^J⟩ for J = 0..Jmax."
function _element_tilde(ec::ElementCache{T}, ctx::IntegralContext{T}, A, B, C, D, Jmax,
                        a::Float64, b::Float64, c::Float64) where {T}
    ρ = _rhos(T, a, b, c); W = eltype(_kq_vector(T))
    rkey = (_bits(b + c), _bits(a + c), _bits(a + b)); l = _kernel_monomials(A, B, C, D, Jmax)
    mk, ms = (x -> _Monomials{T,W}(x === nothing ? Tuple{Int,Int,Int,T}[] : _monomials!(ec, ctx, x...))).((l === nothing ? nothing : l[2:5], D < 0 ? nothing : (A, B, C, D)))
    v = _element_sums(ctx, identity, mk, ms, _invpowers(map(x -> _towide(W, x), ρ), A + B + C + max(D, 0) + 1),
                      (_, P, Q, R) -> map(x -> _towide(W, x), _kernels_cached!(ec, ctx, l[1], P + 1, Q + 1, R + 1, ρ..., rkey)), A, B, C, D, Jmax)
    map(x -> _fromwide(T, x), v)
end
# The sums are done with the digits of the kernel sums, for one element (`lift` = identity) or for eight exponent sets (`_eight`).
@inline _eight(x) = WideVec(x)            # (a type itself as an argument is not specialized on)
struct _Monomials{T,W<:WideFloat}
    list::Vector{Tuple{Int,Int,Int,T}}      # as from `_monomials!`
    c::Vector{W}                            # its coefficients
end
_Monomials{T,W}(l::Vector) where {T,W} = _Monomials{T,W}(l, W[_towide(W, x[4]) for x in l])
# From the monomials `mk` of the kernels, those of ⟨σ̃^D⟩ (D ≥ 0), the powers of 1/ρ, and kern(n, P, Q, R) for monomial n of mk
function _element_sums(ctx::IntegralContext{T}, lift::L, mk::_Monomials{T,W}, ms::_Monomials{T,W}, pows, kern::F, A, B, C, D, Jmax) where {T,W,L,F}
    (A >= 0 && B >= 0 && C >= 0) || throw(ArgumentError("negative powers ($A,$B,$C)"))
    0 <= Jmax <= 2 || throw(ArgumentError("J=$Jmax"))
    k(x::T) = lift(_towide(W, x)); S0 = S1 = S2 = z = lift(zero(W))
    if D < 0
        R = -D
        R < A + B + C + 3 || throw(ArgumentError("not integrable: R=$R, min(p+q+r)=$(A + B + C)"))
        @inbounds for n in eachindex(mk.c)
            p, q, r, _ = mk.list[n]; w = lift(mk.c[n]); K = kern(n, p, q, r)
            S0 += w * K[1]
            Jmax >= 1 && (S1 += w * K[2])
            Jmax == 2 && (S2 += w * K[3])
        end
        iG = k(ctx.invΓ[R]); ψ = k(ctx.ψ[R])
        return (2 * iG * S0, Jmax >= 1 ? -2 * iG * (S1 - ψ * S0) : z,
                Jmax == 2 ? 2 * iG * (S2 - 2 * ψ * S1 + (ψ * ψ - k(ctx.ψ1[R])) * S0) : z)
    end
    # D ≥ 0:  ⟨σ̃^D ln σ̃⟩ = −K₁ − γ S_D,   ⟨σ̃^D ln²σ̃⟩ = K₂ + 2γK₁ + (γ² − π²/6) S_D
    #   K_j = Σ ... ∫ (ln t)^j N_{D+1}(t) dt (N_m(t) = ⟨σ̃^m e^{−tσ̃}⟩ expanded in monomials)
    #   S_D = ⟨σ̃^D⟩/2 = Σ c_PQR P!Q!R! ρu^{−P−1} ρv^{−Q−1} ρw^{−R−1}
    iu, iv, iw = pows
    @inbounds for n in eachindex(ms.c)
        P, Q, R, _ = ms.list[n]
        S0 += lift(ms.c[n]) * iu[P+2] * iv[Q+2] * iw[R+2]
    end
    Jmax == 0 && return (2 * S0, z, z)
    @inbounds for n in eachindex(mk.c)
        P, Q, R, _ = mk.list[n]; w = lift(mk.c[n]); K = kern(n, P, Q, R)
        S1 += w * K[2]
        Jmax == 2 && (S2 += w * K[3])
    end
    γ = k(ctx.γE)
    (2 * S0, -2 * (S1 + γ * S0), Jmax == 2 ? 2 * (S2 + 2 * γ * S1 + (γ * γ - k(ctx.π2o6)) * S0) : z)
end
"Powers of 1/ρ (entry k+1 is ρ^{−k}) up to n."
_invpowers(ρ::NTuple{3,X}, n::Int) where {X} = map(ρ) do r
    x = inv(r); v = Vector{X}(undef, n + 1); v[1] = one(x)
    for k in 1:n; v[k+1] = v[k] * x; end
    v
end

# Element integrals with σ̃ = u + v + c_w w.
#
# (v+w)^A (u+w)^B (u+v)^C σ̃^m is expanded into monomials u^P v^Q w^R (integer coefficients times powers of c_w, exact in
# Int128) and equal monomials are combined before integrating. ∫ u^P v^Q w^R e^{−ρ·} = P!Q!R!/(ρu^{P+1} ρv^{Q+1} ρw^{R+1}), so
#     ⟨σ̃^m⟩ = 2 Σ c_PQR P!Q!R! ρu^{−P−1} ρv^{−Q−1} ρw^{−R−1}, and the kernel sum is Σ c_PQR P!Q!R! K(κ; P+1, Q+1, R+1).
# There are at most (A+B+C+m+1)(A+B+C+m+2)/2 monomials, far fewer than the (A+1)(B+1)(C+1)·(m+1)(m+2)/2 expansion terms.

"""
Integer coefficients of (v+w)^A (u+w)^B (u+v)^C σ̃^m: (P, Q, R) → coefficient per power l of c_w (entry l+1), exact.
Checked Int128 arithmetic (OverflowError on overflow), redone in BigInt if it overflows. The coefficients sum to
2^{A+B+C}·3^m, so Int128 is exceeded when A+B+C + 1.585m > 127.
"""
function _monomials_int(A::Int, B::Int, C::Int, m::Int)
    try
        _monomials_int(Int128, A, B, C, m)
    catch e
        e isa OverflowError || rethrow()
        _monomials_int(BigInt, A, B, C, m)
    end
end

function _monomials_int(::Type{I}, A::Int, B::Int, C::Int, m::Int) where {I<:Integer}
    mul(x, y) = I === BigInt ? x * y : Base.checked_mul(x, y)
    add(x, y) = I === BigInt ? x + y : Base.checked_add(x, y)
    # binomials from a Pascal triangle (checked sums, so overflow raises OverflowError); binomial(::Int128, ::Int128) builds
    # BigInts internally and is slow
    nmax = max(A, B, C, m)
    pas = [zeros(I, n + 1) for n in 0:nmax]
    for n in 0:nmax
        pas[n+1][1] = I(1); pas[n+1][n+1] = I(1)
        for k in 1:n-1; pas[n+1][k+1] = add(pas[n][k], pas[n][k+1]); end
    end
    bin(n, k) = @inbounds pas[n+1][k+1]
    base = Dict{NTuple{3,Int},I}()
    for i in 0:A, k in 0:B, l in 0:C
        key = (k + l, (A - i) + (C - l), i + (B - k))
        base[key] = add(get(base, key, I(0)), mul(mul(bin(A, i), bin(B, k)), bin(C, l)))
    end
    # σ̃^m = Σ m!/(i!k!l!) u^i v^k (c_w w)^l, accumulated as integers per power of c_w
    acc = Dict{NTuple{3,Int},Vector{I}}()
    for ((p, q, r), c) in base, i in 0:m, k in 0:m-i
        l = m - i - k
        v = get!(() -> zeros(I, m + 1), acc, (p + i, q + k, r + l))
        v[l+1] = add(v[l+1], mul(c, mul(bin(m, i), bin(m - i, k))))
    end
    acc
end

"""
List of monomials (P, Q, R, c_PQR·P!Q!R!) of (v+w)^A (u+w)^B (u+v)^C σ̃^m, shared across tasks (`ctx.monos`) with the task-local `ec.mono` in front.
"""
_monomials!(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, m::Int) where {T} =
    get!(ec.mono, (A, B, C, m)) do
        _store_get!(ctx.monos, (A, B, C, m)) do
            isone(ctx.cu) || return _monomials_cu(ctx, A, B, C, m)
            acc = _monomials_int(A, B, C, m)
            out = Tuple{Int,Int,Int,T}[]
            for (P, Q, R) in sort!(collect(keys(acc)))
                v = acc[(P, Q, R)]
                c = zero(T); cwl = one(T)
                for l in 0:m
                    iszero(v[l+1]) || (c += T(v[l+1]) * cwl)
                    cwl *= ctx.cw
                end
                push!(out, (P, Q, R, c * ctx.fact[P+1] * ctx.fact[Q+1] * ctx.fact[R+1]))
            end
            out
        end
    end

# monomials for w₂ ≠ 1 (c_u ≠ 1): σ̃^m = Σ m!/(i!k!l!) (c_u u)^i v^k (c_w w)^l, integer coefficients per (power i of c_u, power l of c_w) in BigInt.
function _monomials_cu(ctx::IntegralContext{T}, A::Int, B::Int, C::Int, m::Int) where {T}
    bin(n, k) = binomial(BigInt(n), BigInt(k))
    base = Dict{NTuple{3,Int},BigInt}()
    for i in 0:A, k in 0:B, l in 0:C
        key = (k + l, (A - i) + (C - l), i + (B - k))
        base[key] = get(base, key, BigInt(0)) + bin(A, i) * bin(B, k) * bin(C, l)
    end
    acc = Dict{NTuple{3,Int},Dict{NTuple{2,Int},BigInt}}()
    for ((p, q, r), c) in base, i in 0:m, k in 0:m-i
        l = m - i - k
        d = get!(() -> Dict{NTuple{2,Int},BigInt}(), acc, (p + i, q + k, r + l))
        d[(i, l)] = get(d, (i, l), BigInt(0)) + c * bin(m, i) * bin(m - i, k)
    end
    pu = [ctx.cu^i for i in 0:m]; pw = [ctx.cw^l for l in 0:m]
    out = Tuple{Int,Int,Int,T}[]
    for (P, Q, R) in sort!(collect(keys(acc)))
        c = zero(T)
        for ((i, l), v) in sort!(collect(acc[(P, Q, R)]))
            iszero(v) || (c += T(v) * pu[i+1] * pw[l+1])
        end
        push!(out, (P, Q, R, c * ctx.fact[P+1] * ctx.fact[Q+1] * ctx.fact[R+1]))
    end
    out
end

# =============================================================================
# split: r₁^A r₂^B r₁₂^C s^D σ^{−R} (ln σ)^J,  s = r₁+r₂,  σ = s + βσ r₁₂
# =============================================================================
#
# In perimetric coordinates with w' = 2w: s = u+v+w', σ = s φ(x), exponent = s ε(x), with (u,v,w') = s(x₁,x₂,x),
# φ(x) = 1 + βσ(1−x). With x₁ = (1−x)y, x₂ = (1−x)(1−y) the exponent coefficient is
#     ε(x,y) = (1−x)[(b+c) y + (a+c)(1−y)] + (a+b) x/2
# (r₁ = v+w, r₂ = u+w, r₁₂ = u+v). With the radial integral in closed form, each term u^p v^q w^r gives
#     2^{−r} ∫₀¹ dx x^r (1−x)^{p+q+1} φ^{−R} ∫₀¹ dy y^p (1−y)^q Σ_k C(J,k) (ln φ)^{J−k} N! ε^{−N−1} L_k(ε),
#     N = p+q+r+D−R+2,  L₀ = 1,  L₁ = ψ(N+1) − ln ε,  L₂ = L₁² + ψ₁(N+1).
# For a = b, ε does not depend on y and the y integral is p!q!/(p+q+1)!. For a ≠ b, y is integrated by Gauss–Legendre too
# (ε is linear and positive in y, its zero outside the interval) on a separate (x, y) grid of nab nodes (default 80); the cost
# grows with the square of the node count. The accuracy is set by the exponent ratio κ = (b+c)/(a+c), so the grid is chosen
# by it (_abgrid: 80 for ratio ≤ 4, 128 for ≤ 10, 37√κ nodes above for 1e-63). The x integral is Gauss–Legendre on [0,1]
# (the logarithmic singularity of φ at x = 1 + 1/βσ is outside).

"""
    element_split!(ec, ctx, A,B,C,D,R,J, a,b,c) -> T

Split element integral (powers include the volume element). a ≠ b needs a two-dimensional (x, y) quadrature and costs more than a = b.
"""
function element_split!(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, D::Int,
                        R::Int, J::Int, a::Float64, b::Float64, c::Float64) where {T}
    key = (A, B, C, D, J + 4R, _bits(a), _bits(b), _bits(c))
    v = _known(ec, ctx, key); v === nothing || return v
    (A >= 0 && B >= 0 && C >= 0) || throw(ArgumentError("negative powers ($A,$B,$C)"))
    (0 <= J <= 2 && 0 <= R <= 2) || throw(ArgumentError("(J,R)=($J,$R)"))
    (a > 0 && b > 0 && a + c > 0 && b + c > 0) || throw(ArgumentError("divergent exponents (a,b,c)=($a,$b,$c)"))
    a == b || return (ec.elem[key] = _store_put!(ctx.elems, key, _element_split_ab(ec, ctx, A, B, C, D, R, J, a, b, c)))
    iszero(c) && _STU_PATH[] && return (ec.elem[key] = _store_put!(ctx.elems, key, _element_split_stu(ec, ctx, A, B, C, D, R, J, a)))
    ta = T(a); tc = T(c)
    acc = zero(T)
    # c = 0 (He type): ln a and G_N = N!/a^{N+1} do not depend on the term, so log is taken once and G follows the recurrence
    # G_N = G_{N−1}·N/a (instead of log and exp per term of the perimetric expansion).
    lnε = iszero(c) ? log(ta) : zero(T); ia = iszero(c) ? inv(ta) : zero(T); Gs = T[]
    for (p, q, r, cf) in _expand_perimetric(ec, ctx, A, B, C)
        N = p + q + r + D - R + 2
        N >= 0 || throw(ArgumentError("not integrable: N=$N (A,B,C,D,R=$A,$B,$C,$D,$R)"))
        P = p + q + 1
        pref = ldexp(cf * ctx.fact[p+1] * ctx.fact[q+1] / ctx.fact[P+1], -r)
        if iszero(c)
            # ε = a is constant: angular part Ω(r,P,R,i) = ∫ x^r (1−x)^P φ^{−R} (ln φ)^i
            while length(Gs) <= N
                k = length(Gs); push!(Gs, k == 0 ? ia : Gs[end] * k * ia)
            end
            G = Gs[N+1]
            L1 = ctx.ψ[N+1] - lnε
            s = _ang!(ec, ctx, r, P, R, J)
            J >= 1 && (s += J * L1 * _ang!(ec, ctx, r, P, R, J - 1))
            J == 2 && (s += (L1 * L1 + ctx.ψ1[N+1]) * _ang!(ec, ctx, r, P, R, 0))
            acc += pref * G * s
        else
            acc += pref * _ang_eps!(ec, ctx, r, P, R, J, N, ta, tc, a, c)
        end
    end
    ec.elem[key] = _store_put!(ctx.elems, key, acc)
end

"Use the (s,t,u) path for a = b, c = 0 elements (default true); false uses the perimetric expansion (for checks)."
const _STU_PATH = Ref(true)

# a = b, c = 0 (He type, e^{−a s}): in (s,t,u) coordinates (s = r₁+r₂, t = r₁−r₂, u = r₁₂, dr₁dr₂dr₁₂ = ds dt du / 2,
# 0 ≤ |t| ≤ u ≤ s), with r₁^A r₂^B = 2^{−A−B} Σ_k c_k s^{A+B−k} t^k, ∫_{−u}^{u} t^k dt = 2u^{k+1}/(k+1) (even k), u = s y,
# σ = s φ(y), φ = 1 + βσ y, the element is 2^{−A−B} N!/a^{N+1} [S_J + J L₁ S_{J−1} + (for J = 2) (L₁² + ψ₁(N+1)) S₀],
# N = A+B+C+D+2−R, L₁ = ψ(N+1) − ln a, with
#   S_i(A,B,C,R) = Σ_{k even} c_k/(k+1) Ω(C+k+1, R, i), Ω(m,R,i) = ∫₀¹ y^m φ^{−R} (ln φ)^i dy.
# S_i is positive, but the c_k alternate in sign and the sum cancels (several digits lost for A = B = 20 at 256 bits), so S_i
# is computed at working precision + 64 bits and rounded. S_i does not depend on D, J, a and is tabulated: an element is one to
# three table lookups and a few multiplications (instead of (A+1)(B+1)(C+1) perimetric terms).
function _element_split_stu(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, D::Int, R::Int, J::Int, a::Float64) where {T}
    N = A + B + C + D + 2 - R
    N >= 0 || throw(ArgumentError("not integrable: N=$N (A,B,C,D,R=$A,$B,$C,$D,$R)"))
    length(ec.stuS) > ec.cap && empty!(ec.stuS)
    Si(i) = get!(() -> _stu_S(ec, ctx, A, B, C, R, i), ec.stuS, (A, B, C, R, i))
    ta = T(a); lnε = log(ta)
    G = ldexp(exp(ctx.lnfact[N+1] - (N + 1) * lnε), -(A + B))
    L1 = ctx.ψ[N+1] - lnε
    s = Si(J)
    J >= 1 && (s += J * L1 * Si(J - 1))
    J == 2 && (s += (L1 * L1 + ctx.ψ1[N+1]) * Si(0))
    G * s
end

function _stu_S(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, R::Int, i::Int) where {T}
    wb = _workbits(T)
    hb = wb + 64
    v = setprecision(BigFloat, hb) do
        y, w, φ, lnφ = get!(ec.stuleg, hb) do
            βb = BigFloat(_tobig(ctx.βs))
            xs, ws = gauss_legendre01(BigFloat, length(ctx.xleg))
            (xs, ws, [1 + βb * x for x in xs], [log(1 + βb * x) for x in xs])
        end
        ck = get!(ec.stuc, (A, B)) do
            [BigFloat(sum(binomial(big(A), k - j) * binomial(big(B), j) * (isodd(j) ? -1 : 1) for j in max(0, k - A):min(k, B))) / (k + 1)
             for k in 0:2:(A + B)]
        end
        acc = BigFloat(0)
        for (q, c) in enumerate(ck)
            iszero(c) && continue
            m = C + 2(q - 1) + 1
            Ω = get!(ec.stuΩ, (m, R, i)) do
                t = BigFloat(0)
                for n in eachindex(y)
                    f = w[n] * y[n]^m
                    R > 0 && (f /= φ[n]^R)
                    i > 0 && (f *= lnφ[n]^i)
                    t += f
                end
                t
            end
            acc += c * Ω
        end
        acc
    end
    T === BigFloat ? BigFloat(v, RoundNearest; precision=wb) : T(v)
end

function _element_split_ab(ec::ElementCache{T}, ctx::IntegralContext{T}, A::Int, B::Int, C::Int, D::Int,
                           R::Int, J::Int, a::Float64, b::Float64, c::Float64) where {T}
    g = _abgrid(ctx, a, b, c)
    acc = zero(T)
    terms = Dict{NTuple{3,Int},T}()                 # combine equal (p,q,r) terms before integrating
    for (p, q, r, cf) in _expand_perimetric(ec, ctx, A, B, C)
        terms[(p, q, r)] = get(terms, (p, q, r), zero(T)) + cf
    end
    length(ec.term) > ec.cap && empty!(ec.term)    # per-task memo
    for ((p, q, r), cf) in terms
        N = p + q + r + D - R + 2
        N >= 0 || throw(ArgumentError("not integrable: N=$N (A,B,C,D,R=$A,$B,$C,$D,$R)"))
        s = get!(ec.term, (p, q, r, N, R, J, _bits(a), _bits(b), _bits(c))) do   # shared across elements
            P = p + q + 1
            Y = _angy!(ec, g, ctx, p, q, N, a, b, c)
            W0 = _wvec!(ec, g, r, P, R, 0)
            if J == 0
                _dot(W0, Y[1])
            elseif J == 1
                _dot(_wvec!(ec, g, r, P, R, 1), Y[1]) + _dot(W0, Y[2])
            else
                _dot(_wvec!(ec, g, r, P, R, 2), Y[1]) + 2 * _dot(_wvec!(ec, g, r, P, R, 1), Y[2]) + _dot(W0, Y[3])
            end
        end
        acc += cf * s / T(2)^r
    end
    acc
end

# The y integral ∫₀¹ y^p (1−y)^q ε^{−ν} (ψ − ln ε)^k dy (ε = E₀ + E₁ y > 0, ν = N+1) becomes, by the projective substitution
#     t = F y / (E₀ + E₁ y),  F = E₀ + E₁,  D(t) = F − E₁ t
# E₀^{p+1−ν} F^{q+1−ν} ∫₀¹ t^p (1−t)^q D^m (ψ − ln E₀ − ln F + ln D)^k dt (m = ν − p − q − 2).
# The pole of order ν of ε^{−ν} turns into D^m (m = r + D − R + 1, a small integer), a polynomial for k = 0 and m ≥ 0. The
# remaining singularity is the zero t = F/E₁ of D (outside the interval, at a distance of order (a+c)/(b−a)), closer for larger exponent ratios.
"Weights w x^r (1−x)^P φ^{−R} (ln φ)^e at the x nodes (powers are not recomputed per term)."
_wvec!(ec::ElementCache{T}, g::ABGrid{T}, r::Int, P::Int, R::Int, e::Int) where {T} =
    get!(ec.wvec, (r, P, R, e, g.n)) do
        [g.w[i] * g.x[i]^r * (1 - g.x[i])^P / g.φ[i]^R * g.lnφ[i]^e for i in eachindex(g.x)]
    end

_make_abgrid(::Type{T}, m::Int, βb) where {T} = let (xa, wa) = gauss_legendre01(T, m)
    ABGrid{T}(m, xa, wa, [T(_big(() -> 1 + βb * (1 - _tobig(x)))) for x in xa],
              [T(_big(() -> log(1 + βb * (1 - _tobig(x))))) for x in xa])
end

"""
Node count from the exponent ratio κ (`_split_kappa`: largest ÷ smallest corner value a+c, b+c, (a+b)/2 of ε(x,y)) for the
default nab = 80: 80 for κ ≤ 4, 128 for κ ≤ 10, otherwise 37√κ rounded up to a multiple of 16 (κ = 64: 304, 256: 592,
800: 1056). Compared with the σ path, the relative error has about 2 n/√κ − 10 digits (κ = 10–800, n = 192–768), so 37√κ
reaches 1e-63. The cost grows with the square of the node count; changing nab scales all counts by nab/80.
"""
# Ratios of the corner values of ε(x,y) = (1−x)[(b+c) y + (a+c)(1−y)] + (a+b) x/2 (linear in x and y, so extremes are at
# corners). The y direction ((b+c)/(a+c)) is reduced to a polynomial by the projective substitution, but the x direction
# (a+c, b+c at x = 0 and (a+b)/2 at x = 1) is integrated by Gauss–Legendre, so both ratios set the node count (the y ratio
# alone was not enough for γ < 0 with small α+γ). The a = b path (`_ang_eps!`) has the two corners a+c and a.
_split_kappa(a::Float64, b::Float64, c::Float64) = (e = (a + c, b + c, (a + b) / 2); maximum(e) / minimum(e))
# ratio in y (x fixed, ends in y, largest at x = 0) and ratio in x (y fixed, ends in x)
_kappa_y(a::Float64, b::Float64, c::Float64) = max(a + c, b + c) / min(a + c, b + c)
_kappa_x(a::Float64, b::Float64, c::Float64) = (h = (a + b) / 2; max(max(h, a + c) / min(h, a + c), max(h, b + c) / min(h, b + c)))

"""
Node count of the (x,y) grid for the y ratio κy, x ratio κx and working precision `digits` (`_abgrid` rule).
y: digits ≈ 1.74 n/√κy − 10; x: digits ≈ 1.50–1.62 n/√κx − 10 (estimated with 1.45). For c = 0, κx < 2 and x does not matter.
"""
function _split_nodes(κy::Float64, κx::Float64, nab::Int, digits::Float64)
    n = κy <= 4 ? nab : κy <= 10 ? round(Int, 1.6nab) :
        max(round(Int, 1.6nab), 16 * ceil(Int, nab / 80 * 37 * sqrt(κy) / 16))
    # nodes reaching the working precision: 37√κ above was measured at Float64x4 (63 digits); at 384 bits digits ≈ 1.74–2.0 n/√κ − 10.
    # The smaller 1.74 gives the lower bound on n for working precision + 10 digits.
    n = max(n, 16 * ceil(Int, (digits + 10) * sqrt(κy) / 1.74 / 16))
    max(n, 16 * ceil(Int, (digits + 10) * sqrt(κx) / 1.45 / 16))
end
_split_nodes(a::Float64, b::Float64, c::Float64, nab::Int, digits::Float64) =
    a == b ? _split_nodes(1.0, max(a + c, a) / min(a + c, a), nab, digits) : _split_nodes(_kappa_y(a, b, c), _kappa_x(a, b, c), nab, digits)

function _abgrid(ctx::IntegralContext{T}, a::Float64, b::Float64, c::Float64) where {T}
    _abgrid_n(ctx, _split_nodes(a, b, c, ctx.nab, -log10(Float64(eps(T)))), _split_kappa(a, b, c))
end

function _abgrid_n(ctx::IntegralContext{T}, n::Int, κ::Float64) where {T}
    g = lock(() -> get(ctx.abgrids, n, nothing), ctx.ablock)
    g === nothing || return g
    n > 1024 && @warn "split exponent ratio $(round(κ; digits=1)): grid of $(n) nodes ($(n)×$(n) for a ≠ b; expensive; accuracy from 37√κ nodes for 1e-63)" maxlog = 1
    g = _make_abgrid(T, n, _big(() -> BigFloat(ctx.βs)))   # built outside the lock (expensive); concurrent builds give the same content
    lock(() -> get!(ctx.abgrids, n, g), ctx.ablock)
end

function _dot(u::Vector{T}, v::Vector{T}) where {T}
    s = zero(T)
    @inbounds for i in eachindex(u)
        s += u[i] * v[i]
    end
    s
end

"E₀, F at the x nodes and D, ln D on the (x, t) grid (once per exponent set)."
function _epsgrid!(ec::ElementCache{T}, g::ABGrid{T}, ctx::IntegralContext{T}, a::Float64, b::Float64, c::Float64) where {T}
    _store_get!(ctx.epsgs, (_bits(a), _bits(b), _bits(c))) do
        ta, tb, tc = T(a), T(b), T(c)
        n = g.n
        lnE0 = Vector{T}(undef, n); lnF = Vector{T}(undef, n)
        Dm = Matrix{T}(undef, n, n); lnD = Matrix{T}(undef, n, n)
        for i in 1:n
            x = g.x[i]
            E0 = (1 - x) * (ta + tc) + (ta + tb) * x / 2
            E1 = (1 - x) * (tb - ta)
            F = E0 + E1
            lnE0[i] = log(E0); lnF[i] = log(F)
            for j in 1:n
                D = F - E1 * g.x[j]
                Dm[i, j] = D; lnD[i, j] = log(D)
            end
        end
        (lnE0, lnF, Dm, lnD)
    end
end

"Y_k(x) = ∫ dy y^p (1−y)^q N! ε^{−N−1} L_k(ε) at the x nodes (k = 0,1,2 together)."
function _angy!(ec::ElementCache{T}, g::ABGrid{T}, ctx::IntegralContext{T}, p::Int, q::Int, N::Int,
                a::Float64, b::Float64, c::Float64) where {T}
    _store_get!(ctx.angys, (p, q, N, _bits(a), _bits(b), _bits(c))) do
        lnE0, lnF, _, lnD = _epsgrid!(ec, g, ctx, a, b, c)
        n = g.n
        ν = N + 1; m = ν - p - q - 2
        G = _dpow!(ec, g, ctx, a, b, c, m)
        wt = get!(() -> [g.w[j] * g.x[j]^p * (1 - g.x[j])^q for j in 1:n], ec.wty, (p, q, n))
        # Σ_j wt D^m (ln D)^k for k = 0,1,2, recombined as a polynomial in L₁ = c₀ + ln D (column major, i innermost)
        S0 = zeros(T, n); S1 = zeros(T, n); S2 = zeros(T, n)
        @inbounds for j in 1:n
            w = wt[j]
            for i in 1:n
                f = w * G[i, j]; l = lnD[i, j]; fl = f * l
                S0[i] += f; S1[i] += fl; S2[i] += fl * l
            end
        end
        ψ = ctx.ψ[N+1]; ψ1 = ctx.ψ1[N+1]; lnf = ctx.lnfact[N+1]
        Y0 = Vector{T}(undef, n); Y1 = Vector{T}(undef, n); Y2 = Vector{T}(undef, n)
        @inbounds for i in 1:n
            c0 = ψ - lnE0[i] - lnF[i]
            pre = exp(lnf + (p + 1 - ν) * lnE0[i] + (q + 1 - ν) * lnF[i])
            Y0[i] = pre * S0[i]
            Y1[i] = pre * (c0 * S0[i] + S1[i])
            Y2[i] = pre * ((c0 * c0 + ψ1) * S0[i] + 2 * c0 * S1[i] + S2[i])
        end
        (Y0, Y1, Y2)
    end
end

"D^m on the (x, t) grid (once per exponent set and m)."
_dpow!(ec::ElementCache{T}, g::ABGrid{T}, ctx::IntegralContext{T}, a::Float64, b::Float64, c::Float64, m::Int) where {T} =
    _store_get!(ctx.dpows, (m, _bits(a), _bits(b), _bits(c))) do
        D = _epsgrid!(ec, g, ctx, a, b, c)[3]
        m >= 0 ? D .^ m : inv.(D) .^ (-m)
    end

function _ang!(ec::ElementCache{T}, ctx::IntegralContext{T}, r::Int, P::Int, R::Int, i::Int) where {T}
    key = (r, P, R, i, -1, 0, 0, 0)
    v = get(ec.ang, key, nothing)
    v === nothing || return v
    s = zero(T)
    @inbounds for n in eachindex(ctx.xleg)
        x = ctx.xleg[n]
        f = ctx.wleg[n] * x^r * (1 - x)^P
        R > 0 && (f /= ctx.φleg[n]^R)
        i > 0 && (f *= ctx.lnφleg[n]^i)
        s += f
    end
    ec.ang[key] = s
end

function _ang_eps!(ec::ElementCache{T}, ctx::IntegralContext{T}, r::Int, P::Int, R::Int, J::Int, N::Int,
                   ta::T, tc::T, a::Float64, c::Float64) where {T}
    key = (r, P, R, J, N, 1, _bits(a), _bits(c))
    v = get(ec.ang, key, nothing)
    v === nothing || return v
    # x nodes: if the corner ratio κ = max(a+c, a)/min(a+c, a) of ε = a + c(1−x) needs more than the default nleg, use the a ≠ b grid rule
    nx = _split_nodes(a, a, c, ctx.nab, -log10(Float64(eps(T))))
    g = nx <= length(ctx.xleg) ? nothing : _abgrid_n(ctx, nx, max(a + c, a) / min(a + c, a))
    xs, ws, φs, lnφs = g === nothing ? (ctx.xleg, ctx.wleg, ctx.φleg, ctx.lnφleg) : (g.x, g.w, g.φ, g.lnφ)
    s = zero(T); ψ = ctx.ψ[N+1]; ψ1 = ctx.ψ1[N+1]
    @inbounds for n in eachindex(xs)
        x = xs[n]
        ε = ta + tc * (1 - x); lnε = log(ε)
        f = ws[n] * x^r * (1 - x)^P * exp(ctx.lnfact[N+1] - (N + 1) * lnε)
        R > 0 && (f /= φs[n]^R)
        L1 = ψ - lnε; lφ = lnφs[n]
        g = J == 0 ? one(T) : J == 1 ? lφ + L1 : lφ * lφ + 2 * L1 * lφ + L1 * L1 + ψ1
        s += f * g
    end
    ec.ang[key] = s
end

include("gaussr.jl")          # element integrals with the r₁₂ Gaussian


end # module Integrals
