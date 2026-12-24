# Element integrals with the r₁₂ Gaussian e^{−η r₁₂²} (included inside Integrals).
#
#   I(A,B,C,D; a,c,η) = ∫ r₁^A r₂^B r₁₂^C s^D e^{−a(r₁ + r₂) − c r₁₂ − η r₁₂²} dr₁ dr₂ dr₁₂,   s = r₁ + r₂
#
# The K_{l,m,n} integrals of Hijikata–Nakashima–Nakatsuji, JCP 130, 024102 (2009), App. A, extended to the negative powers
# of s that the FC generation needs (from g = r₁r₂/s + r₁₂). a is common to r₁ and r₂ (α = β), no logarithm, σ = s.
# With s = r₁ + r₂, t = r₁ − r₂ (dr₁dr₂ = ds dt/2, |t| ≤ R ≤ s, R = r₁₂) the t integral is polynomial:
#   I = 2^{−A−B−1} Σ_{i,k} C(A,i) C(B,k) (−1)^k [m even] 2/(m+1) Q(C+m+1, D+A+B−m),   m = i + k
#   Q(p, q) = ∫₀^∞ R^p e^{−cR−ηR²} G_q(R) dR,   G_q(R) = ∫_R^∞ s^q e^{−as} ds
# G_q goes upward for q ≥ 0, G_q = (R^q e^{−aR} + q G_{q−1})/a, and for q < 0 downward from G_{−1} = E₁(aR) (MPFR eint),
# G_q = (R^{q+1} e^{−aR} − a G_{q+1})/(−q−1), with extra digits against the cancellation at large aR.
# The R integral uses the half-line DE rule (R = exp(τ − e^{−τ})), halving the step until the whole table is stable at
# the working precision. One table per (a, c, η) covers a range of p, q; η = 0 (c > 0) also works and checks `element!`.

"Table of Q(p, q) for one (a, c, η): Q[p − pmin + 1, q − qmin + 1]."
struct GaussTable{T}
    pmin::Int
    pmax::Int
    qmin::Int
    qmax::Int
    Q::Matrix{T}
    h::Float64        # converged step (diagnostic)
end

# E₁(x) = −Ei(−x)
_E1(x::BigFloat) = (r = BigFloat(); ccall((:mpfr_eint, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Int32), r, -x,
                                          Base.MPFR.ROUNDING_MODE[]); -r)

# Nodes lo, lo + h, … ≤ hi, exactly equally spaced. A Float64 range may round one node by an ulp, which leaves an error ∝ h.
_nodes(lo::Float64, h::Float64, hi::Float64) = (BigFloat(lo) + k * BigFloat(h) for k in 0:floor(Int, (hi - lo) / h))

# add the contribution of one node to Q (w = DE weight × step)
function _gauss_node!(Q::Matrix{BigFloat}, R::BigFloat, w::BigFloat, a::BigFloat, c::BigFloat, η::BigFloat,
                      pmin::Int, pmax::Int, qmin::Int, qmax::Int, G::Vector{BigFloat}, Pw::Vector{BigFloat})
    ea = exp(-a * R)
    # G_q, q = qmin..qmax
    o = 1 - qmin                       # G[q + o]
    if qmax >= 0
        g = ea / a
        0 >= qmin && (G[o] = g)
        Rq = one(BigFloat)
        for q in 1:qmax
            Rq *= R
            g = (Rq * ea + q * g) / a
            q >= qmin && (G[q+o] = g)
        end
    end
    if qmin < 0
        g = _E1(a * R)
        -1 <= qmax && (G[-1+o] = g)
        Rq = one(BigFloat)               # R^{q+1}; R^{−1} at q = −2
        iR = inv(R)
        for q in -2:-1:qmin
            Rq *= iR
            g = (Rq * ea - a * g) / (-q - 1)
            q <= qmax && (G[q+o] = g)
        end
    end
    f = w * exp(-(c + η * R) * R)
    # R^p, p = pmin..pmax
    po = 1 - pmin
    x = f * (pmin >= 0 ? R^pmin : inv(R)^(-pmin))
    for p in pmin:pmax
        Pw[p+po] = x
        x *= R
    end
    @inbounds for j in qmin:qmax, i in pmin:pmax
        Q[i+po, j+o] += Pw[i+po] * G[j+o]
    end
    Q
end

"""
    gauss_table(T, a, c, η, (pmin, pmax), (qmin, qmax)) -> GaussTable{T}

Table Q(p, q) = ∫₀^∞ R^p e^{−cR−ηR²} ∫_R^∞ s^q e^{−as} ds dR (η > 0, or η = 0 with c > 0), at the precision of T plus margin.
"""
function gauss_table(::Type{T}, a::Float64, c::Float64, η::Float64, pr::NTuple{2,Int}, qr::NTuple{2,Int}) where {T}
    (pmin, pmax), (qmin, qmax) = pr, qr
    a > 0 || throw(ArgumentError("a > 0 required (a=$a)"))
    (η > 0 || c > 0) || throw(ArgumentError("η > 0 or c > 0 required (c=$c, η=$η)"))
    Pt = max(_workbits(T), 212)
    prec = Pt + 64 + 6 * max(0, -qmin)            # margin for the downward recurrence (about log₂(aR) bits per step)
    setprecision(BigFloat, prec) do
        ab, cb, ηb = BigFloat(a), BigFloat(c), BigFloat(η)
        L = prec * log(2.0) + 60
        # upper end: R where the integrand R^{p+q} e^{−(a+c)R − ηR²} has fallen by e^{−L} from its peak
        Rmax = if η > 0
            Rpk = max(0.0, -(a + c) / (2η))
            Rpk + sqrt((L + 4 * (pmax + max(qmax, 0)) + 10) / η) + 1
        else
            (L + 4 * (pmax + max(qmax, 0)) * log(L)) / (a + c) + 10
        end
        τlo = -log(L) - 0.5; τhi = log(Rmax) + 0.5
        np = pmax - pmin + 1; nq = qmax - qmin + 1
        # integrable at R → 0? G_q(0) is finite for q ≥ 0, −ln R for q = −1, R^{q+1}/(−q−1) for q ≤ −2
        conv(i, j) = (p = pmin + i - 1; q = qmin + j - 1; q >= -1 ? p >= 0 : p + q >= -1)
        G = Vector{BigFloat}(undef, nq); Pw = Vector{BigFloat}(undef, np)
        node(τ) = (eτ = exp(-BigFloat(τ)); R = exp(BigFloat(τ) - eτ); (R, (1 + eτ) * R))
        # trapezoidal rule with step h; halving the step adds only the odd nodes
        h = 1 / 8
        S = zeros(BigFloat, np, nq)
        for τ in _nodes(τlo, h, τhi)
            R, dR = node(τ); _gauss_node!(S, R, dR, ab, cb, ηb, pmin, pmax, qmin, qmax, G, Pw)
        end
        Q = S * BigFloat(h)
        tol = BigFloat(2)^(-(Pt + 8))
        for _ in 1:12
            h /= 2
            Snew = zeros(BigFloat, np, nq)
            for τ in _nodes(τlo + h, 2h, τhi)
                R, dR = node(τ); _gauss_node!(Snew, R, dR, ab, cb, ηb, pmin, pmax, qmin, qmax, G, Pw)
            end
            Qn = Q / 2 + Snew * BigFloat(h)
            δ = maximum(abs(Qn[i, j] - Q[i, j]) / abs(Qn[i, j]) for i in 1:np, j in 1:nq if conv(i, j))
            Q = Qn
            if δ < tol
                Qt = T.(Q)
                for i in 1:np, j in 1:nq
                    conv(i, j) || (Qt[i, j] = T(NaN))      # divergent at R → 0 (NaN propagates if used)
                end
                return GaussTable{T}(pmin, pmax, qmin, qmax, Qt, h)
            end
        end
        error("gauss_table: no convergence down to step $h (a=$a, c=$c, η=$η, p=$pr, q=$qr)")
    end
end

"I(A,B,C,D) (A, B ≥ 0) from table `tab`; `binom` is the table of C(n,k) (`ctx.binom`)."
function element_gauss(tab::GaussTable{T}, binom::Matrix{T}, A::Int, B::Int, C::Int, D::Int) where {T}
    (A >= 0 && B >= 0) || throw(ArgumentError("element_gauss: A, B ≥ 0 required (A=$A, B=$B)"))
    s = zero(T)
    for i in 0:A, k in 0:B
        m = i + k
        isodd(m) && continue
        p = C + m + 1; q = D + A + B - m
        (tab.pmin <= p <= tab.pmax && tab.qmin <= q <= tab.qmax) ||
            throw(ArgumentError("element_gauss: outside the table (p=$p, q=$q; table p=$(tab.pmin):$(tab.pmax), q=$(tab.qmin):$(tab.qmax))"))
        t = binom[A+1, i+1] * binom[B+1, k+1] * tab.Q[p-tab.pmin+1, q-tab.qmin+1] * 2 / (m + 1)
        s += isodd(k) ? -t : t
    end
    s / T(2)^(A + B + 1)
end

"Range ((pmin, pmax), (qmin, qmax)) of the table needed for I(A,B,C,D)."
gauss_range(A::Int, B::Int, C::Int, D::Int) = ((C + 1, C + A + B + 1), (D, D + A + B))

# α ≠ β: with a = α sum, b = β sum, e^{−a r₁ − b r₂} = e^{−ā s} e^{−δ t}, ā = (a + b)/2, δ = (a − b)/2, and the t integral is
#   T_m(R) = ∫_{−R}^{R} t^m e^{−δt} dt = 2 Σ_{j ≡ m (2)} (−δ)^j R^{m+j+1} / (j! (m+j+1))      (all terms of one sign: no cancellation)
#   I = 2^{−A−B−1} Σ_{i,k} C(A,i) C(B,k) (−1)^k Q₃(C, m, D+A+B−m),   Q₃(p, m, q) = ∫₀^∞ R^p T_m(R) e^{−cR−ηR²} G_q(R) dR
# One table per (a, b, c, η).

"Table of Q₃(p, m, q) for one (a, b, c, η), a ≠ b: Q[p − pmin + 1, m + 1, q − qmin + 1]."
struct GaussTable3{T}
    pmin::Int
    pmax::Int
    mmax::Int
    qmin::Int
    qmax::Int
    Q::Array{T,3}
    h::Float64
end

# z += x y in place
_fma!(z::BigFloat, x::BigFloat, y::BigFloat) =
    (ccall((:mpfr_fma, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
           z, x, y, z, Base.MPFR.ROUNDING_MODE[]); z)

# T_m(R), m = 0..mmax, into Tm
function _t_moments!(Tm::Vector{BigFloat}, R::BigFloat, δ::BigFloat, mmax::Int)
    x = -δ * R; tol = eps(BigFloat) / 16
    for m in 0:mmax; Tm[m+1] = BigFloat(0); end
    u = one(BigFloat); j = 0; ax = abs(Float64(x))        # u = x^j / j!
    while true
        for m in (j & 1):2:mmax
            Tm[m+1] += u / (m + j + 1)
        end
        j += 1; u = u * x / j
        j > ax && j > 2 && abs(u) * (mmax + j + 2) < tol * min(one(BigFloat), ax > 0 ? abs(x) : one(BigFloat)) && break
    end
    Rm = 2R
    for m in 0:mmax; Tm[m+1] *= Rm; Rm *= R; end
    Tm
end

"""
    gauss_table3(T, a, b, c, η, (pmin, pmax), mmax, (qmin, qmax)) -> GaussTable3{T}

The table for α ≠ β (a + b > 0; min(a, b) + c > 0 or η > 0), at the precision of T plus margin.
"""
function gauss_table3(::Type{T}, a::Float64, b::Float64, c::Float64, η::Float64, pr::NTuple{2,Int}, mmax::Int, qr::NTuple{2,Int}) where {T}
    (pmin, pmax), (qmin, qmax) = pr, qr
    a + b > 0 || throw(ArgumentError("a + b > 0 required (a=$a, b=$b)"))
    (η > 0 || c + min(a, b) > 0) || throw(ArgumentError("η > 0 or c + min(a, b) > 0 required (a=$a, b=$b, c=$c, η=$η)"))
    Pt = max(_workbits(T), 212)
    prec = Pt + 64 + 6 * max(0, -qmin)
    setprecision(BigFloat, prec) do
        s̄ = (BigFloat(a) + BigFloat(b)) / 2; δ = (BigFloat(a) - BigFloat(b)) / 2; cb, ηb = BigFloat(c), BigFloat(η)
        L = prec * log(2.0) + 60
        deg = pmax + mmax + 1 + max(qmax, 0); λ = c + min(a, b)        # e^{−āR + |δ|R − cR} = e^{−λR}
        Rmax = η > 0 ? max(0.0, -λ / (2η)) + sqrt((L + 4deg + 10) / η) + 1 : (L + 4deg * log(L)) / λ + 10
        τlo = -log(L) - 0.5; τhi = log(Rmax) + 0.5
        np = pmax - pmin + 1; nm = mmax + 1; nq = qmax - qmin + 1
        conv(i, m, j) = (p = pmin + i + m - 1 + (isodd(m) ? 1 : 0) + 0; q = qmin + j - 1; q >= -1 ? p >= 0 : p + q >= -1)   # R^p T_m ~ R^{p+m+1}
        G = Vector{BigFloat}(undef, nq); Pw = Vector{BigFloat}(undef, 1); Tm = Vector{BigFloat}(undef, nm); dum = Matrix{BigFloat}(undef, 1, nq)
        function add!(S, τ)
            eτ = exp(-BigFloat(τ)); R = exp(BigFloat(τ) - eτ); w = (1 + eτ) * R
            for j in 1:nq; dum[1, j] = BigFloat(0); end
            _gauss_node!(dum, R, w, s̄, cb, ηb, 0, 0, qmin, qmax, G, Pw)      # dum[1, q] = w e^{−cR−ηR²} G_q(R)
            _t_moments!(Tm, R, δ, mmax)
            x = pmin >= 0 ? R^pmin : inv(R)^(-pmin)
            @inbounds for i in 1:np
                for m in 1:nm
                    y = x * Tm[m]
                    for j in 1:nq; _fma!(S[i, m, j], y, dum[1, j]); end
                end
                x *= R
            end
        end
        zero3() = [BigFloat(0) for _ in 1:np, _ in 1:nm, _ in 1:nq]
        h = 1 / 8; S = zero3()
        for τ in _nodes(τlo, h, τhi); add!(S, τ); end
        Q = S * BigFloat(h); tol = BigFloat(2)^(-(Pt + 8))
        for _ in 1:12
            h /= 2; Sn = zero3()
            for τ in _nodes(τlo + h, 2h, τhi); add!(Sn, τ); end
            Qn = Q / 2 + Sn * BigFloat(h)
            e = maximum(abs(Qn[i, m, j] - Q[i, m, j]) / abs(Qn[i, m, j]) for i in 1:np, m in 1:nm, j in 1:nq if conv(i, m - 1, j))
            Q = Qn
            if e < tol
                Qt = T.(Q)
                for i in 1:np, m in 1:nm, j in 1:nq; conv(i, m - 1, j) || (Qt[i, m, j] = T(NaN)); end
                return GaussTable3{T}(pmin, pmax, mmax, qmin, qmax, Qt, h)
            end
        end
        error("gauss_table3: no convergence down to step $h (a=$a, b=$b, c=$c, η=$η, p=$pr, m≤$mmax, q=$qr)")
    end
end

function element_gauss(tab::GaussTable3{T}, binom::Matrix{T}, A::Int, B::Int, C::Int, D::Int) where {T}
    (A >= 0 && B >= 0) || throw(ArgumentError("element_gauss: A, B ≥ 0 required (A=$A, B=$B)"))
    (tab.pmin <= C <= tab.pmax && A + B <= tab.mmax && tab.qmin <= D && D + A + B <= tab.qmax) ||
        throw(ArgumentError("element_gauss: outside the table (A=$A, B=$B, C=$C, D=$D)"))
    s = zero(T)
    for i in 0:A, k in 0:B
        m = i + k
        t = binom[A+1, i+1] * binom[B+1, k+1] * tab.Q[C-tab.pmin+1, m+1, D+A+B-m-tab.qmin+1]
        s += isodd(k) ? -t : t
    end
    s / T(2)^(A + B + 1)
end
