# Complex rotation (complex scaling): positions and widths of resonances.
#
# With r → r e^{iθ} the kinetic energy is multiplied by e^{−2iθ} and a term r^p by e^{ipθ} (Coulomb: e^{−iθ}):
#   H(θ) = e^{−2iθ} T + Σ_p e^{ipθ} V_p.
# It is assembled in the basis of run_fc and H(θ) c = E S c (complex symmetric) is solved. Bound states do not depend on θ, the continua
# rotate by 2θ about their thresholds, and resonances E = E_r − iΓ/2 are stationary in θ (Balslev–Combes). S stays real, so S = LLᵀ and
# B = L⁻¹ H(θ) L⁻ᵀ is an ordinary complex symmetric problem. The matrices come from the on_matrices hook of run_fc.
# Yukawa terms (ExpTerm) change form under the rotation and are not supported.

"""
    complex_rotation(sys, es; θs, window=nothing, maxwidth=Inf, refine=[], stages=1:3, T=Float64x4, io=stdout, kwargs...)
        -> Vector{NamedTuple}

Complex eigenvalues per stage and angle θ (radians) in the basis of `run_fc`; the elements are (n, M, θ, E, Eref).
- `window = (Emin, Emax)`: keep only eigenvalues with real part in this range. `maxwidth`: keep only −2 Im E (= Γ) up to this value.
- All eigenvalues are computed in ComplexF64 (as a guide). For the complex starting values in `refine`, the nearest eigenvalue is
  converged in the working precision T and returned in `Eref`.
- Other keywords (L, symmetry, rule, logvar, unnatural, …) are passed to `run_fc`.
"""
function complex_rotation(sys::ThreeBody, es0::ExponentSets; θs, window=nothing, maxwidth::Real=Inf, refine=ComplexF64[],
                          stages=1:3, T::Type=Float64x4, io::IO=stdout, refine_iters::Int=30, fast::Bool=true,
                          ozaki_min::Int=512, kwargs...)
    out = NamedTuple[]
    hook = m -> begin
        isempty(m.hd.expo) || throw(ArgumentError("complex_rotation supports power terms only (ExpTerm changes form under the rotation)"))
        t0 = time()
        TT = eltype(m.S)
        H = m.H isa Matrix ? m.H : Matrix(m.H); S = m.S isa Matrix ? m.S : Matrix(m.S)
        hd = m.hd
        # kinetic energy only (no power terms)
        mk(pw) = HamiltonianData{TT}(hd.invμ1, hd.invμ2, hd.invm3, pw, Tuple{NTuple{3,Int},NTuple{3,Float64},TT}[], hd.βσ, hd.split,
                                     hd.L, hd.unnatural, hd.w2)
        scale!(A) = (D = m.D; D === nothing || for j in axes(A, 2), i in axes(A, 1); A[i, j] *= D[i] * D[j]; end; A)
        proj(h) = (A = assemble_projected(m.symmetry, h, m.ctx, m.es, m.basis; ntasks=m.ntasks, packed=false)[1];
                   A = A isa Matrix ? A : Matrix(A); scale!(A))
        Tm = proj(mk(Tuple{NTuple{3,Int},TT}[]))
        # V_p per power p (with a single p, V = H − T saves an assembly)
        degs = sort(unique(sum(p) for (p, _) in hd.power))
        Vs = length(degs) == 1 ? [(degs[1], H - Tm)] :
             [(p, proj(mk([(q, c) for (q, c) in hd.power if sum(q) == p])) - Tm) for p in degs]
        ta = time() - t0
        if fast
            # the real L⁻¹XL⁻ᵀ is formed once for X = T and each V_p; B(θ) = e^{−2iθ} B_T + Σ e^{ipθ} B_p is then a sum per θ
            oz = size(S, 1) >= ozaki_min
            chol! = oz ? _chol_oz! : chol_lower_persist!
            trsm! = oz ? trsm_lower_ozaki! : ltri_solve!
            Lf = fresh(S); chol!(Lf) || throw(ArgumentError("S is not positive definite in the working precision"))
            tril!(Lf)
            proj2(X) = (Y = fresh(X); trsm!(Y, Lf); Z = permutedims(Y); trsm!(Z, Lf); (Z .+ transpose(Z)) ./ 2)
            BT = proj2(Tm); BVs = [(p, proj2(V)) for (p, V) in Vs]
            Tm = nothing; Vs = nothing
        else
            C = cholesky(Symmetric(S)); L = C.L
        end
        tb = time() - t0
        for θ in θs
            if fast
                B = _cis(TT, -2θ) .* Complex{TT}.(BT)
                for (p, BV) in BVs
                    B .+= _cis(TT, p * θ) .* BV
                end
            else
                A = _cis(TT, -2θ) .* Complex{TT}.(Tm)
                for (p, V) in Vs
                    A .+= _cis(TT, p * θ) .* V
                end
                X = L \ A                       # L⁻¹ A
                B = L \ transpose(X)            # L⁻¹ (L⁻¹ A)ᵀ = L⁻¹ A L⁻ᵀ (A symmetric)
                B = (B + transpose(B)) / 2      # remove rounding asymmetry (transpose, no conjugation)
            end
            B64 = ComplexF64.(B)
            ev = eigvals(B64)
            keep = [z for z in ev if (window === nothing || window[1] <= real(z) <= window[2]) && -2imag(z) <= maxwidth]
            sort!(keep; by=real)
            Eref = Complex{TT}[]
            for z0 in refine
                z = fast ? _cs_newton(B, B64, ev, ComplexF64(z0), refine_iters; io=io) : nothing
                z === nothing && (z = _cs_inverse_iteration(B, Complex{TT}(z0), refine_iters))
                push!(Eref, z)
            end
            push!(out, (n=m.n, M=size(S, 1), θ=θ, E=keep, Eref=Eref))
            @printf(io, "CROT n=%d M=%d θ=%.4f  %d eigenvalues", m.n, size(S, 1), θ, length(keep))
            for z in Eref
                @printf(io, "  Eref=%s %+.6e i", fmt(real(z), 20), Float64(imag(z)))
            end
            println(io); flush(io)
        end
        @printf(io, "CROT n=%d assembly of T and V %.1f s, factorization and projection %.1f s, %d angles %.1f s\n", m.n, ta, tb - ta, length(θs), time() - t0 - tb); flush(io)
    end
    run_fc(sys, es0; stages=stages, T=T, io=io, on_matrices=hook, kwargs...)
    out
end

# e^{ix} in the working type (via BigFloat, as MultiFloats has no sincos)
_cis(::Type{TT}, x::Real) where {TT} = (c = setprecision(() -> cis(BigFloat(x)), BigFloat, max(precision(BigFloat), 320));
                                         Complex{TT}(TT(real(c)), TT(imag(c))))

# Eigenvalue of the complex symmetric B nearest to z0 in the working precision, by Newton's method with a Float64 factorization:
#   1. take the nearest eigenvalue z of B64 and get its eigenvector x by inverse iteration;
#   2. factor the bordered matrix J = [B64 − zI  −x; xᵀ 0] once in Float64 (normalization xᵀx = 1, no conjugation), and repeat:
#      residuals r = (B − zI)x, s = (xᵀx − 1)/2 in the working precision, solve J [dx; dz] = −[r; s], update.
# Returns nothing if it does not contract (the caller then uses inverse iteration in the working precision).
function _cs_newton(B::AbstractMatrix{Complex{TT}}, B64::AbstractMatrix{ComplexF64}, ev::AbstractVector, z0::ComplexF64, iters::Int;
                    io::IO=stdout) where {TT}
    M = size(B, 1)
    z64 = ev[argmin(abs.(ev .- z0))]
    F = lu(B64 - z64 * I; check=false)
    issuccess(F) || return nothing
    x64 = ones(ComplexF64, M)
    for _ in 1:3
        x64 = F \ x64; x64 ./= sqrt(transpose(x64) * x64)
    end
    J = zeros(ComplexF64, M + 1, M + 1)
    J[1:M, 1:M] .= B64; for i in 1:M; J[i, i] -= z64; end
    J[1:M, M+1] .= .-x64; J[M+1, 1:M] .= x64
    FJ = lu(J; check=false)
    issuccess(FJ) || return nothing
    x = Complex{TT}.(x64); x ./= sqrt(transpose(x) * x)
    z = transpose(x) * (B * x)
    tol = eps(TT)^(7 // 8)
    dzprev = Inf
    for it in 1:iters
        r = B * x .- z .* x
        s = (transpose(x) * x - 1) / 2
        rhs = ComplexF64.(vcat(.-r, -s))
        d = FJ \ rhs
        x .+= Complex{TT}.(d[1:M]); z += Complex{TT}(d[M+1])
        adz = abs(d[M+1]); adx = maximum(abs, view(d, 1:M))
        max(adz, adx) <= tol * max(1.0, abs(z64)) && break
        # no more contraction (rate > 1/2): accept below 1e-25 (rounding floor of B), otherwise give up
        if it >= 3 && adz > dzprev / 2
            adz < 1e-25 * max(1.0, abs(z64)) && break
            return nothing
        end
        dzprev = adz
    end
    transpose(x) * (B * x) / (transpose(x) * x)
end

# Eigenvalue of the complex symmetric B near z0: inverse iteration with the Rayleigh quotient xᵀBx / xᵀx (no conjugation).
function _cs_inverse_iteration(B::AbstractMatrix{Complex{TT}}, z0::Complex{TT}, iters::Int) where {TT}
    M = size(B, 1)
    x = ones(Complex{TT}, M) ./ sqrt(TT(M))
    z = z0
    F = lu(B - z * I)
    for it in 1:iters
        y = F \ x
        x = y ./ sqrt(transpose(y) * y)
        znew = transpose(x) * (B * x) / (transpose(x) * x)
        # refactor with the updated z every third step
        if abs(znew - z) < eps(TT)^(3 // 4) * abs(z) || it == iters
            z = znew; break
        end
        z = znew
        it % 3 == 0 && (F = lu(B - z * I))
    end
    z
end
