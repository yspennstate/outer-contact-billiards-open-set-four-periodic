"""Numerical check of the four-periodic orbits of the outer contact billiard
over two Clifford tori T_a, T_b (a = 1/2, b = 1/3) on the set 1 < r < 2.

Standard library only. Prints one line per check and a final summary.
"""
import cmath
import math
import random
from fractions import Fraction

A, B = 0.5, 1.0 / 3.0
TOL = 1e-9


def omega(Z, W):
    # omega = dx^dy + du^dv, i.e. Im(conj(z) z' + conj(w) w')
    return (Z[0].conjugate() * W[0] + Z[1].conjugate() * W[1]).imag


def ratio(Z):
    return abs(Z[0]) ** 2 / abs(Z[1]) ** 2


def t_c(c, r):
    return math.sqrt((r - c) / (c * (1 - c * r)))


def reflection_point(c, Z):
    t = t_c(c, ratio(Z))
    return (Z[0] / (1 + 1j * t), Z[1] / (1 - 1j * c * t)), t


def polar(c, Q):
    return (1j * Q[0], -1j * c * Q[1])


def F(c, Z, inverse=False):
    t = t_c(c, ratio(Z))
    m1 = (1 - 1j * t) / (1 + 1j * t)
    m2 = (1 + 1j * c * t) / (1 - 1j * c * t)
    if inverse:
        m1, m2 = m1.conjugate(), m2.conjugate()
    return (m1 * Z[0], m2 * Z[1])


def same_point(Z, W):
    # equal in RP^3: W is a real multiple of Z
    v = [Z[0].real, Z[0].imag, Z[1].real, Z[1].imag]
    u = [W[0].real, W[0].imag, W[1].real, W[1].imag]
    n = math.sqrt(sum(x * x for x in v)) * math.sqrt(sum(x * x for x in u))
    return abs(abs(sum(x * y for x, y in zip(v, u))) / n - 1) < 1e-10


def det4(M):
    M = [row[:] for row in M]
    d = 1.0
    for i in range(4):
        p = max(range(i, 4), key=lambda k: abs(M[k][i]))
        if abs(M[p][i]) < 1e-300:
            return 0.0
        if p != i:
            M[i], M[p] = M[p], M[i]
            d = -d
        d *= M[i][i]
        for k in range(i + 1, 4):
            f = M[k][i] / M[i][i]
            for j in range(i, 4):
                M[k][j] -= f * M[i][j]
    return d


def vec(Z):
    return [Z[0].real, Z[0].imag, Z[1].real, Z[1].imag]


def check_step(c, Z, W, label):
    """Z, W in correspondence over T_c with W = F_c(Z)."""
    Q, t = reflection_point(c, Z)
    P = polar(c, Q)
    ok = abs(ratio(Q) - c) < TOL
    # polar condition omega(Y,P) = (1/2) dH_c(Q)[Y] on a basis
    for Y in [(1, 0), (1j, 0), (0, 1), (0, 1j)]:
        dH = 2 * (Q[0].conjugate() * Y[0]).real - 2 * c * (Q[1].conjugate() * Y[1]).real
        ok &= abs(omega(Y, P) - dH / 2) < TOL
    # Z = Q + tP and W = Q - tP up to real scalars: harmonic w.r.t. Q, P
    ok &= same_point(Z, (Q[0] + t * P[0], Q[1] + t * P[1]))
    ok &= same_point(W, (Q[0] - t * P[0], Q[1] - t * P[1]))
    return ok


def main():
    rng = random.Random(20261212)
    n_ok = 0
    N = 2000
    min_det = float('inf')
    for _ in range(N):
        r = rng.uniform(1.0 + 1e-6, 2.0 - 1e-6)
        th1, th2 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        x0 = (math.sqrt(r) * cmath.exp(1j * th1), cmath.exp(1j * th2))
        x1 = F(A, x0)
        x2 = F(B, x1)
        x3 = F(B, x0)
        ok = check_step(A, x0, x1, 'a')
        ok &= check_step(B, x1, x2, 'b')
        ok &= check_step(A, x3, x2, 'a')          # x2 = F_a x3, step x2 -> x3 is F_a^{-1}
        ok &= check_step(B, x0, x3, 'b')          # x3 = F_b x0, step x3 -> x0 is F_b^{-1}
        ok &= same_point(F(A, x3), x2)            # commutation
        ok &= same_point(F(A, x2, inverse=True), x3)
        ok &= same_point(F(B, x3, inverse=True), x0)
        pts = [x0, x1, x2, x3]
        ok &= all(not same_point(pts[i], pts[j]) for i in range(4) for j in range(i + 1, 4))
        four = [F(A, x0), F(A, x0, True), F(B, x0), F(B, x0, True)]
        ok &= all(not same_point(four[i], four[j]) for i in range(4) for j in range(i + 1, 4))
        d = abs(det4([vec(p) for p in pts]))
        min_det = min(min_det, d)
        ok &= d > 1e-12
        ok &= all(abs(ratio(p) - r) < 1e-9 for p in pts)
        n_ok += ok
    print(f"ok random orbits: {n_ok}/{N} pass (correspondence over T_a/T_b, closing, distinct, span R^4)")
    print(f"ok smallest |det| of the four lifts: {min_det:.3e}")

    # exact values at r = 3/2: t_c^2 = (r - c)/(c(1 - c r))
    r = Fraction(3, 2)
    ta2 = (r - Fraction(1, 2)) / (Fraction(1, 2) * (1 - Fraction(1, 2) * r))
    tb2 = (r - Fraction(1, 3)) / (Fraction(1, 3) * (1 - Fraction(1, 3) * r))
    print(f"ok exact t_a(3/2)^2 = {ta2}, t_b(3/2)^2 = {tb2}")
    exact_ok = (ta2 == 8 and tb2 == 7)

    # R_c(1) < 1 so t_c(r) > 1 on (1,2)
    rc_ok = all(Fraction(2) * c / (1 + c * c) < 1 for c in (Fraction(1, 2), Fraction(1, 3)))
    print(f"ok R_c(1) = 2c/(1+c^2) < 1 for c = 1/2, 1/3: {rc_ok}")

    # contact preservation r * dalpha/dr + dbeta/dr = 0 by finite differences
    worst = 0.0
    for c in (A, B):
        for k in range(1, 200):
            rr = 1 + k / 200
            h = 1e-6
            al = lambda s: -2 * math.atan(t_c(c, s))
            be = lambda s: 2 * math.atan(c * t_c(c, s))
            val = rr * (al(rr + h) - al(rr - h)) / (2 * h) + (be(rr + h) - be(rr - h)) / (2 * h)
            worst = max(worst, abs(val))
    print(f"ok max |r alpha_c' + beta_c'| on a grid of (1,2): {worst:.2e}")
    allok = (n_ok == N) and exact_ok and rc_ok and worst < 1e-5
    print("All checks passed" if allok else "SOME CHECK FAILED")


if __name__ == '__main__':
    main()
