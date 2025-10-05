"""
====================================================
DEMONSTRASI SISTEM PERSAMAAN NON-LINEAR (M06)
NIMx = 1 → Fungsi iterasi: g1A dan g2B
====================================================

f1(x, y) = x^2 + x*y - 10 = 0
f2(x, y) = y + 3*x*y^2 - 57 = 0
Tebakan awal: x0 = 1.5, y0 = 3.5
Toleransi: eps = 1e-6
====================================================
"""

import numpy as np

# Fungsi persamaan f1 dan f2
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# Fungsi iterasi g1A dan g2B (berdasarkan NIMx=1)
def g1A(x, y):
    return np.sqrt(10 - x*y)

def g2B(x, y):
    return (-1 + np.sqrt(1 + 684*x)) / (6*x)

# ====================================================
# 1. ITERASI TITIK TETAP - METODE JACOBI
# ====================================================
def fixed_point_jacobi(x0, y0, eps=1e-6, max_iter=100):
    x, y = x0, y0
    for i in range(max_iter):
        x_new = g1A(x, y)
        y_new = g2B(x, y)
        if abs(x_new - x) < eps and abs(y_new - y) < eps:
            return x_new, y_new, i + 1, True
        x, y = x_new, y_new
    return x, y, max_iter, False

# ====================================================
# 2. ITERASI TITIK TETAP - METODE SEIDEL
# ====================================================
def fixed_point_seidel(x0, y0, eps=1e-6, max_iter=100):
    x, y = x0, y0
    for i in range(max_iter):
        x_new = g1A(x, y)
        y_new = g2B(x_new, y)
        if abs(x_new - x) < eps and abs(y_new - y) < eps:
            return x_new, y_new, i + 1, True
        x, y = x_new, y_new
    return x, y, max_iter, False

# ====================================================
# 3. METODE NEWTON-RAPHSON MULTIVARIABEL
# ====================================================
def newton_raphson(x0, y0, eps=1e-6, max_iter=50):
    x, y = x0, y0
    for i in range(max_iter):
        J = np.array([[2*x + y, x], [3*y**2, 1 + 6*x*y]])  # Jacobian
        F = np.array([-f1(x, y), -f2(x, y)])
        delta = np.linalg.solve(J, F)
        x_new, y_new = x + delta[0], y + delta[1]
        if np.linalg.norm(delta, np.inf) < eps:
            return x_new, y_new, i + 1, True
        x, y = x_new, y_new
    return x, y, max_iter, False

# ====================================================
# 4. METODE SECANT (BROWDEN)
# ====================================================
def broyden_secant(x0, y0, eps=1e-6, max_iter=50):
    X = np.array([x0, y0], dtype=float)
    B = np.eye(2)
    F = np.array([f1(X[0], X[1]), f2(X[0], X[1])])

    for i in range(max_iter):
        delta = -np.linalg.solve(B, F)
        X_new = X + delta
        F_new = np.array([f1(X_new[0], X_new[1]), f2(X_new[0], X_new[1])])
        y = F_new - F
        if np.linalg.norm(delta, np.inf) < eps:
            return X_new[0], X_new[1], i + 1, True
        B = B + np.outer((y - B @ delta), delta) / np.dot(delta, delta)
        X, F = X_new, F_new
    return X[0], X[1], max_iter, False

# ====================================================
# 5. Hasil
# ====================================================
if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6

    results = {}

    results["FP Jacobi"] = fixed_point_jacobi(x0, y0, eps)
    results["FP Seidel"] = fixed_point_seidel(x0, y0, eps)
    results["Newton-Raphson"] = newton_raphson(x0, y0, eps)
    results["Secant (Broyden)"] = broyden_secant(x0, y0, eps)

    print("Nama : Batis Satriani Omar Ramadhan")
    print("NIM  : 21120123120017")
    print ("NIMx : 1")
    print("====================================================")
    print("   HASIL PENYELESAIAN SISTEM NON-LINEAR (M06)")
    print("====================================================")
    print(f"{'Metode':<20}{'Konvergen':<12}{'Iterasi':<10}{'x':<15}{'y':<15}")
    print("-" * 70)
    for m, (x, y, it, conv) in results.items():
        print(f"{m:<20}{str(conv):<12}{it:<10}{x:<15.9f}{y:<15.9f}")
