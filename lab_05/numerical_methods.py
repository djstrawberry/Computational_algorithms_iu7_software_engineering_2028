import math


def legendre_polynomial_value(n: int, x: float) -> tuple[float, float]:
    if n == 0:
        return 1.0, 0.0
    elif n == 1:
        return x, 1.0

    p0, p1 = 1.0, x
    dp0, dp1 = 0.0, 1.0
    for order in range(1, n):
        p2 = ((2 * order + 1) * x * p1 - order * p0) / (order + 1)
        dp2 = ((2 * order + 1) * (p1 + x * dp1) - order * dp0) / (order + 1)
        p0, p1 = p1, p2
        dp0, dp1 = dp1, dp2
    return p1, dp1


def get_legendre_roots_and_weights(n: int, tol: float = 1e-12) -> tuple[list[float], list[float]]:
    roots = []
    weights = []
    for i in range(1, n // 2 + 1):
        x = math.cos(math.pi * (4 * i - 1) / (4 * n + 2))
        while True:
            p, dp = legendre_polynomial_value(n, x)
            dx = p / dp
            x -= dx
            if abs(dx) < tol:
                break
        roots.append(x)
        roots.append(-x)
        weight = 2.0 / ((1.0 - x**2) * dp**2)
        weights.append(weight)
        weights.append(weight)

    if n % 2 != 0:
        p, dp = legendre_polynomial_value(n, 0.0)
        roots.append(0.0)
        weights.append(2.0 / dp**2)

    sorted_pairs = sorted(zip(roots, weights))
    return [r for r, _ in sorted_pairs], [w for _, w in sorted_pairs]


def integrate_3_nodes(f, a: float, b: float, method: str) -> float:
    if method == "gauss":
        roots, weights = get_legendre_roots_and_weights(3)
        mid = (a + b) / 2
        half_len = (b - a) / 2
        return half_len * sum(w * f(half_len * r + mid) for r, w in zip(roots, weights))

    h = (b - a) / 2
    f0, f1, f2 = f(a), f(a + h), f(b)

    if method == "trapezoid":
        return (h / 2) * (f0 + 2 * f1 + f2)
    elif method == "simpson":
        return (h / 3) * (f0 + 4 * f1 + f2)
    raise ValueError("Неизвестный метод")


def newton_interpolate_2nd_degree(x_nodes: list[float], y_nodes: list[float], x: float) -> float:
    if len(x_nodes) != 3 or len(y_nodes) != 3:
        raise ValueError("Нужно ровно 3 узла для 2-й степени.")

    f0, f1, f2 = y_nodes
    x0, x1, x2 = x_nodes

    f01 = (f1 - f0) / (x1 - x0)
    f12 = (f2 - f1) / (x2 - x1)
    f012 = (f12 - f01) / (x2 - x0)

    return f0 + f01 * (x - x0) + f012 * (x - x0) * (x - x1)


def get_closest_3_indices(nodes: list[float], target: float) -> list[int]:
    diffs = [(abs(value - target), index) for index, value in enumerate(nodes)]
    diffs.sort()
    indices = sorted(index for _, index in diffs[:3])
    return indices


def interp_2d_tabular(table: dict, x_grid: list[float], y_grid: list[float], x: float, y: float) -> float:
    idx_x = get_closest_3_indices(x_grid, x)
    idx_y = get_closest_3_indices(y_grid, y)

    z_x_results = []
    for ix in idx_x:
        y_nodes_3 = [y_grid[iy] for iy in idx_y]
        z_nodes_3 = [table[(x_grid[ix], y_grid[iy])] for iy in idx_y]
        z_x_results.append(newton_interpolate_2nd_degree(y_nodes_3, z_nodes_3, y))

    x_nodes_3 = [x_grid[ix] for ix in idx_x]
    return newton_interpolate_2nd_degree(x_nodes_3, z_x_results, x)