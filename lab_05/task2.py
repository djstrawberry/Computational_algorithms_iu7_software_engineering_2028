from terminal_colors import pink
from numerical_methods import interp_2d_tabular, get_legendre_roots_and_weights
from data_loader import load_table_data


def integrate_1d_auto(f, a: float, b: float, method: str, eps: float = 1e-4):
    n = 2
    prev_val = 1e9

    while True:
        h = (b - a) / n
        current_val = 0.0

        if method == "simpson":
            val = f(a) + f(b)
            for i in range(1, n, 2):
                val += 4 * f(a + i * h)
            for i in range(2, n - 1, 2):
                val += 2 * f(a + i * h)
            current_val = val * h / 3

        elif method == "gauss":
            roots, weights = get_legendre_roots_and_weights(3)
            for i in range(n):
                sub_a = a + i * h
                sub_b = sub_a + h
                mid = (sub_a + sub_b) / 2
                half_len = h / 2
                current_val += half_len * sum(w * f(half_len * r + mid) for r, w in zip(roots, weights))

        if abs(current_val - prev_val) < eps:
            return current_val

        prev_val = current_val
        n *= 2
        if n > 512:
            return current_val


def run_task2(alpha=1.0, beta=4.0, a_lim=0.0, b_lim=2.0):
    print(pink("\n=== ЗАДАНИЕ 2 ==="))

    table, x_grid, y_grid = load_table_data('data.txt')

    def f_interp(x, y):
        return interp_2d_tabular(table, x_grid, y_grid, x, y)

    for method in ("simpson", "gauss"):

        def inner_integral(x):
            lower_y = alpha * (x ** 2)
            upper_y = beta * (x ** 2)
            if abs(upper_y - lower_y) < 1e-9:
                return 0.0
            return integrate_1d_auto(lambda y: f_interp(x, y), lower_y, upper_y, method)

        result = integrate_1d_auto(inner_integral, a_lim, b_lim, method)
        print(pink(f"Двойной интеграл (Метод {method}): {result:.6f}"))