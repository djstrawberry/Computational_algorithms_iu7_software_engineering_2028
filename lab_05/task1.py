from terminal_colors import pink
from numerical_methods import integrate_3_nodes


def analytical_integral(k: int) -> float:
    return 2.0 / (k + 1)


def run_task1():
    print(pink("=== ЗАДАНИЕ 1 ==="))

    for k in (1, 2):
        print(pink(f"\nПоказатель степени k = {k}"))

        f = lambda x: abs(x) ** k
        exact = analytical_integral(k)
        print(pink(f"Аналитическое значение: {exact:.6f}"))

        for method in ("trapezoid", "simpson", "gauss"):
            num_val = integrate_3_nodes(f, -1.0, 1.0, method)
            error = abs(exact - num_val)
            print(pink(f"Метод {method}: значение = {num_val:.6f}, погрешность = {error:.6e}"))