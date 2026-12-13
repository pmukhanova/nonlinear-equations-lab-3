"""Лабораторная работа 3. Уравнения IV.12.3 и системы IV.12.4, IV.12.6."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from nonlinear import Solution, newton
from roots import bisection, fixed_point


TOLERANCE = 1e-10
BISECTION = "Половинное деление"
ITERATION = "Простая итерация"
NEWTON = "Ньютон"
MODIFIED = "Модифицированный Ньютон"
CASES = ("IV.12.3 в", "IV.12.3 д", "IV.12.4 а", "IV.12.6 г")
BRACKETS_V = ((-6, -5), (-1, 0), (2, 3))
BRACKET_D = (0, 1)
STYLES = {
    BISECTION: ("#28598a", "o", "--"),
    ITERATION: ("#985408", "s", "-"),
    NEWTON: ("#15704c", "D", "-"),
    MODIFIED: ("#883556", "^", "-."),
}


def equation_v(x):
    return 2.0**(-x) - x * (x - 2)


def derivative_v(x):
    return -np.log(2) * 2.0**(-x) - 2 * x + 2


def equation_d(x):
    return np.arctan(x - 1) + 2 * x


def derivative_d(x):
    return 1 / (1 + (x - 1)**2) + 2


def y_a(x):
    return np.sin(x + 1) - 1.2


def system_a(z):
    x, y = z
    return np.array([y_a(x) - y, 2 * x + np.cos(y) - 2])


def jacobian_a(z):
    x, y = z
    return np.array([[np.cos(x + 1), -1.0], [2.0, -np.sin(y)]])


def map_a(z):
    x, y = z
    return np.array([1 - np.cos(y) / 2, y_a(x)])


def y_g(x):
    return np.sin(x) - 1.32


def system_g(z):
    x, y = z
    return np.array([y_g(x) - y, np.cos(y) - x + 0.85])


def jacobian_g(z):
    x, y = z
    return np.array([[np.cos(x), -1.0], [-1.0, -np.sin(y)]])


def map_g(z):
    x_next = 0.85 + np.cos(y_g(z[0]))
    return np.array([x_next, y_g(x_next)])


def solve_system(function, jacobian, mapping, start):
    return {
        ITERATION: fixed_point(function, mapping, start, tolerance=TOLERANCE),
        NEWTON: newton(function, jacobian, start, tolerance=TOLERANCE),
        MODIFIED: newton(function, jacobian, start, tolerance=TOLERANCE, frozen=True),
    }


def solve_equation(function, derivative, mapping, bracket):
    def residual(z):
        return np.array([function(z[0])])

    def jacobian(z):
        return np.array([[derivative(z[0])]])

    def vector_map(z):
        return np.array([mapping(z[0])])

    return {
        BISECTION: bisection(function, *bracket, tolerance=TOLERANCE),
        **solve_system(residual, jacobian, vector_map, [sum(bracket) / 2]),
    }


def solve_by_substitution(function, y_of_x, bracket):
    def reduced(x):
        return function((x, y_of_x(x)))[1]

    root = bisection(reduced, *bracket, tolerance=TOLERANCE)
    x = root.value[0]
    return Solution(np.array([x, y_of_x(x)]), root.residuals)


def solve_examples():
    return {
        CASES[0]: solve_equation(
            equation_v, derivative_v, lambda x: 1 + np.sqrt(1 + 2.0**(-x)), BRACKETS_V[-1],
        ),
        CASES[1]: solve_equation(equation_d, derivative_d, lambda x: -np.arctan(x - 1) / 2, BRACKET_D),
        CASES[2]: {
            BISECTION: solve_by_substitution(system_a, y_a, (0.5, 1.5)),
            **solve_system(system_a, jacobian_a, map_a, [1.0, -0.5]),
        },
        CASES[3]: {
            BISECTION: solve_by_substitution(system_g, y_g, (-0.15, 1.85)),
            **solve_system(system_g, jacobian_g, map_g, [1.5, -0.5]),
        },
    }


def write_tables(directory, results):
    with (directory / "solutions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "method", "x", "y", "iterations", "residual"])
        for case, methods in results.items():
            for method, result in methods.items():
                y = result.value[1] if result.value.size == 2 else ""
                writer.writerow([case, method, result.value[0], y, result.iterations, result.residuals[-1]])

    with (directory / "residuals.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "method", "iteration", "residual"])
        for case, methods in results.items():
            for method, result in methods.items():
                writer.writerows((case, method, k, residual) for k, residual in enumerate(result.residuals))


def plot_convergence(directory, results):
    figure, axes = plt.subplots(2, 2, figsize=(8.3, 5.35), layout="constrained")
    for axis, (case, methods) in zip(axes.flat, results.items()):
        for method, result in methods.items():
            color, marker, linestyle = STYLES[method]
            residuals = np.array(result.residuals)
            axis.semilogy(
                np.where(residuals > 0, residuals, np.nan),
                color=color, marker=marker, linestyle=linestyle, markersize=3, linewidth=1.25,
            )
        axis.axhline(TOLERANCE, color="0.52", linewidth=0.9, linestyle=":")
        axis.set(title=case, xlabel="Номер итерации", ylabel="Невязка")
        axis.grid(alpha=0.25)
        axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    handles = [
        Line2D([], [], color=color, marker=marker, linestyle=style, linewidth=1.25, markersize=4, label=method)
        for method, (color, marker, style) in STYLES.items()
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    figure.savefig(directory / "convergence.png", dpi=220)
    plt.close(figure)


def plot_intersections(directory, results):
    figure, axes = plt.subplots(1, 2, figsize=(8.3, 3.15), layout="constrained")
    domains = (
        (CASES[2], system_a, (0.36, 1.59), (-2.25, 0.1), (8, 8)),
        (CASES[3], system_g, (-0.23, 1.96), (-2.4, 0.03), (-108, 8)),
    )
    for axis, (case, function, x_bounds, y_bounds, offset) in zip(axes, domains):
        x, y = np.meshgrid(np.linspace(*x_bounds, 300), np.linspace(*y_bounds, 300))
        first, second = function((x, y))
        axis.contour(x, y, first, levels=[0], colors=["#28598a"], linewidths=[1.65])
        axis.contour(x, y, second, levels=[0], colors=["#985408"], linestyles=["--"], linewidths=[1.65])
        root_x, root_y = results[case][NEWTON].value
        axis.scatter(root_x, root_y, c="#222222", s=27, zorder=4)
        axis.annotate(f"({root_x:.6f}, {root_y:.6f})", (root_x, root_y), xytext=offset, textcoords="offset points", fontsize=9)
        axis.set(xlim=x_bounds, ylim=y_bounds, title=case, xlabel="$x$", ylabel="$y$")
        axis.grid(alpha=0.22)

    figure.legend(
        handles=[
            Line2D([], [], color="#28598a", label="$F_1=0$"),
            Line2D([], [], color="#985408", linestyle="--", label="$F_2=0$"),
            Line2D([], [], color="#222222", marker="o", linestyle="none", label="Найденная точка"),
        ],
        loc="outside lower center", ncol=3, frameon=False,
    )
    figure.savefig(directory / "intersections.png", dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5})

    results = solve_examples()
    for case, f, brackets in ((CASES[0], equation_v, BRACKETS_V),
                              (CASES[1], equation_d, (BRACKET_D,))):
        for a, b in brackets:
            print(f"{case}  [{a}, {b}]  f(a)={f(a):+.5f}  f(b)={f(b):+.5f}")
    print(f"{'Задача':10s} {'Метод':27s} {'Координаты':29s}  k    Невязка")
    for case, methods in results.items():
        for method, result in methods.items():
            values = ", ".join(f"{value:.11f}" for value in result.value)
            print(f"{case:10s} {method:27s} {values:29s}  {result.iterations:3d}  {result.residuals[-1]:.2e}")

    write_tables(args.output, results)
    plot_convergence(args.output, results)
    plot_intersections(args.output, results)


if __name__ == "__main__":
    main()
