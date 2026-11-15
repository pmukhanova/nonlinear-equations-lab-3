"""Деление пополам и простая итерация."""

import numpy as np

from nonlinear import ConvergenceError, Solution


def bisection(function, left, right, *, tolerance=1e-10, max_iterations=200):
    if not left < right:
        raise ValueError("Левая граница должна быть меньше правой")
    f_left = function(left)
    f_right = function(right)
    if not np.isfinite([f_left, f_right]).all():
        raise ValueError("Значения функции на концах отрезка должны быть конечными")
    if abs(f_left) <= tolerance:
        return Solution(np.array([left]), [abs(f_left)])
    if abs(f_right) <= tolerance:
        return Solution(np.array([right]), [abs(f_right)])
    if (f_left > 0) == (f_right > 0):
        raise ValueError("Значения функции на концах отрезка должны иметь разные знаки")

    residuals = []
    for _ in range(max_iterations + 1):
        midpoint = left + (right - left) / 2
        value = function(midpoint)
        if not np.isfinite(value):
            raise ConvergenceError("Половинное деление: значение функции не конечно")
        residuals.append(abs(value))
        if residuals[-1] <= tolerance:
            return Solution(np.array([midpoint]), residuals)
        if midpoint in (left, right):
            break
        if (value > 0) == (f_left > 0):
            left, f_left = midpoint, value
        else:
            right = midpoint
    raise ConvergenceError("Половинное деление: не достигнута заданная невязка")


def fixed_point(function, mapping, start, *, tolerance=1e-10, max_iterations=200):
    x = np.asarray(start, dtype=float).copy()
    residuals = []
    for iteration in range(max_iterations + 1):
        residual = np.linalg.norm(function(x), ord=np.inf)
        if not np.isfinite(residual):
            raise ConvergenceError("Простая итерация: невязка не конечна")
        residuals.append(float(residual))
        if residual <= tolerance:
            return Solution(x, residuals)
        if iteration < max_iterations:
            x = np.asarray(mapping(x), dtype=float)
    raise ConvergenceError("Простая итерация: исчерпан лимит итераций")
