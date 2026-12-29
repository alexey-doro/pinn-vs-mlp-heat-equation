"""Initial-condition profiles.

Every solution is u(x,t) = sum_n c_n exp(-nu (n pi/L)^2 t) sin(n pi x / L),
where c_n are the sine coefficients of u0 on [0, L].

To add a profile: write one function u0(x, L) and register it in PROFILES.
Pass `explicit=` (a function L -> {n: c_n}) if the coefficients are known exactly;
otherwise they are computed numerically (Simpson rule, >= 20000 nodes).
"""
import ast
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


# ---------------------------------------------------------------- safe parser (no eval/exec)
_FUNCS = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}
_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_UNOPS = {ast.UAdd: np.positive, ast.USub: np.negative}
_NAMES = ("x", "L", "pi")


class UnsafeExpressionError(ValueError):
    pass


def _check(node):
    """Whitelist walk: numbers, x, L, pi, + - * / **, unary +/-, sin cos exp sqrt abs."""
    if isinstance(node, ast.Expression):
        _check(node.body)
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        _check(node.left); _check(node.right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        _check(node.operand)
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        pass
    elif isinstance(node, ast.Name) and node.id in _NAMES:
        pass
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
          and len(node.args) == 1 and not node.keywords):
        _check(node.args[0])
    else:
        raise UnsafeExpressionError(f"disallowed element in expression: {ast.dump(node)[:80]}")


def _evaluate(node, env):
    """Own tree evaluator on numpy float64 arrays (constants become float64: no big-int blow-up)."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, env)
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        return _UNOPS[type(node.op)](_evaluate(node.operand, env))
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_evaluate(node.left, env), _evaluate(node.right, env))
    if isinstance(node, ast.Call):
        return _FUNCS[node.func.id](_evaluate(node.args[0], env))
    raise UnsafeExpressionError("unreachable")


def parse_expression(expr):
    """Return f(x, L) for a validated expression string; raises UnsafeExpressionError otherwise."""
    if not isinstance(expr, str) or not expr.strip():
        raise UnsafeExpressionError("empty expression")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise UnsafeExpressionError(f"syntax error: {e}") from e
    _check(tree)

    def f(x, L):
        x = np.asarray(x, dtype=np.float64)
        with np.errstate(all="ignore"):
            val = _evaluate(tree, {"x": x, "L": np.float64(L), "pi": np.float64(np.pi)})
        return np.broadcast_to(np.asarray(val, dtype=np.float64), x.shape).copy()
    return f


# ---------------------------------------------------------------- registry
@dataclass
class Profile:
    name: str
    u0: Callable                       # u0(x, L) -> array
    explicit: Optional[Callable] = None  # L -> {n: c_n}, or None (numerical coefficients)


PROFILES = {
    "A": Profile("A", lambda x, L: np.sin(np.pi * x / L), lambda L: {1: 1.0}),
    "B": Profile("B", lambda x, L: np.sin(np.pi * x / L) + 0.4 * np.sin(3 * np.pi * x / L),
                 lambda L: {1: 1.0, 3: 0.4}),
    "high_harmonic": Profile("high_harmonic",
                             lambda x, L: np.sin(np.pi * x / L) + 0.1 * np.sin(24 * np.pi * x / L),
                             lambda L: {1: 1.0, 24: 0.1}),
    "parabola": Profile("parabola", lambda x, L: x * (L - x)),
}


def get_profile(name, ic_expr=""):
    if name == "custom":
        return Profile("custom", parse_expression(ic_expr))
    if name not in PROFILES:
        raise KeyError(f"unknown profile '{name}'; known: {sorted(PROFILES)} + 'custom'")
    return PROFILES[name]


def numeric_coefficients(u0, L, K_max, n_nodes=None):
    """c_n = (2/L) int_0^L u0(x) sin(n pi x/L) dx, n = 1..K_max, Simpson rule on a fine grid."""
    n_nodes = n_nodes or max(20000, 20 * K_max)
    n_nodes += (n_nodes % 2 == 0)                     # Simpson needs an odd number of nodes
    x = np.linspace(0.0, L, n_nodes)
    h = L / (n_nodes - 1)
    w = np.ones(n_nodes); w[1:-1:2] = 4.0; w[2:-1:2] = 2.0; w *= h / 3.0
    f = u0(x, L) * w
    c = np.empty(K_max)
    for lo in range(0, K_max, 100):                    # blocks keep memory small
        n = np.arange(lo + 1, min(lo + 100, K_max) + 1)
        c[lo:lo + len(n)] = (2.0 / L) * (np.sin(np.pi * np.outer(n, x) / L) @ f)
    return c
