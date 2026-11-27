"""
Statistical estimators, token-entropy classifiers, unbiased CKA / mutual-kNN metrics,
and exact symbolic MATH-500 answer verification for the Foundation-Model Scaling Study.
"""

from __future__ import annotations

import math
import re
from typing import Iterable
import numpy as np

# Closed-class English stop/function words for syntactic conditional entropy H(X | U)
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "with", "on", "at", "from", "by",
    "about", "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "should",
    "now", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "would", "could", "ought", "i", "you",
    "he", "she", "it", "we", "they", "them", "their", "theirs", "this", "that",
    "these", "those", "am", "or", "and", "but", "if", "because", "until", "while",
    "its", "our", "us", "let", "since", "thus", "hence", "therefore", "also",
    "however", "moreover", "furthermore", "whether", "which", "who", "whom", "whose",
    "given", "find", "solve", "problem", "derivation", "question", "conclusion",
    "causal", "mechanism", "scientific", "note", "other", "words", "way", "write",
    "enter", "your", "answer", "form", "express", "common", "what", "many", "does",
}

LATEX_LAYOUT_TOKENS = {
    "left", "right", "quad", "qquad", "text", "textbf", "textit", "mathrm", "mathbf",
    "mathcal", "begin", "end", "align", "aligned", "array", "pmatrix", "bmatrix",
    "matrix", "cases", "boxed", "displaystyle", "hspace", "vspace", "newline",
    "item", "enumerate", "itemize",
}

MATH_SYMBOL_WORDS = {
    "frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "infty", "pi", "theta",
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "lambda", "mu",
    "nu", "xi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega", "le", "leq",
    "ge", "geq", "neq", "ne", "approx", "equiv", "sim", "cdot", "times", "div",
    "pm", "mp", "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp",
    "lim", "max", "min", "sup", "inf", "det", "dim", "gcd", "lcm", "mod", "pmod",
    "binom", "choose", "circ", "angle", "triangle", "perp", "parallel", "subset",
    "subseteq", "in", "notin", "cup", "cap", "forall", "exists", "to", "rightarrow",
    "Rightarrow", "iff", "dots", "cdots", "ldots",
}

RELATIONAL_CHARS = set("=+-*/^<>|%&~")
PUNCT_CHARS = set(" \t\r\n.,;:!?()[]{}\"'`\\$_#")


def classify_token_str(tok_str: str) -> str:
    """
    Deterministically partition every BPE token string into:
      - 'syntactic': punctuation, whitespace, LaTeX formatting/delimiters, stop/function words
      - 'symbolic': numbers, variables, algebraic/relational operators, mathematical symbols
      - 'scientific': open-class domain & technical vocabulary
    Here 'semantic' (world-structure I(X; U)) = {'symbolic', 'scientific'}.
    """
    if not tok_str or all(c in PUNCT_CHARS for c in tok_str):
        return "syntactic"

    # Strip leading whitespace/punctuation/backslash to inspect core lexeme
    stripped = tok_str.strip()
    core = stripped.lstrip("\\").strip(".,;:!?()[]{}\"'`$_")
    if not core:
        return "syntactic"

    # Pure digits or number fragments -> symbolic
    if any(c.isdigit() for c in core):
        return "symbolic"

    # Explicit mathematical relational/arithmetic operators -> symbolic
    if any(c in RELATIONAL_CHARS for c in stripped) and not core.isalpha():
        return "symbolic"

    low = core.lower()
    if stripped.startswith("\\"):
        if low in LATEX_LAYOUT_TOKENS:
            return "syntactic"
        if low in MATH_SYMBOL_WORDS:
            return "symbolic"

    if low in STOPWORDS or low in LATEX_LAYOUT_TOKENS:
        return "syntactic"

    # Single-character algebraic variables (e.g., x, y, z, n, k, p, q, G, T) -> symbolic
    if len(core) == 1 and core.isalpha():
        return "symbolic"

    if low in MATH_SYMBOL_WORDS:
        return "symbolic"

    if any(c in RELATIONAL_CHARS for c in stripped):
        return "symbolic"

    return "scientific"


# ---------------------------------------------------------------------------
# Exact Symbolic & Canonical MATH-500 Answer Extractor and Verifier
# ---------------------------------------------------------------------------

def extract_boxed_answer(text: str) -> str | None:
    """Extract the last \\boxed{...} or \\fbox{...} expression handling nested braces."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    cmd_len = 6
    if idx == -1:
        idx = text.rfind("\\fbox")
        cmd_len = 5
    if idx == -1:
        # Fallback: look for 'Answer:' on last line
        m = re.findall(r"(?:final answer is|answer is|answer:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
        return m[-1].strip().rstrip(".") if m else None

    i = idx + cmd_len
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text):
        return None
    if text[i] != "{":
        # e.g. \boxed 9
        m = re.match(r"([^\s$.,]+)", text[i:])
        return m.group(1) if m else None

    depth = 0
    start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return text[start:].strip()


def normalize_math_latex(expr: str | None) -> str:
    """Canonicalize LaTeX formatting while preserving exact mathematical value."""
    if expr is None:
        return ""
    s = expr.strip()
    # Strip surrounding $
    s = s.strip("$").strip()
    # Remove \left, \right, \displaystyle, spacing commands
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:|quad|qquad)\b", "", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    # Normalize \dfrac, \tfrac -> \frac
    s = re.sub(r"\\[dt]frac\b", r"\\frac", s)
    # Strip \text{...}, \mathrm{...}, \mbox{...}, \textbf{...}
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    # Strip trailing units / degree symbol formatting
    s = re.sub(r"\^\{\\circ\}|\^\\circ|\\circ", "", s)
    s = re.sub(r"\b(?:inches|inch|cm|mm|m|ft|feet|degrees|deg|units|cents|dollars)\b", "", s, flags=re.IGNORECASE)
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "")
    # Normalize \frac a b -> \frac{a}{b}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Remove thousands commas inside numbers: 1,000 -> 1000 (careful not to touch tuples (0, 3)!)
    if not (s.startswith("(") and s.endswith(")")):
        s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    # Strip whitespace and trailing punctuation
    s = re.sub(r"\s+", "", s).rstrip(".,")
    # Strip x=... or y=... prefix if target doesn't have '='
    return s


def _latex_to_sympy_str(s: str) -> str:
    """Convert common normalized LaTeX math expressions into Python/SymPy syntax."""
    out = s
    # Convert \frac{a}{b} iteratively for nested fractions
    for _ in range(5):
        out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", out)
    for _ in range(3):
        out = re.sub(r"\\sqrt\[([^{}\[\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", out)
        out = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", out)
    out = out.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    out = out.replace("^", "**")
    out = out.replace("{", "(").replace("}", ")")
    # Implicit multiplication: 2pi -> 2*pi, 3x -> 3*x, )x -> )*x, )( -> )*(
    out = re.sub(r"(\d)([a-zA-Z\(])", r"\1*\2", out)
    out = re.sub(r"(\))([0-9a-zA-Z\(])", r"\1*\2", out)
    return out


def verify_math_answer(pred_raw: str | None, gold_raw: str) -> bool:
    """Exact canonical + symbolic SymPy equivalence verifier for MATH-500."""
    if pred_raw is None:
        return False
    p = normalize_math_latex(pred_raw)
    g = normalize_math_latex(gold_raw)
    if not p:
        return False
    if p == g or p.lower() == g.lower():
        return True
    # Strip leading lhs= if gold has no '='
    if "=" in p and "=" not in g:
        p = p.split("=")[-1]
        if p == g or p.lower() == g.lower():
            return True

    # Handle tuples/ordered pairs elementwise: (3, \frac{\pi}{2})
    if p.startswith("(") and p.endswith(")") and g.startswith("(") and g.endswith(")"):
        p_parts = p[1:-1].split(",")
        g_parts = g[1:-1].split(",")
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(verify_math_answer(pp, gg) for pp, gg in zip(p_parts, g_parts))

    # Symbolic check via SymPy if available (with strict exponent guard + 1s SIGALRM timeout)
    try:
        import signal
        import sympy as sp
        ps = _latex_to_sympy_str(p)
        gs = _latex_to_sympy_str(g)
        # Disallow exponents >= 100 that could hang symbolic polynomial expansion
        if "**" in ps and any(tok.isdigit() and int(tok) >= 100 for tok in re.findall(r"\*\*(\d+)", ps)):
            return False
        local_syms = {ch: sp.Symbol(ch) for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in {"I", "E", "S", "N", "O", "Q", "C"}}
        local_syms.update({"pi": sp.pi, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log, "ln": sp.log, "exp": sp.exp})

        def _timeout_sym(signum, frame):
            raise TimeoutError("sympy simplify timeout")

        old_h = signal.signal(signal.SIGALRM, _timeout_sym)
        signal.alarm(1)
        try:
            ep = sp.sympify(ps, locals=local_syms)
            eg = sp.sympify(gs, locals=local_syms)
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True
            if ep.is_number and eg.is_number:
                if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-7:
                    return True
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_h)
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# Dimension-Bias-Free Representational Alignment Metrics (Unbiased CKA & mKNN)
# ---------------------------------------------------------------------------

def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Unbiased linear CKA estimator (Song et al., 2012; Murphy et al., 2024).
    Unlike standard biased CKA, E[CKA_unbiased(X, Y_perm)] == 0.0 regardless of
    feature dimensions d_X, d_Y, preventing hidden-dimension scaling confounds.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    K = X @ X.T
    L = Y @ Y.T

    def _unbiased_hsic(A: np.ndarray, B: np.ndarray) -> float:
        n = A.shape[0]
        A_tilde = A.copy()
        B_tilde = B.copy()
        np.fill_diagonal(A_tilde, 0.0)
        np.fill_diagonal(B_tilde, 0.0)
        term1 = float(np.sum(A_tilde * B_tilde))
        sum_A = np.sum(A_tilde, axis=1)
        sum_B = np.sum(B_tilde, axis=1)
        term2 = float(np.sum(sum_A) * np.sum(sum_B)) / ((n - 1) * (n - 2))
        term3 = 2.0 * float(np.dot(sum_A, sum_B)) / (n - 2)
        return (term1 + term2 - term3) / (n * (n - 3))

    hsic_xy = _unbiased_hsic(K, L)
    hsic_xx = _unbiased_hsic(K, K)
    hsic_yy = _unbiased_hsic(L, L)
    denom = math.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0)) + 1e-12
    return float(hsic_xy / denom)


def mutual_knn(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """
    Mutual k-nearest-neighbor alignment (Huh et al., ICML 2024 Platonic Representation Hypothesis).
    Random permutation expectation is strictly k / (N - 1) independent of dimension d.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)
    knn_x = np.argpartition(-sim_x, kth=k, axis=1)[:, :k]
    knn_y = np.argpartition(-sim_y, kth=k, axis=1)[:, :k]
    overlaps = [len(set(knn_x[i]).intersection(knn_y[i])) / float(k) for i in range(X.shape[0])]
    return float(np.mean(overlaps))


def permutation_alignment_test(
    X: np.ndarray,
    Y: np.ndarray,
    k: int = 10,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """Fast vectorized 1,000-permutation null distribution for Unbiased CKA & Mutual-kNN."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    obs_cka = unbiased_linear_cka(X, Y)
    obs_mknn = mutual_knn(X, Y, k=k)

    # Precompute centered Gram matrices & kNN sets once so 1,000 permutations run in <50ms!
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    sum_K = np.sum(K, axis=1)
    sum_L = np.sum(L, axis=1)
    tot_K = float(np.sum(sum_K))
    tot_L = float(np.sum(sum_L))

    def _hsic_from_zero_diag(A: np.ndarray, sA: np.ndarray, tA: float, B: np.ndarray, sB: np.ndarray, tB: float) -> float:
        t1 = float(np.sum(A * B))
        t2 = (tA * tB) / ((n - 1) * (n - 2))
        t3 = 2.0 * float(np.dot(sA, sB)) / (n - 2)
        return (t1 + t2 - t3) / (n * (n - 3))

    denom = math.sqrt(
        max(_hsic_from_zero_diag(K, sum_K, tot_K, K, sum_K, tot_K), 0.0)
        * max(_hsic_from_zero_diag(L, sum_L, tot_L, L, sum_L, tot_L), 0.0)
    ) + 1e-12

    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)
    # Binary kNN adjacency matrices (N x N) so permutation mKNN is a fast matrix trace!
    adj_x = np.zeros((n, n), dtype=np.float32)
    adj_y = np.zeros((n, n), dtype=np.float32)
    idx_x = np.argpartition(-sim_x, kth=k, axis=1)[:, :k]
    idx_y = np.argpartition(-sim_y, kth=k, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    adj_x[rows, idx_x] = 1.0
    adj_y[rows, idx_y] = 1.0

    null_cka = np.empty(n_perm, dtype=np.float64)
    null_mknn = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        perm = rng.permutation(n)
        Lp = L[np.ix_(perm, perm)]
        sLp = sum_L[perm]
        null_cka[p_i] = _hsic_from_zero_diag(K, sum_K, tot_K, Lp, sLp, tot_L) / denom
        adj_yp = adj_y[np.ix_(perm, perm)]
        null_mknn[p_i] = float(np.sum(adj_x * adj_yp)) / (n * k)

    # 500-resample bootstrap 95% CI on observed CKA & mKNN
    boot_cka = np.empty(500, dtype=np.float64)
    boot_mknn = np.empty(500, dtype=np.float64)
    for b_i in range(500):
        # Subsample 80% without replacement (preserving zero-diagonal distinct sample pairs!)
        sub = rng.choice(n, size=int(0.8 * n), replace=False)
        boot_cka[b_i] = unbiased_linear_cka(X[sub], Y[sub])
        boot_mknn[b_i] = mutual_knn(X[sub], Y[sub], k=max(3, int(0.8 * k)))

    return {
        "unbiased_cka": obs_cka,
        "cka_ci95": [float(np.percentile(boot_cka, 2.5)), float(np.percentile(boot_cka, 97.5))],
        "cka_null_mean": float(np.mean(null_cka)),
        "cka_null_p95": float(np.percentile(null_cka, 95.0)),
        "cka_null_p99": float(np.percentile(null_cka, 99.0)),
        "cka_p_value": float((np.sum(null_cka >= obs_cka) + 1.0) / (n_perm + 1.0)),
        "mutual_knn": obs_mknn,
        "mknn_ci95": [float(np.percentile(boot_mknn, 2.5)), float(np.percentile(boot_mknn, 97.5))],
        "mknn_chance": float(k / (n - 1.0)),
        "mknn_null_p95": float(np.percentile(null_mknn, 95.0)),
        "mknn_p_value": float((np.sum(null_mknn >= obs_mknn) + 1.0) / (n_perm + 1.0)),
    }


def bootstrap_mean_ci(values: Iterable[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.mean(arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
