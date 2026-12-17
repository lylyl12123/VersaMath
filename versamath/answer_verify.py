"""Final-answer equivalence checks adapted from the original experiment."""

import ast
import operator
import re
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy import FiniteSet, Interval, Union, oo
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    standard_transformations,
    stringify_expr,
)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

LOCAL_DICT = {
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
    "Infinity": sp.oo,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "Abs": sp.Abs,
}

LATEX_FUNC_REPLACEMENTS = {
    "\\arcsin": "asin",
    "\\arccos": "acos",
    "\\arctan": "atan",
    "\\sinh": "sinh",
    "\\cosh": "cosh",
    "\\tanh": "tanh",
    "\\log": "log",
    "\\ln": "ln",
    "\\sin": "sin",
    "\\cos": "cos",
    "\\tan": "tan",
    "\\exp": "exp",
}


# ========= 1. 通用文本归一化 =========
def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()

    s = s.replace("$", "")
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\[", "").replace("\\]", "")
    s = s.replace("\\left", "").replace("\\right", "")

    # 常见 LaTeX 空白/换行命令
    s = s.replace("\\\\", " ")
    for token in ("\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "\\ "):
        s = s.replace(token, " ")
    s = re.sub(r"\\(?=[\s,;])", "", s)

    s = s.replace("∪", "\\cup")
    s = re.sub(r"\bU\b", r"\\cup", s)

    s = s.replace("（", "(").replace("）", ")")
    s = s.replace("【", "[").replace("】", "]")
    s = s.replace("，", ",").replace("：", ":").replace("；", ";")
    s = s.replace("∞", "inf")
    s = s.replace("π", "pi")
    s = s.replace("°", "\\circ")
    s = s.replace("\\pi", "pi")
    s = s.replace("×", "*")
    s = s.replace("−", "-")
    s = s.replace("·", "*")
    s = s.replace("\\cdot", "*")
    s = s.replace("\\times", "*")

    s = s.replace("\\infty", "inf")
    s = s.replace("+\\infty", "+inf")
    s = s.replace("-\\infty", "-inf")
    s = s.replace("^", "**")

    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_brace_content(s: str, lbrace_idx: int) -> Tuple[str, int]:
    if lbrace_idx < 0 or lbrace_idx >= len(s) or s[lbrace_idx] != "{":
        raise ValueError("extract_brace_content expects '{' at lbrace_idx")
    depth = 1
    i = lbrace_idx + 1
    start = i
    while i < len(s) and depth > 0:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        raise ValueError("unbalanced braces")
    return s[start:i - 1], i


# ========= 2. 抽取 boxed 最终答案 =========
def extract_boxed_answer(text: str) -> str:
    if text is None:
        return ""
    text = str(text)

    matches = list(re.finditer(r"\\boxed\s*{", text))
    if not matches:
        return text.strip()

    # 从后往前找，优先取最后一个“合法闭合”的 boxed
    for m in reversed(matches):
        start = m.end() - 1
        try:
            content, _ = extract_brace_content(text, start)
            return content.strip()
        except ValueError:
            continue

    # 如果所有 boxed 都是坏的，就退化为原文本，不要抛异常
    return text.strip()


# ========= 3. 选择题比较 =========
def normalize_choice(ans: str) -> str:
    ans = normalize_text(ans).upper()
    m = re.search(r"\b([A-D])\b", ans)
    if m:
        return m.group(1)
    m = re.search(r"([A-D])", ans)
    if m:
        return m.group(1)
    return ans.strip()


def compare_choice(pred: str, gold: str) -> bool:
    return normalize_choice(pred) == normalize_choice(gold)


# ========= 4. 判断题比较 =========
TRUE_SET = {"true", "t", "yes", "对", "正确", "成立", "是"}
FALSE_SET = {"false", "f", "no", "错", "错误", "不成立", "否"}


def normalize_boolean(ans: str) -> Optional[bool]:
    s = normalize_text(ans).lower().strip("。.;；,， ")
    if s in TRUE_SET:
        return True
    if s in FALSE_SET:
        return False
    for x in FALSE_SET:
        if x in s:
            return False
    for x in TRUE_SET:
        if x in s:
            return True
    return None


def compare_boolean(pred: str, gold: str) -> bool:
    p = normalize_boolean(pred)
    g = normalize_boolean(gold)
    return (p is not None) and (g is not None) and (p == g)


# ========= 5. 数学预处理 =========
def strip_latex_text_cmd(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("\\text", i):
            j = i + len("\\text")
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                content, end = extract_brace_content(s, j)
                out.append(content)
                i = end
            else:
                out.append(s[i])
                i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def strip_latex_delimiters(s: str) -> str:
    return s.replace("\\left", "").replace("\\right", "")


def normalize_latex_functions(s: str) -> str:
    for src in sorted(LATEX_FUNC_REPLACEMENTS, key=len, reverse=True):
        s = s.replace(src, LATEX_FUNC_REPLACEMENTS[src])
    return s


def read_latex_token(s: str, i: int) -> Tuple[str, int]:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if i >= n:
        raise ValueError("read_latex_token: unexpected end")

    start = i
    if s[i] in "+-":
        i += 1
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            raise ValueError("read_latex_token: only sign found")

    if s[i] == "{":
        content, end = extract_brace_content(s, i)
        return content, end

    if s[i] == "(":
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            if s[j] == "(":
                depth += 1
            elif s[j] == ")":
                depth -= 1
            j += 1
        return s[start:j], j

    if s[i] == "[":
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
            j += 1
        return s[start:j], j

    if s[i] == "\\":
        j = i + 1
        while j < n and s[j].isalpha():
            j += 1
        if j == i + 1:
            return s[start:i + 1], i + 1
        return s[start:j], j

    j = i
    while j < n and (s[j].isalnum() or s[j] == "_"):
        j += 1
    if j == i:
        return s[start:i + 1], i + 1
    return s[start:j], j


def read_one_atom(s: str, i: int) -> Tuple[str, int]:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if i >= n:
        raise ValueError("read_one_atom: unexpected end")
    if s[i] == "{":
        content, end = extract_brace_content(s, i)
        return content, end
    if s[i] == "(":
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            if s[j] == "(":
                depth += 1
            elif s[j] == ")":
                depth -= 1
            j += 1
        return s[i:j], j
    if s[i] == "[":
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
            j += 1
        return s[i:j], j
    if s[i] == "\\":
        j = i + 1
        while j < n and s[j].isalpha():
            j += 1
        return s[i:j], j
    return s[i], i + 1


def read_full_token(s: str, i: int) -> Tuple[str, int]:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if i >= n:
        raise ValueError("read_full_token: unexpected end")
    if s[i] == "{":
        content, end = extract_brace_content(s, i)
        return content, end
    if s[i] == "\\":
        j = i + 1
        while j < n and s[j].isalpha():
            j += 1
        return s[i:j], j
    j = i
    while j < n and (s[j].isalnum() or s[j] == "_"):
        j += 1
    return s[i:j], j


def convert_latex_sqrt(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("\\sqrt", i):
            j = i + len("\\sqrt")
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                content, end = extract_brace_content(s, j)
                out.append(f"sqrt({content})")
                i = end
            else:
                token, end = read_latex_token(s, j)
                out.append(f"sqrt({token})")
                i = end
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def convert_plain_sqrt_calls(s: str) -> str:
    s = re.sub(r'(?<=[A-Za-z0-9_\)])sqrt', r'*sqrt', s)
    s = re.sub(r'(?<![A-Za-z0-9_])sqrt(?!\s*\()([A-Za-z0-9_]+)', r'sqrt(\1)', s)
    return s


def convert_unicode_sqrt(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "√":
            j = i + 1
            while j < n and s[j].isspace():
                j += 1
            if j >= n:
                out.append("sqrt")
                i += 1
                continue
            if s[j] == "(":
                depth = 1
                k = j + 1
                while k < n and depth > 0:
                    if s[k] == "(":
                        depth += 1
                    elif s[k] == ")":
                        depth -= 1
                    k += 1
                out.append(f"sqrt({s[j + 1:k - 1]})")
                i = k
                continue
            if s[j] == "{":
                content, end = extract_brace_content(s, j)
                out.append(f"sqrt({content})")
                i = end
                continue
            token, end = read_latex_token(s, j)
            out.append(f"sqrt({token})")
            i = end
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def convert_all_fracs(s: str) -> str:
    i = 0
    out: List[str] = []
    n = len(s)
    while i < n:
        frac_cmd = None
        for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
            if s.startswith(cmd, i):
                frac_cmd = cmd
                break
        if frac_cmd is None:
            out.append(s[i])
            i += 1
            continue
        j = i + len(frac_cmd)
        if j < n and s[j] == "{":
            num, j = read_full_token(s, j)
            den, j = read_full_token(s, j)
        else:
            num, j = read_one_atom(s, j)
            den, j = read_one_atom(s, j)
        out.append(f"(({num})/({den}))")
        i = j
    return "".join(out)


def convert_exponent_braces(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("**{", i):
            content, end = extract_brace_content(s, i + 2)
            out.append("**(" + content + ")")
            i = end
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def convert_ratio_colon(s: str) -> str:
    parts: List[str] = []
    cur: List[str] = []
    depth_paren = depth_brack = depth_brace = 0
    for ch in s:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if ch == ":" and depth_paren == depth_brack == depth_brace == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    if len(parts) <= 1:
        return s
    expr = parts[0]
    for p in parts[1:]:
        expr = f"(({expr})/({p}))"
    return expr


def convert_degree_to_radian(s: str) -> str:
    s = s.replace("\\circ", "deg_marker")
    patterns = [
        (r'(\d+(?:\.\d+)?)\s*(?:\*\*)?\s*deg_marker', r'((\1)*pi/180)'),
        (r'([A-Za-z_][A-Za-z0-9_]*)\s*(?:\*\*)?\s*deg_marker', r'((\1)*pi/180)'),
        (r'(\([^()]+\))\s*(?:\*\*)?\s*deg_marker', r'((\1)*pi/180)'),
    ]
    for pat, rep in patterns:
        s = re.sub(pat, rep, s)
    return s


def insert_explicit_mul_for_constants(s: str) -> str:
    s = re.sub(r'(?<![A-Za-z0-9_])pi(?=[A-Za-z_(])', 'pi*', s)
    s = re.sub(r'(?<![A-Za-z0-9_])E(?=[A-Za-z_(])', 'E*', s)
    return s


def preprocess_math_text(expr: str, convert_degree: bool = True) -> str:
    s = normalize_text(expr)
    s = re.sub(r"^(答案|最终答案|故答案为|故|所以答案为|因此答案为)\s*[:：]?\s*", "", s)
    s = strip_latex_text_cmd(s)
    s = strip_latex_delimiters(s)
    s = normalize_latex_functions(s)
    s = convert_latex_sqrt(s)
    s = convert_unicode_sqrt(s)
    s = convert_plain_sqrt_calls(s)
    s = convert_all_fracs(s)
    s = convert_exponent_braces(s)
    if convert_degree:
        s = convert_degree_to_radian(s)
    s = convert_ratio_colon(s)
    s = insert_explicit_mul_for_constants(s)
    return s.strip()


_NUMBERS = {"Integer": sp.Integer, "Float": sp.Float, "Number": sp.Number}
_CONSTRUCTORS = {**_NUMBERS, "Symbol": sp.Symbol, "factorial": sp.factorial}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}


def _read_math_node(node):
    """Interpret the arithmetic subset of SymPy's transformed expression."""
    if isinstance(node, ast.Name) and node.id in LOCAL_DICT:
        value = LOCAL_DICT[node.id]
        if not callable(value):
            return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _read_math_node(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _read_math_node(node.left), _read_math_node(node.right)
        if isinstance(node.op, ast.Pow) and right.is_number and abs(complex(right)) > 1000:
            raise ValueError("Exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            literal = str(node.args[0].value)
            if name == "Symbol" and re.fullmatch(r"[A-Za-z]{1,16}", literal):
                return sp.Symbol(literal)
            if name in _NUMBERS and re.fullmatch(r"\d*\.?\d+(?:[eE][+-]?\d{1,3})?", literal):
                return _NUMBERS[name](literal)
        if name == "factorial" and len(node.args) == 1:
            value = _read_math_node(node.args[0])
            if value.is_Integer and 0 <= value <= 500:
                return sp.factorial(value)
        fn = LOCAL_DICT.get(name)
        if callable(fn) and 1 <= len(node.args) <= 2:
            return fn(*(_read_math_node(a) for a in node.args))
    raise ValueError("Unsupported expression")


def _parse_math(text: str):
    # Model answers are untrusted. Keep implicit multiplication and LaTeX
    # normalization, but never evaluate model-supplied Python code.
    if len(text) > 512 or not re.fullmatch(r"[A-Za-z0-9.()+*/^!, \t-]+", text):
        raise ValueError("Invalid expression")
    text = re.sub(r"\b(ln|log|sin|cos|tan)(\d+)\b", r"\1(\2)", text)
    text = re.sub(r"(?<=\d)(ln|log|sin|cos|tan)(\d+)\b", r"\1(\2)", text)
    code = stringify_expr(text, LOCAL_DICT.copy(), _CONSTRUCTORS.copy(), TRANSFORMS)
    tree = ast.parse(code.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("Expression too complex")
    return _read_math_node(tree.body)


# ========= 6. 表达式 / 数值比较 =========
def extract_rightmost_expr_from_equation(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    parts: List[str] = []
    cur: List[str] = []
    depth_paren = depth_brack = depth_brace = 0
    for ch in s:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if ch == "=" and depth_paren == depth_brack == depth_brace == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts[-1] if len(parts) > 1 else s


def parse_sympy_expr(expr: str):
    s = preprocess_math_text(expr)
    s = s.strip().strip("。.;；,， ")
    return _parse_math(s)


def strip_degree_symbol(expr: str) -> str:
    s = normalize_text(expr)
    s = s.replace("\\circ", "")
    s = s.replace("**", "")
    return s.strip()


def maybe_parse_as_degree_expr(expr: str):
    s = preprocess_math_text(expr, convert_degree=False)
    s = s.replace("\\circ", "")
    s = re.sub(r'(?<![A-Za-z0-9_])pi(?![A-Za-z0-9_])', '(180)', s)
    s = s.strip().strip("。.;；,， ")
    return _parse_math(s)


def compare_degree_expr(pred: str, gold: str) -> bool:
    try:
        p = maybe_parse_as_degree_expr(pred)
        g = maybe_parse_as_degree_expr(gold)
        if sp.simplify(p - g) == 0:
            return True
        return abs(float(sp.N(p)) - float(sp.N(g))) < 1e-8
    except Exception:
        return False


def compare_expr_basic(pred: str, gold: str) -> bool:
    try:
        p = parse_sympy_expr(pred)
        g = parse_sympy_expr(gold)
        if sp.simplify(p - g) == 0:
            return True
        return abs(float(sp.N(p)) - float(sp.N(g))) < 1e-8
    except Exception:
        return False


def compare_expr(pred: str, gold: str) -> bool:
    if compare_expr_basic(pred, gold):
        return True
    pred_str = str(pred)
    gold_str = str(gold)
    pred_has_deg = "\\circ" in pred_str or "°" in pred_str
    gold_has_deg = "\\circ" in gold_str or "°" in gold_str
    pred_has_pi = "pi" in normalize_text(pred_str).lower()
    gold_has_pi = "pi" in normalize_text(gold_str).lower()
    if pred_has_deg or gold_has_deg or (pred_has_pi ^ gold_has_pi):
        if compare_degree_expr(pred, gold):
            return True
    if pred_has_deg or gold_has_deg:
        if compare_expr_basic(strip_degree_symbol(pred), strip_degree_symbol(gold)):
            return True
    return False


def split_top_level_semicolon(s: str) -> List[str]:
    if s is None:
        return []
    s = str(s).strip()
    parts: List[str] = []
    cur: List[str] = []
    depth_paren = depth_brack = depth_brace = 0
    for ch in s:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if ch == ";" and depth_paren == depth_brack == depth_brace == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def normalize_expr_semicolon_parts(s: str) -> str:
    parts = split_top_level_semicolon(s)
    if not parts:
        return extract_rightmost_expr_from_equation(s)
    return ";".join(extract_rightmost_expr_from_equation(x) for x in parts)


def compare_semicolon_answers(pred: str, gold: str, single_compare_fn) -> bool:
    gold_parts = split_top_level_semicolon(gold)
    pred_parts = split_top_level_semicolon(pred)
    if len(gold_parts) <= 1:
        return single_compare_fn(pred, gold)
    if len(pred_parts) != len(gold_parts):
        return False
    used = [False] * len(pred_parts)
    for g in gold_parts:
        matched = False
        for i, p in enumerate(pred_parts):
            if used[i]:
                continue
            if single_compare_fn(p, g):
                used[i] = True
                matched = True
                break
        if not matched:
            return False
    return True


# ========= 7. 等式比较（equal 类型） =========
def split_top_level_equal(s: str) -> Optional[Tuple[str, str]]:
    if s is None:
        return None
    s = str(s).strip()
    pos: List[int] = []
    depth_paren = depth_brack = depth_brace = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "=" and depth_paren == depth_brack == depth_brace == 0:
            pos.append(i)
    if len(pos) != 1:
        return None
    k = pos[0]
    lhs = s[:k].strip()
    rhs = s[k + 1:].strip()
    if not lhs or not rhs:
        return None
    return lhs, rhs


def parse_equal_sides(expr: str) -> Optional[Tuple[Any, Any]]:
    s = preprocess_math_text(expr)
    s = s.strip().strip("。.;；,， ")
    splitted = split_top_level_equal(s)
    if splitted is None:
        return None
    lhs_raw, rhs_raw = splitted
    lhs = _parse_math(lhs_raw)
    rhs = _parse_math(rhs_raw)
    return lhs, rhs


def are_constant_multiples(expr1: Any, expr2: Any) -> bool:
    expr1 = sp.expand(sp.simplify(expr1))
    expr2 = sp.expand(sp.simplify(expr2))
    if expr1 == 0 and expr2 == 0:
        return True
    if expr1 == 0 or expr2 == 0:
        return False

    symbols = sorted(expr1.free_symbols | expr2.free_symbols, key=lambda x: x.sort_key())
    if not symbols:
        ratio = sp.simplify(expr1 / expr2)
        return ratio != 0 and len(getattr(ratio, "free_symbols", set())) == 0

    try:
        p1 = sp.Poly(expr1, *symbols, extension=True)
        p2 = sp.Poly(expr2, *symbols, extension=True)
        d1 = p1.as_dict()
        d2 = p2.as_dict()
        monoms = sorted(set(d1) | set(d2))
        ratio = None
        for monom in monoms:
            c1 = sp.simplify(d1.get(monom, 0))
            c2 = sp.simplify(d2.get(monom, 0))
            if c1 == 0 and c2 == 0:
                continue
            if c1 == 0 or c2 == 0:
                return False
            cur_ratio = sp.simplify(c1 / c2)
            if cur_ratio == 0:
                return False
            if ratio is None:
                ratio = cur_ratio
            elif sp.simplify(cur_ratio - ratio) != 0:
                return False
        return ratio is not None
    except Exception:
        trial_values = [(1, 2, 3, 4), (2, -1, 3, -2), (-1, 1, 2, 5)]
        ratio_val = None
        for vals in trial_values:
            subs = {sym: vals[i] if i < len(vals) else i + 1 for i, sym in enumerate(symbols)}
            v1 = complex(sp.N(expr1.subs(subs)))
            v2 = complex(sp.N(expr2.subs(subs)))
            if abs(v1) < 1e-9 and abs(v2) < 1e-9:
                continue
            if abs(v1) < 1e-9 or abs(v2) < 1e-9:
                return False
            cur_ratio = v1 / v2
            if ratio_val is None:
                ratio_val = cur_ratio
            elif abs(cur_ratio - ratio_val) > 1e-8:
                return False
        return ratio_val is not None


def compare_equal(pred: str, gold: str) -> bool:
    try:
        pred_pair = parse_equal_sides(pred)
        gold_pair = parse_equal_sides(gold)
        if pred_pair is None or gold_pair is None:
            return False
        p_lhs, p_rhs = pred_pair
        g_lhs, g_rhs = gold_pair
        s1 = sp.expand(p_lhs - p_rhs)
        s2 = sp.expand(g_lhs - g_rhs)
        if sp.simplify(s1 - s2) == 0:
            return True
        return are_constant_multiples(s1, s2)
    except Exception:
        return False


# ========= 8. 集合 / 区间比较 =========
def split_top_level_union(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth_paren = depth_bracket = depth_brace = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if s[i:i + 4] == "\\cup" and depth_paren == depth_bracket == depth_brace == 0:
            parts.append("".join(cur).strip())
            cur = []
            i += 4
            continue
        cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def parse_bound(x: str):
    x = x.strip().replace("+inf", "inf")
    if x in {"inf", "+inf"}:
        return oo
    if x == "-inf":
        return -oo
    return sp.simplify(parse_sympy_expr(x))


def parse_interval_piece(piece: str):
    piece = piece.strip()
    if len(piece) < 2:
        raise ValueError(f"非法区间: {piece}")
    left_open = piece[0] == "("
    right_open = piece[-1] == ")"
    body = piece[1:-1]
    comma_idx = None
    depth = 0
    for i, ch in enumerate(body):
        if ch in "([{" :
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            comma_idx = i
            break
    if comma_idx is None:
        raise ValueError(f"区间内部无法切分: {piece}")
    a = body[:comma_idx].strip()
    b = body[comma_idx + 1:].strip()
    return Interval(parse_bound(a), parse_bound(b), left_open=left_open, right_open=right_open)


def parse_finiteset_piece(piece: str):
    piece = piece.strip()
    body = piece[1:-1].strip()
    if not body:
        return FiniteSet()
    elems: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            elems.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        elems.append("".join(cur).strip())
    vals = [sp.simplify(parse_sympy_expr(x)) for x in elems]
    return FiniteSet(*vals)


def parse_set_object(s: str):
    s = preprocess_math_text(s)
    parts = split_top_level_union(s)
    objs = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if (part.startswith("(") or part.startswith("[")) and (part.endswith(")") or part.endswith("]")):
            objs.append(parse_interval_piece(part))
        elif part.startswith("{") and part.endswith("}"):
            objs.append(parse_finiteset_piece(part))
        else:
            objs.append(FiniteSet(sp.simplify(parse_sympy_expr(part))))
    if not objs:
        raise ValueError(f"无法解析集合/区间: {s}")
    res = objs[0]
    for obj in objs[1:]:
        res = Union(res, obj)
    return sp.simplify(res)


def compare_set(pred: str, gold: str) -> bool:
    try:
        p = parse_set_object(pred)
        g = parse_set_object(gold)
        return sp.simplify(p) == sp.simplify(g)
    except Exception:
        return False


# ========= 9. gold 自动判型 =========
def is_wrapped_set_like(s: str) -> bool:
    if not s:
        return False
    s = s.strip()
    if len(s) < 2:
        return False
    if s[0] == "{" and s[-1] == "}":
        return True
    if "\\cup" in s or "∪" in s:
        return True
    if s[0] in "([" and s[-1] in ")]":
        body = s[1:-1]
        depth_paren = depth_brack = depth_brace = 0
        for ch in body:
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren -= 1
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack -= 1
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "," and depth_paren == depth_brack == depth_brace == 0:
                return True
    return False


def contains_top_level_equal(s: str) -> bool:
    depth_paren = depth_brack = depth_brace = 0
    for ch in s:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "=" and depth_paren == depth_brack == depth_brace == 0:
            return True
    return False


def infer_answer_type_from_gold(gold: str) -> str:
    gold_final = extract_boxed_answer(gold)
    s = normalize_text(gold_final).strip()
    s_lower = s.lower().strip("。.;；,， ")
    if re.fullmatch(r"[A-Z]", s):
        return "choice"
    if s_lower in {"true", "false"}:
        return "boolean"
    if is_wrapped_set_like(s):
        return "set"
    if contains_top_level_equal(s):
        return "equal"
    return "expr"


# ========= 10. 统一入口 =========
def compare_answer(pred: str, gold: str, qtype: Optional[str] = None) -> Dict[str, Any]:
    pred_final = extract_boxed_answer(pred)
    gold_final = extract_boxed_answer(gold)
    if qtype is None:
        qtype = infer_answer_type_from_gold(gold_final)

    if qtype == "choice":
        ok = compare_choice(pred_final, gold_final)
    elif qtype == "boolean":
        ok = compare_boolean(pred_final, gold_final)
    elif qtype == "expr":
        pred_final = normalize_expr_semicolon_parts(pred_final)
        gold_final = normalize_expr_semicolon_parts(gold_final)
        ok = compare_semicolon_answers(pred_final, gold_final, compare_expr)
    elif qtype == "set":
        ok = compare_set(pred_final, gold_final)
    elif qtype == "equal":
        ok = compare_semicolon_answers(pred_final, gold_final, compare_equal)
    else:
        raise ValueError(f"未知题型: {qtype}")

    return {
        "correct": ok,
        "pred_extracted": pred_final,
        "gold_extracted": gold_final,
        "type": qtype,
    }
