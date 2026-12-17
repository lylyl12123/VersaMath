"""Answer extraction and LaTeX-aware JSON parsing from the experiment scripts."""

import json
import re
from typing import Any, Dict, Optional


def extract_brace_content(text: str, start_idx: int) -> Optional[str]:
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    out: List[str] = []
    for i in range(start_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
            out.append(ch)
        else:
            out.append(ch)
    return None


def _extract_plain_final_answer_tail(tail: str) -> str:
    tail = str(tail or "").strip()
    if not tail:
        return ""

    out: List[str] = []
    for i, ch in enumerate(tail):
        prev_ch = tail[i - 1] if i > 0 else ""
        next_ch = tail[i + 1] if i + 1 < len(tail) else ""

        if ch in "\r\n":
            break
        if ch in "。；;":
            break
        if ch in ".,，":
            # 保留小数点 / 数字中的逗号，例如 3.14, 1,234
            if prev_ch.isdigit() and next_ch.isdigit():
                out.append(ch)
                continue
            break

        out.append(ch)

    return "".join(out).strip().strip(" \t\r\n:：")


def extract_final_answer(raw_response: str) -> Dict[str, Any]:
    if raw_response is None:
        return {"success": False, "pred": "", "method": "none", "error": "raw_response is None"}

    text = str(raw_response).strip()
    final_matches = list(re.finditer(r"Final\s*Answer\s*[:：]", text, flags=re.IGNORECASE))
    if final_matches:
        last_match = final_matches[-1]
        tail = text[last_match.end():]
        boxed_match = re.search(r"\\boxed\s*{", tail)
        if boxed_match:
            brace_pos = boxed_match.end() - 1
            content = extract_brace_content(tail, brace_pos)
            if content is not None:
                return {"success": True, "pred": content.strip(), "method": "finalanswer_boxed", "error": None}

        plain_pred = _extract_plain_final_answer_tail(tail)
        if plain_pred:
            return {"success": True, "pred": plain_pred, "method": "finalanswer_plain", "error": None}

    boxed_matches = list(re.finditer(r"\\boxed\s*{", text))
    if boxed_matches:
        last_box = boxed_matches[-1]
        brace_pos = last_box.end() - 1
        content = extract_brace_content(text, brace_pos)
        if content is not None:
            return {"success": True, "pred": content.strip(), "method": "last_boxed", "error": None}

    return {
        "success": False,
        "pred": "",
        "method": "none",
        "error": "未找到 Final Answer/FinalAnswer 后的答案，且未找到任何 \\boxed{...}",
    }


def strip_solution_markers(raw_response: str) -> str:
    text = raw_response.strip()
    text = re.sub(
        r"^\s*(?:【\s*(?:Solution|解答|解析|证明|思路)\s*】|\[\s*Solution\s*\]|Solution[:：]?)\s*\n?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\n*\s*FinalAnswer\s*:\s*\\boxed\{.*?\}\s*$",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return text.strip()


def collect_introduce_text_from_extraction(extraction: Dict[str, Any]) -> str:
    segments = extraction.get("introduce_segments", []) or []
    texts: List[str] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = seg.get("text", "")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return "\n".join(texts).strip()


LATEX_CMDS_AT_RISK = {
    "b": frozenset({
        "beta", "begin", "bar", "binom", "bf", "big", "bigg", "biggl", "biggr",
        "bigcup", "bigcap", "bigoplus", "bigotimes", "bmod", "boldsymbol", "bot",
        "bullet", "because", "between", "backslash", "boxed", "brace", "bracket",
        "binomial", "bigl", "bigr", "bigtriangleup", "bowtie", "breve", "bm",
    }),
    "f": frozenset({
        "frac", "forall", "fbox", "flat", "frown", "fill", "footnotesize",
        "frac12", "fnsymbol", "fcolorbox",
    }),
    "n": frozenset({
        "nabla", "neq", "ne", "nu", "not", "notin", "nonumber", "nolimits",
        "norm", "nsubseteq", "nsupseteq", "nearrow", "nwarrow", "newline",
        "nmid", "ni", "neg", "nparallel", "ncong", "nexists", "newcommand",
        "nrightarrow", "nleftarrow", "nless", "ngtr", "nleq", "ngeq",
    }),
    "r": frozenset({
        "right", "rho", "rangle", "rfloor", "rceil", "rightarrow",
        "rightleftharpoons", "rm", "ref", "root", "rvert", "rVert", "rbrace",
        "rbrack", "raise", "ratio", "reflectbox", "rlap",
    }),
    "t": frozenset({
        "theta", "times", "to", "tan", "tanh", "text", "tfrac", "triangle",
        "triangleq", "tilde", "top", "therefore", "textbf", "textit", "textrm",
        "textstyle", "textcolor", "tau", "tbinom", "trianglelefteq", "twoheadrightarrow",
    }),
    "u": frozenset({
        "underline", "uparrow", "underbrace", "underset", "upsilon", "up",
        "unlhd", "uplus", "ulcorner", "urcorner", "updownarrow", "upharpoonright",
    }),
}


def extract_json_from_text(text: str) -> dict:
    """
    尝试从模型返回文本中提取 JSON。
    支持：
    1. 纯 JSON
    2. ```json ... ``` / ``` ... ``` 包裹
    3. 普通文本中嵌一个 JSON 对象
    4. 自动修复字符串中的 LaTeX 反斜杠，避免 \\( \\) \\frac 等导致 json.loads 失败
    """
    text = text.strip()

    def try_load_json(s: str):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None

    def repair_json_string_content(s: str) -> str:
        result = []
        in_string = False
        escape = False
        i = 0
        n = len(s)
        def is_json_escape(ch: str, i: int) -> bool:
            """判断 s[i] 处的 \\<ch> 是真的 JSON 转义，还是一个 LaTeX 命令。

            历史 bug：这里曾无条件放行 bfnrtu，于是首字母恰好落在这几个字母上的
            LaTeX 命令被交给 json.loads 解成控制字符，公式被静默摧毁：
                \\frac  -> U+000C + "rac"      \\right -> U+000D + "ight"
                \\theta -> U+0009 + "heta"     \\beta  -> U+0008 + "eta"
                \\nabla -> U+000A + "abla"（普通换行，肉眼不可见）
            而 \\alpha \\sum \\int 因首字母不在集合中反而安然无恙。
            """
            if ch in '"\\/':
                return True
            if ch not in "bfnrtu":
                return False
            # \\uXXXX：后接四位十六进制才是真正的 unicode 转义
            if ch == "u" and re.match(r"[0-9a-fA-F]{4}", s[i + 1 : i + 5]):
                return True
            j = i + 1
            while j < n and s[j].isascii() and s[j].islower():
                j += 1
            run = s[i + 1 : j]
            if ch + run in LATEX_CMDS_AT_RISK.get(ch, frozenset()):
                return False  # 命中白名单，确定是 LaTeX
            # 未知命令的兜底：后接 3 个以上小写字母，按 LaTeX 处理更安全。
            # \\n 不走这条 —— 真换行后面接英文单词太常见，只认白名单。
            if ch != "n" and len(run) >= 3:
                return False
            return True

        while i < n:
            ch = s[i]

            if not in_string:
                result.append(ch)
                if ch == '"':
                    in_string = True
                i += 1
                continue

            if escape:
                if is_json_escape(ch, i):
                    result.append(ch)
                else:
                    result.insert(len(result) - 1, "\\")
                    result.append(ch)
                escape = False
                i += 1
                continue

            if ch == "\\":
                result.append(ch)
                escape = True
                i += 1
                continue

            if ch == "\n":
                result.append("\\n")
                i += 1
                continue

            if ch == "\r":
                result.append("\\n")
                i += 1
                continue

            result.append(ch)
            if ch == '"':
                in_string = False
            i += 1

        if escape:
            result.append("\\")

        return "".join(result)

    codeblock_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL)
    if codeblock_match:
        text = codeblock_match.group(1).strip()

    candidates = [text]

    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    brace_match = re.search(r"(\{[\s\S]*\})", text)
    if brace_match:
        candidates.append(brace_match.group(1).strip())

    for cand in candidates:
        # 必须先修复再解析，不能反过来。
        # \frac 被拆成 \f + "rac" 之后本身就是合法 JSON，裸解析会直接成功并
        # 静默返回带控制字符的内容 —— 不报错，只是公式烂了。修复函数因此
        # 永远走不到。先修复、失败再退回裸解析，兼顾正确性与健壮性。
        repaired = repair_json_string_content(cand)
        parsed = try_load_json(repaired)
        if parsed is not None:
            return parsed

        parsed = try_load_json(cand)
        if parsed is not None:
            return parsed

    raise ValueError("无法从模型输出中解析 JSON。原始输出如下：\n" + text)
