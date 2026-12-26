"""
services/excel_formula_evaluator.py
Bộ đánh giá công thức Excel thuần Python sử dụng openpyxl (2 lớp: data_only=True và data_only=False).
Khôi phục chính xác giá trị các ô công thức (=ROUND, =SUM, =SUMIF, =SUMIFS, =IF, tham chiếu liên sheet...)
khi tệp .xlsx chưa có giá trị cache (cached_val = None).
"""

from __future__ import annotations

import io
import logging
import math
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import openpyxl
import pandas as pd

logger = logging.getLogger("excel_formula_evaluator")


def _col_letters_to_index(col_str: str) -> int:
    """Chuyển ký hiệu cột Excel ('A', 'B', ..., 'AA') sang chỉ số 1-based."""
    result = 0
    for ch in col_str.upper():
        if "A" <= ch <= "Z":
            result = result * 26 + (ord(ch) - ord("A") + 1)
    return result


def _excel_round(val: float, digits: int = 0) -> float:
    """Làm tròn chuẩn kế toán Excel (half-away-from-zero) bằng Decimal ROUND_HALF_UP."""
    try:
        d_val = Decimal(str(val))
        if digits >= 0:
            quant = Decimal("1") if digits == 0 else Decimal(f"1e-{digits}")
            return float(d_val.quantize(quant, rounding=ROUND_HALF_UP))
        factor = Decimal(f"1e{-digits}")
        rounded = (d_val / factor).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * factor
        return float(rounded)
    except (InvalidOperation, ValueError):
        return round(val, digits)


def _to_float(val: Any, default: float = 0.0) -> float:
    """Ép kiểu giá trị ô Excel sang float an toàn cho các phép toán số học."""
    if val is None:
        return default
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return default
        return float(val)
    text = str(val).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _to_number_strict(val: Any) -> Optional[float]:
    """Chuyển sang float nếu là số hợp lệ, ngược lại trả None (dùng cho COUNT/SUM/so sánh)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return float(val)
    text = str(val).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_bool(val: Any) -> bool:
    """Chuyển giá trị sang boolean theo quy ước Excel."""
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        return val != 0
    s = str(val).strip().upper()
    if s in {"TRUE", "1"}:
        return True
    if s in {"FALSE", "0", ""}:
        return False
    return bool(s)


def _excel_compare(left: Any, op: str, right: Any) -> bool:
    """So sánh hai giá trị theo ngữ nghĩa Excel (=, <>, <, <=, >, >=)."""
    if left is None:
        left_norm: Any = 0.0 if isinstance(right, (int, float)) else ""
    else:
        left_norm = left
    if right is None:
        right_norm: Any = 0.0 if isinstance(left, (int, float)) else ""
    else:
        right_norm = right

    l_num = _to_number_strict(left_norm)
    r_num = _to_number_strict(right_norm)
    if l_num is not None and r_num is not None:
        a, b = l_num, r_num
    else:
        a = str(left_norm).strip().lower()
        b = str(right_norm).strip().lower()

    if op == "=":
        return a == b
    if op in {"<>", "!="}:
        return a != b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    return False


def _match_criteria(cell_val: Any, criteria: Any) -> bool:
    """Khớp điều kiện kiểu Excel dùng trong SUMIF / SUMIFS / COUNTIF / AVERAGEIF."""
    if criteria is None:
        return cell_val is None or str(cell_val).strip() == ""

    if isinstance(criteria, (int, float)) and not isinstance(criteria, bool):
        c_num = _to_number_strict(cell_val)
        return c_num is not None and math.isclose(c_num, float(criteria), rel_tol=1e-9, abs_tol=1e-9)

    crit_str = str(criteria).strip()
    m_op = re.match(r"^(<=|>=|<>|!=|=|<|>)(.*)$", crit_str)
    if m_op:
        op, rhs_raw = m_op.group(1), m_op.group(2).strip()
        rhs_num = _to_number_strict(rhs_raw)
        rhs_val: Any = rhs_num if rhs_num is not None else rhs_raw
        return _excel_compare(cell_val, op, rhs_val)

    # Hỗ trợ wildcard * và ? không phân biệt hoa thường
    if "*" in crit_str or "?" in crit_str:
        pattern = "^" + re.escape(crit_str).replace(r"\*", ".*").replace(r"\?", ".") + "$"
        target = "" if cell_val is None else str(cell_val).strip()
        return bool(re.match(pattern, target, re.IGNORECASE))

    # So sánh bằng (số hoặc chuỗi case-insensitive)
    c_num = _to_number_strict(cell_val)
    k_num = _to_number_strict(crit_str)
    if c_num is not None and k_num is not None:
        return math.isclose(c_num, k_num, rel_tol=1e-9, abs_tol=1e-9)

    target_str = "" if cell_val is None else str(cell_val).strip().lower()
    return target_str == crit_str.lower()


# Token types
_TOK_NUMBER = "NUMBER"
_TOK_STRING = "STRING"
_TOK_BOOL = "BOOL"
_TOK_REF = "REF"
_TOK_IDENT = "IDENT"
_TOK_OP = "OP"
_TOK_LPAREN = "LPAREN"
_TOK_RPAREN = "RPAREN"
_TOK_COMMA = "COMMA"

_CELL_OR_RANGE_RE = re.compile(
    r"^(?:(?:'([^']+)'|([A-Za-z0-9_.\-\u00C0-\u024F\u1E00-\u1EFF]+))!)?"
    r"\$?([A-Za-z]{1,3})\$?(\d+)"
    r"(?::\$?([A-Za-z]{1,3})\$?(\d+))?$"
)


class _RangeRef:
    """Đại diện cho một vùng ô (sheet, r1, c1, r2, c2) được truyền vào hàm tổng hợp/tra cứu."""

    def __init__(self, sheet: str, r1: int, c1: int, r2: int, c2: int) -> None:
        self.sheet = sheet
        self.r1 = min(r1, r2)
        self.c1 = min(c1, c2)
        self.r2 = max(r1, r2)
        self.c2 = max(c1, c2)


class _ExcelFormulaEvaluator:
    """Bộ phân tích và thực thi công thức Excel theo đệ quy + memoization."""

    def __init__(
        self,
        wb_val: openpyxl.Workbook,
        wb_form: openpyxl.Workbook,
    ) -> None:
        self.wb_val = wb_val
        self.wb_form = wb_form
        self.sheet_names: List[str] = list(wb_form.sheetnames)
        self._sheet_lookup: Dict[str, str] = {s.lower(): s for s in self.sheet_names}
        self._cache: Dict[Tuple[str, int, int], Any] = {}
        self._visiting: Set[Tuple[str, int, int]] = set()
        self.evaluated_count: int = 0

    def get_cell_value(self, sheet: str, row: int, col: int) -> Any:
        """Lấy giá trị ô (ưu tiên cache có sẵn trong workbook, nếu None mới đánh giá công thức)."""
        key = (sheet, row, col)
        if key in self._cache:
            return self._cache[key]

        if sheet not in self.wb_val.sheetnames:
            return None

        val_cell = self.wb_val[sheet].cell(row=row, column=col).value
        if val_cell is not None:
            self._cache[key] = val_cell
            return val_cell

        form_cell = self.wb_form[sheet].cell(row=row, column=col).value
        if isinstance(form_cell, str) and form_cell.startswith("="):
            if key in self._visiting:
                logger.warning("Phát hiện tham chiếu vòng tại %s!R%dC%d", sheet, row, col)
                return 0.0
            self._visiting.add(key)
            try:
                computed = self.evaluate_formula(form_cell, sheet)
                self.evaluated_count += 1
            except Exception as exc:
                logger.warning("Lỗi tính công thức %s tại %s!R%dC%d: %s", form_cell, sheet, row, col, exc)
                computed = None
            finally:
                self._visiting.discard(key)
            self._cache[key] = computed
            return computed

        self._cache[key] = form_cell
        return form_cell

    def _resolve_sheet_name(self, raw_sheet: Optional[str], current_sheet: str) -> str:
        if not raw_sheet:
            return current_sheet
        if raw_sheet in self.wb_form.sheetnames:
            return raw_sheet
        return self._sheet_lookup.get(raw_sheet.lower(), raw_sheet)

    def _expand_range_matrix(self, ref: _RangeRef) -> List[List[Any]]:
        """Trả về ma trận 2D các giá trị đã đánh giá trong vùng _RangeRef."""
        matrix: List[List[Any]] = []
        for r in range(ref.r1, ref.r2 + 1):
            row_vals: List[Any] = []
            for c in range(ref.c1, ref.c2 + 1):
                row_vals.append(self.get_cell_value(ref.sheet, r, c))
            matrix.append(row_vals)
        return matrix

    def _expand_range_flat(self, ref: _RangeRef) -> List[Any]:
        """Trải phẳng giá trị trong _RangeRef theo thứ tự từng hàng."""
        vals: List[Any] = []
        for r in range(ref.r1, ref.r2 + 1):
            for c in range(ref.c1, ref.c2 + 1):
                vals.append(self.get_cell_value(ref.sheet, r, c))
        return vals

    def _deref(self, val: Any) -> Any:
        """Nếu là _RangeRef 1x1 thì lấy giá trị ô, nếu nhiều ô lấy ô đầu tiên."""
        if isinstance(val, _RangeRef):
            return self.get_cell_value(val.sheet, val.r1, val.c1)
        return val

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    def _tokenize(self, expr: str) -> List[Tuple[str, Any]]:
        tokens: List[Tuple[str, Any]] = []
        i = 0
        n = len(expr)

        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue

            if ch == "(":
                tokens.append((_TOK_LPAREN, "("))
                i += 1
                continue
            if ch == ")":
                tokens.append((_TOK_RPAREN, ")"))
                i += 1
                continue
            if ch in {",", ";"}:
                tokens.append((_TOK_COMMA, ","))
                i += 1
                continue

            # Chuỗi trong ngoặc kép "..."
            if ch == '"':
                j = i + 1
                chars: List[str] = []
                while j < n:
                    if expr[j] == '"':
                        if j + 1 < n and expr[j + 1] == '"':
                            chars.append('"')
                            j += 2
                            continue
                        break
                    chars.append(expr[j])
                    j += 1
                tokens.append((_TOK_STRING, "".join(chars)))
                i = j + 1
                continue

            # Toán tử 2 ký tự
            two = expr[i : i + 2]
            if two in {"<=", ">=", "<>", "!="}:
                tokens.append((_TOK_OP, two))
                i += 2
                continue

            if ch in {"+", "-", "*", "/", "^", "%", "&", "=", "<", ">"}:
                tokens.append((_TOK_OP, ch))
                i += 1
                continue

            # Tham chiếu sheet có dấu nháy đơn: 'Ten Sheet'!$A$1:$B$10
            if ch == "'":
                j = i + 1
                while j < n and expr[j] != "'":
                    j += 1
                if j < n and j + 1 < n and expr[j + 1] == "!":
                    k = j + 2
                    while k < n and (expr[k].isalnum() or expr[k] in {"$", ":"}):
                        k += 1
                    ref_str = expr[i:k]
                    tokens.append((_TOK_REF, ref_str))
                    i = k
                    continue

            # Số (hỗ trợ khoa học 1.5e6)
            if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
                j = i
                has_dot = False
                while j < n and (expr[j].isdigit() or (expr[j] == "." and not has_dot)):
                    if expr[j] == ".":
                        has_dot = True
                    j += 1
                if j < n and expr[j] in {"e", "E"}:
                    k = j + 1
                    if k < n and expr[k] in {"+", "-"}:
                        k += 1
                    if k < n and expr[k].isdigit():
                        while k < n and expr[k].isdigit():
                            k += 1
                        j = k
                tokens.append((_TOK_NUMBER, float(expr[i:j])))
                i = j
                continue

            # Định danh / Tên hàm / Tham chiếu ô hoặc vùng (Sheet!A1:B2)
            j = i
            while j < n and (expr[j].isalnum() or expr[j] in {"_", "$", "!", ":", "."}):
                j += 1
            word = expr[i:j]
            if not word:
                i += 1
                continue

            upper_word = word.upper()
            if upper_word == "TRUE":
                tokens.append((_TOK_BOOL, True))
            elif upper_word == "FALSE":
                tokens.append((_TOK_BOOL, False))
            elif _CELL_OR_RANGE_RE.match(word) and not (j < n and expr[j] == "("):
                tokens.append((_TOK_REF, word))
            else:
                tokens.append((_TOK_IDENT, word))
            i = j

        return tokens

    # ------------------------------------------------------------------
    # Recursive-Descent Parser & Evaluator
    # ------------------------------------------------------------------
    def evaluate_formula(self, formula: str, current_sheet: str) -> Any:
        expr = formula[1:].strip() if formula.startswith("=") else formula.strip()
        if not expr:
            return None
        tokens = self._tokenize(expr)
        if not tokens:
            return None
        parser = _ParserState(tokens, self, current_sheet)
        val = parser.parse_comparison()
        return self._deref(val)


class _ParserState:
    """Bộ parser đệ quy thực thi biểu thức theo thứ tự ưu tiên toán tử Excel."""

    def __init__(
        self,
        tokens: List[Tuple[str, Any]],
        evaluator: _ExcelFormulaEvaluator,
        current_sheet: str,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.ev = evaluator
        self.sheet = current_sheet

    def _peek(self) -> Optional[Tuple[str, Any]]:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self) -> Tuple[str, Any]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_comparison(self) -> Any:
        left = self.parse_concat()
        while True:
            tok = self._peek()
            if tok and tok[0] == _TOK_OP and tok[1] in {"=", "<>", "!=", "<", "<=", ">", ">="}:
                op = self._consume()[1]
                right = self.parse_concat()
                left = _excel_compare(self.ev._deref(left), op, self.ev._deref(right))
            else:
                break
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add_sub()
        while True:
            tok = self._peek()
            if tok and tok[0] == _TOK_OP and tok[1] == "&":
                self._consume()
                right = self.parse_add_sub()
                l_val = self.ev._deref(left)
                r_val = self.ev._deref(right)
                l_str = "" if l_val is None else str(l_val)
                r_str = "" if r_val is None else str(r_val)
                left = l_str + r_str
            else:
                break
        return left

    def parse_add_sub(self) -> Any:
        left = self.parse_mul_div()
        while True:
            tok = self._peek()
            if tok and tok[0] == _TOK_OP and tok[1] in {"+", "-"}:
                op = self._consume()[1]
                right = self.parse_mul_div()
                l_num = _to_float(self.ev._deref(left))
                r_num = _to_float(self.ev._deref(right))
                left = (l_num + r_num) if op == "+" else (l_num - r_num)
            else:
                break
        return left

    def parse_mul_div(self) -> Any:
        left = self.parse_power()
        while True:
            tok = self._peek()
            if tok and tok[0] == _TOK_OP and tok[1] in {"*", "/"}:
                op = self._consume()[1]
                right = self.parse_power()
                l_num = _to_float(self.ev._deref(left))
                r_num = _to_float(self.ev._deref(right))
                if op == "*":
                    left = l_num * r_num
                else:
                    left = (l_num / r_num) if r_num != 0 else 0.0
            else:
                break
        return left

    def parse_power(self) -> Any:
        left = self.parse_unary()
        tok = self._peek()
        if tok and tok[0] == _TOK_OP and tok[1] == "^":
            self._consume()
            right = self.parse_power()
            left = _to_float(self.ev._deref(left)) ** _to_float(self.ev._deref(right))
        return left

    def parse_unary(self) -> Any:
        tok = self._peek()
        if tok and tok[0] == _TOK_OP and tok[1] in {"+", "-"}:
            op = self._consume()[1]
            val = self.parse_unary()
            num = _to_float(self.ev._deref(val))
            return -num if op == "-" else num
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        val = self.parse_primary()
        while True:
            tok = self._peek()
            if tok and tok[0] == _TOK_OP and tok[1] == "%":
                self._consume()
                val = _to_float(self.ev._deref(val)) / 100.0
            else:
                break
        return val

    def parse_primary(self) -> Any:
        tok = self._peek()
        if not tok:
            return None

        ttype, tval = tok

        if ttype in {_TOK_NUMBER, _TOK_STRING, _TOK_BOOL}:
            self._consume()
            return tval

        if ttype == _TOK_LPAREN:
            self._consume()
            val = self.parse_comparison()
            if self._peek() and self._peek()[0] == _TOK_RPAREN:
                self._consume()
            return val

        if ttype == _TOK_REF:
            self._consume()
            return self._resolve_ref(tval)

        if ttype == _TOK_IDENT:
            self._consume()
            if self._peek() and self._peek()[0] == _TOK_LPAREN:
                self._consume()
                args: List[Any] = []
                if self._peek() and self._peek()[0] != _TOK_RPAREN:
                    while True:
                        args.append(self.parse_comparison())
                        nxt = self._peek()
                        if nxt and nxt[0] == _TOK_COMMA:
                            self._consume()
                        else:
                            break
                if self._peek() and self._peek()[0] == _TOK_RPAREN:
                    self._consume()
                return self._call_function(str(tval).upper(), args)
            return tval

        self._consume()
        return None

    def _resolve_ref(self, ref_str: str) -> Union[_RangeRef, Any]:
        m = _CELL_OR_RANGE_RE.match(ref_str.strip())
        if not m:
            return None
        quoted_sheet, plain_sheet, c1_str, r1_str, c2_str, r2_str = m.groups()
        target_sheet = self.ev._resolve_sheet_name(quoted_sheet or plain_sheet, self.sheet)
        c1 = _col_letters_to_index(c1_str)
        r1 = int(r1_str)
        if c2_str and r2_str:
            c2 = _col_letters_to_index(c2_str)
            r2 = int(r2_str)
            return _RangeRef(target_sheet, r1, c1, r2, c2)
        return _RangeRef(target_sheet, r1, c1, r1, c1)

    def _collect_numbers(self, args: List[Any]) -> List[float]:
        nums: List[float] = []
        for arg in args:
            if isinstance(arg, _RangeRef):
                for cell_val in self.ev._expand_range_flat(arg):
                    num = _to_number_strict(cell_val)
                    if num is not None:
                        nums.append(num)
            else:
                num = _to_number_strict(arg)
                if num is not None:
                    nums.append(num)
        return nums

    def _call_function(self, name: str, args: List[Any]) -> Any:
        if name == "SUM":
            return sum(self._collect_numbers(args))

        if name == "AVERAGE":
            nums = self._collect_numbers(args)
            return (sum(nums) / len(nums)) if nums else 0.0

        if name == "MIN":
            nums = self._collect_numbers(args)
            return min(nums) if nums else 0.0

        if name == "MAX":
            nums = self._collect_numbers(args)
            return max(nums) if nums else 0.0

        if name == "COUNT":
            return float(len(self._collect_numbers(args)))

        if name == "COUNTA":
            cnt = 0
            for arg in args:
                if isinstance(arg, _RangeRef):
                    for cell_val in self.ev._expand_range_flat(arg):
                        if cell_val is not None and str(cell_val) != "":
                            cnt += 1
                elif arg is not None and str(arg) != "":
                    cnt += 1
            return float(cnt)

        if name == "ROUND":
            val = _to_float(self.ev._deref(args[0])) if args else 0.0
            digits = int(_to_float(self.ev._deref(args[1]))) if len(args) > 1 else 0
            return _excel_round(val, digits)

        if name == "ROUNDUP":
            val = _to_float(self.ev._deref(args[0])) if args else 0.0
            digits = int(_to_float(self.ev._deref(args[1]))) if len(args) > 1 else 0
            factor = 10 ** digits
            return (math.ceil(val * factor) / factor) if val >= 0 else (math.floor(val * factor) / factor)

        if name == "ROUNDDOWN":
            val = _to_float(self.ev._deref(args[0])) if args else 0.0
            digits = int(_to_float(self.ev._deref(args[1]))) if len(args) > 1 else 0
            factor = 10 ** digits
            return math.trunc(val * factor) / factor

        if name == "INT":
            val = _to_float(self.ev._deref(args[0])) if args else 0.0
            return float(math.floor(val))

        if name == "ABS":
            val = _to_float(self.ev._deref(args[0])) if args else 0.0
            return abs(val)

        if name == "IF":
            cond = _to_bool(self.ev._deref(args[0])) if args else False
            if cond:
                return self.ev._deref(args[1]) if len(args) > 1 else True
            return self.ev._deref(args[2]) if len(args) > 2 else False

        if name == "IFS":
            for i in range(0, len(args) - 1, 2):
                if _to_bool(self.ev._deref(args[i])):
                    return self.ev._deref(args[i + 1])
            return None

        if name == "IFERROR":
            val = self.ev._deref(args[0]) if args else None
            if val is None or (isinstance(val, str) and val.startswith("#")):
                return self.ev._deref(args[1]) if len(args) > 1 else ""
            return val

        if name == "AND":
            vals = []
            for a in args:
                if isinstance(a, _RangeRef):
                    vals.extend(_to_bool(v) for v in self.ev._expand_range_flat(a) if v is not None)
                else:
                    vals.append(_to_bool(a))
            return all(vals) if vals else False

        if name == "OR":
            vals = []
            for a in args:
                if isinstance(a, _RangeRef):
                    vals.extend(_to_bool(v) for v in self.ev._expand_range_flat(a) if v is not None)
                else:
                    vals.append(_to_bool(a))
            return any(vals) if vals else False

        if name == "NOT":
            return not _to_bool(self.ev._deref(args[0])) if args else True

        if name == "SUMIF":
            if len(args) < 2 or not isinstance(args[0], _RangeRef):
                return 0.0
            crit_vals = self.ev._expand_range_flat(args[0])
            criteria = self.ev._deref(args[1])
            sum_vals = (
                self.ev._expand_range_flat(args[2])
                if len(args) >= 3 and isinstance(args[2], _RangeRef)
                else crit_vals
            )
            total = 0.0
            for idx, c_val in enumerate(crit_vals):
                if idx < len(sum_vals) and _match_criteria(c_val, criteria):
                    num = _to_number_strict(sum_vals[idx])
                    if num is not None:
                        total += num
            return total

        if name == "SUMIFS":
            if len(args) < 3 or not isinstance(args[0], _RangeRef):
                return 0.0
            sum_vals = self.ev._expand_range_flat(args[0])
            pairs: List[Tuple[List[Any], Any]] = []
            for i in range(1, len(args) - 1, 2):
                if isinstance(args[i], _RangeRef):
                    pairs.append((self.ev._expand_range_flat(args[i]), self.ev._deref(args[i + 1])))
            total = 0.0
            for idx, s_val in enumerate(sum_vals):
                if all(idx < len(r_vals) and _match_criteria(r_vals[idx], crit) for r_vals, crit in pairs):
                    num = _to_number_strict(s_val)
                    if num is not None:
                        total += num
            return total

        if name == "COUNTIF":
            if len(args) < 2 or not isinstance(args[0], _RangeRef):
                return 0.0
            crit_vals = self.ev._expand_range_flat(args[0])
            criteria = self.ev._deref(args[1])
            return float(sum(1 for v in crit_vals if _match_criteria(v, criteria)))

        if name == "COUNTIFS":
            if len(args) < 2:
                return 0.0
            pairs = []
            for i in range(0, len(args) - 1, 2):
                if isinstance(args[i], _RangeRef):
                    pairs.append((self.ev._expand_range_flat(args[i]), self.ev._deref(args[i + 1])))
            if not pairs:
                return 0.0
            length = len(pairs[0][0])
            cnt = 0
            for idx in range(length):
                if all(idx < len(r_vals) and _match_criteria(r_vals[idx], crit) for r_vals, crit in pairs):
                    cnt += 1
            return float(cnt)

        if name == "AVERAGEIF":
            if len(args) < 2 or not isinstance(args[0], _RangeRef):
                return 0.0
            crit_vals = self.ev._expand_range_flat(args[0])
            criteria = self.ev._deref(args[1])
            avg_vals = (
                self.ev._expand_range_flat(args[2])
                if len(args) >= 3 and isinstance(args[2], _RangeRef)
                else crit_vals
            )
            matched: List[float] = []
            for idx, c_val in enumerate(crit_vals):
                if idx < len(avg_vals) and _match_criteria(c_val, criteria):
                    num = _to_number_strict(avg_vals[idx])
                    if num is not None:
                        matched.append(num)
            return (sum(matched) / len(matched)) if matched else 0.0

        if name == "SUMPRODUCT":
            arrays: List[List[float]] = []
            for arg in args:
                if isinstance(arg, _RangeRef):
                    arrays.append([_to_float(v, 0.0) for v in self.ev._expand_range_flat(arg)])
                else:
                    arrays.append([_to_float(arg, 0.0)])
            if not arrays:
                return 0.0
            min_len = min(len(a) for a in arrays)
            total = 0.0
            for idx in range(min_len):
                prod = 1.0
                for arr in arrays:
                    prod *= arr[idx]
                total += prod
            return total

        if name == "VLOOKUP":
            if len(args) < 3 or not isinstance(args[1], _RangeRef):
                return None
            lookup_val = self.ev._deref(args[0])
            matrix = self.ev._expand_range_matrix(args[1])
            col_idx = int(_to_float(self.ev._deref(args[2]), 1))
            approx = _to_bool(self.ev._deref(args[3])) if len(args) > 3 else True
            if col_idx < 1:
                return None
            if not approx:
                for row in matrix:
                    if row and _excel_compare(row[0], "=", lookup_val):
                        return row[col_idx - 1] if col_idx <= len(row) else None
                return None
            best_row: Optional[List[Any]] = None
            for row in matrix:
                if row and (_excel_compare(row[0], "<=", lookup_val)):
                    best_row = row
            if best_row and col_idx <= len(best_row):
                return best_row[col_idx - 1]
            return None

        if name == "INDEX":
            if len(args) < 2 or not isinstance(args[0], _RangeRef):
                return None
            matrix = self.ev._expand_range_matrix(args[0])
            row_num = int(_to_float(self.ev._deref(args[1]), 1))
            col_num = int(_to_float(self.ev._deref(args[2]), 1)) if len(args) > 2 else 1
            if 1 <= row_num <= len(matrix) and 1 <= col_num <= len(matrix[row_num - 1]):
                return matrix[row_num - 1][col_num - 1]
            return None

        if name == "MATCH":
            if len(args) < 2 or not isinstance(args[1], _RangeRef):
                return None
            lookup_val = self.ev._deref(args[0])
            arr = self.ev._expand_range_flat(args[1])
            match_type = int(_to_float(self.ev._deref(args[2]), 1)) if len(args) > 2 else 1
            if match_type == 0:
                for idx, item in enumerate(arr):
                    if _match_criteria(item, lookup_val):
                        return float(idx + 1)
                return None
            for idx, item in enumerate(arr):
                if _excel_compare(item, "=", lookup_val):
                    return float(idx + 1)
            return None

        return None


def _repair_ooxml_workbook_bytes(file_bytes: bytes) -> Optional[bytes]:
    """
    Tự động sửa [Content_Types].xml trong bộ nhớ cho các tệp .xlsx xuất từ 1Office, WPS,
    Google Sheets hoặc Strict OOXML bị openpyxl báo 'File contains no valid workbook part'.
    """
    import zipfile

    try:
        src_buf = io.BytesIO(file_bytes)
        if not zipfile.is_zipfile(src_buf):
            return None
        src_buf.seek(0)
        with zipfile.ZipFile(src_buf, "r") as zin:
            names = zin.namelist()
            wb_entry = next(
                (n for n in names if n.lower().endswith("workbook.xml") and "rels" not in n.lower()),
                None,
            )
            if not wb_entry:
                return None

            ct_entry = next((n for n in names if n.lower() == "[content_types].xml"), None)
            if not ct_entry:
                return None

            ct_xml = zin.read(ct_entry).decode("utf-8", errors="ignore")
            wb_part = "/" + wb_entry.lstrip("/")
            std_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"

            # Chuẩn hóa PartName/ContentType cho workbook part trong [Content_Types].xml
            if std_type in ct_xml and wb_part in ct_xml:
                return None

            # Thay thế các biến thể ContentType không chuẩn hoặc chèn Override mới trước </Types>
            repaired_xml = re.sub(
                r'ContentType="application/vnd\.ms-excel\.sheet\.macroEnabled\.main\+xml"',
                f'ContentType="{std_type}"',
                ct_xml,
                flags=re.IGNORECASE,
            )
            repaired_xml = re.sub(
                r'ContentType="application/vnd\.openxmlformats-officedocument\.spreadsheetml\.template\.main\+xml"',
                f'ContentType="{std_type}"',
                repaired_xml,
                flags=re.IGNORECASE,
            )
            if std_type not in repaired_xml:
                override_tag = f'<Override PartName="{wb_part}" ContentType="{std_type}"/>'
                repaired_xml = repaired_xml.replace("</Types>", f"{override_tag}</Types>", 1)

            out_buf = io.BytesIO()
            with zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    if item.filename == ct_entry:
                        zout.writestr(item, repaired_xml.encode("utf-8"))
                    else:
                        zout.writestr(item, zin.read(item.filename))
            return out_buf.getvalue()
    except Exception:
        return None


def _load_excel_via_calamine(
    file_bytes: bytes,
) -> Tuple[Dict[str, pd.DataFrame], List[str], int, Dict[str, Dict[str, Any]]]:
    """Fallback đọc trực tiếp bằng python_calamine (hỗ trợ .xlsx, .xlsm, .xlsb, .xls, .ods, Strict OOXML, WPS, 1Office)."""
    from python_calamine import CalamineWorkbook

    wb = CalamineWorkbook.from_filelike(io.BytesIO(file_bytes))
    sheet_dfs: Dict[str, pd.DataFrame] = {}
    sheet_meta: Dict[str, Dict[str, Any]] = {}
    sheet_names: List[str] = list(wb.sheet_names)
    for s_name in sheet_names:
        rows = wb.get_sheet_by_name(s_name).to_python()
        sheet_dfs[s_name] = pd.DataFrame(rows, dtype=object) if rows else pd.DataFrame()
        sheet_meta[s_name] = {"merged_ranges": [], "sum_formula_rows": set()}
    return sheet_dfs, sheet_names, 0, sheet_meta


def _load_excel_via_raw_ooxml_zip(
    file_bytes: bytes,
) -> Tuple[Dict[str, pd.DataFrame], List[str], int, Dict[str, Dict[str, Any]]]:
    """Fallback đọc thẳng sharedStrings.xml + worksheets/sheet*.xml từ file zip .xlsx khi workbook.xml bị lỗi/thiếu."""
    import xml.etree.ElementTree as ET
    import zipfile

    buf = io.BytesIO(file_bytes)
    if not zipfile.is_zipfile(buf):
        raise ValueError("Not a zip archive")
    buf.seek(0)

    with zipfile.ZipFile(buf, "r") as zf:
        names = zf.namelist()
        # Đọc sharedStrings nếu có
        shared_strings: List[str] = []
        ss_entry = next((n for n in names if n.lower().endswith("sharedstrings.xml")), None)
        if ss_entry:
            ss_root = ET.fromstring(zf.read(ss_entry))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"]
                    shared_strings.append("".join(parts))

        sheet_entries = sorted(
            [n for n in names if re.search(r"worksheets/sheet\d+\.xml$", n, re.IGNORECASE)],
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),  # type: ignore[union-attr]
        )
        if not sheet_entries:
            raise ValueError("No worksheet XML entries found in zip")

        sheet_dfs: Dict[str, pd.DataFrame] = {}
        sheet_meta: Dict[str, Dict[str, Any]] = {}
        sheet_names: List[str] = []

        for idx, s_entry in enumerate(sheet_entries, start=1):
            s_name = f"Sheet{idx}"
            root = ET.fromstring(zf.read(s_entry))
            rows_map: Dict[int, Dict[int, Any]] = {}
            max_r = 0
            max_c = 0
            for elem in root.iter():
                if not (elem.tag.endswith("}c") or elem.tag == "c"):
                    continue
                ref = elem.attrib.get("r", "")
                m = re.match(r"^([A-Za-z]+)(\d+)$", ref)
                if not m:
                    continue
                c_idx = _col_letters_to_index(m.group(1))
                r_idx = int(m.group(2))
                max_r = max(max_r, r_idx)
                max_c = max(max_c, c_idx)

                c_type = elem.attrib.get("t", "")
                val: Any = None
                if c_type == "inlineStr":
                    val = "".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_el = next((ch for ch in elem if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        raw_v = v_el.text
                        if c_type == "s":
                            si_i = int(raw_v)
                            val = shared_strings[si_i] if 0 <= si_i < len(shared_strings) else raw_v
                        elif c_type in ("str", "e"):
                            val = raw_v
                        elif c_type == "b":
                            val = raw_v == "1"
                        else:
                            try:
                                num = float(raw_v)
                                val = int(num) if num.is_integer() else num
                            except ValueError:
                                val = raw_v
                rows_map.setdefault(r_idx, {})[c_idx] = val

            grid: List[List[Any]] = []
            for r in range(1, max_r + 1):
                rdict = rows_map.get(r, {})
                grid.append([rdict.get(c) for c in range(1, max_c + 1)])

            sheet_names.append(s_name)
            sheet_dfs[s_name] = pd.DataFrame(grid, dtype=object) if grid else pd.DataFrame()
            sheet_meta[s_name] = {"merged_ranges": [], "sum_formula_rows": set()}

        return sheet_dfs, sheet_names, 0, sheet_meta


def _load_excel_via_html_or_xml(
    file_bytes: bytes,
) -> Tuple[Dict[str, pd.DataFrame], List[str], int, Dict[str, Dict[str, Any]]]:
    """Fallback đọc tệp HTML <table> hoặc SpreadsheetML 2003 XML lưu dưới đuôi .xlsx/.xls (phổ biến từ 1Office/MISA)."""
    from html.parser import HTMLParser
    import xml.etree.ElementTree as ET

    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        raise ValueError("Unable to decode text/html/xml")

    lower_head = text[:2048].lower()

    # 1. HTML table export
    if "<table" in lower_head or "<html" in lower_head or "<tr" in lower_head:
        class _TableParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.tables: List[List[List[str]]] = []
                self._cur_table: Optional[List[List[str]]] = None
                self._cur_row: Optional[List[str]] = None
                self._cur_cell: Optional[List[str]] = None

            def handle_starttag(self, tag: str, attrs: Any) -> None:
                t = tag.lower()
                if t == "table":
                    self._cur_table = []
                elif t == "tr" and self._cur_table is not None:
                    self._cur_row = []
                elif t in ("td", "th") and self._cur_row is not None:
                    self._cur_cell = []

            def handle_data(self, data: str) -> None:
                if self._cur_cell is not None:
                    self._cur_cell.append(data)

            def handle_endtag(self, tag: str) -> None:
                t = tag.lower()
                if t in ("td", "th") and self._cur_cell is not None and self._cur_row is not None:
                    self._cur_row.append("".join(self._cur_cell).strip())
                    self._cur_cell = None
                elif t == "tr" and self._cur_row is not None and self._cur_table is not None:
                    if any(c != "" for c in self._cur_row):
                        self._cur_table.append(self._cur_row)
                    self._cur_row = None
                elif t == "table" and self._cur_table is not None:
                    if self._cur_table:
                        self.tables.append(self._cur_table)
                    self._cur_table = None

        parser = _TableParser()
        parser.feed(text)
        if parser.tables:
            sheet_dfs: Dict[str, pd.DataFrame] = {}
            sheet_meta: Dict[str, Dict[str, Any]] = {}
            sheet_names: List[str] = []
            for idx, tbl in enumerate(parser.tables, start=1):
                s_name = f"Sheet{idx}"
                max_cols = max(len(r) for r in tbl)
                padded = [r + [None] * (max_cols - len(r)) for r in tbl]
                sheet_names.append(s_name)
                sheet_dfs[s_name] = pd.DataFrame(padded, dtype=object)
                sheet_meta[s_name] = {"merged_ranges": [], "sum_formula_rows": set()}
            return sheet_dfs, sheet_names, 0, sheet_meta

    # 2. SpreadsheetML 2003 XML (<Workbook><Worksheet><Table><Row><Cell><Data>)
    if "<workbook" in lower_head and "<worksheet" in lower_head:
        root = ET.fromstring(text.encode("utf-8"))
        sheet_dfs = {}
        sheet_meta = {}
        sheet_names = []
        ws_idx = 0
        for ws in root.iter():
            if not (ws.tag.endswith("}Worksheet") or ws.tag == "Worksheet"):
                continue
            ws_idx += 1
            s_name = next((v for k, v in ws.attrib.items() if k.endswith("Name")), f"Sheet{ws_idx}")
            rows: List[List[Any]] = []
            for row_el in ws.iter():
                if not (row_el.tag.endswith("}Row") or row_el.tag == "Row"):
                    continue
                row_vals: List[Any] = []
                for cell_el in row_el:
                    if not (cell_el.tag.endswith("}Cell") or cell_el.tag == "Cell"):
                        continue
                    data_el = next((ch for ch in cell_el if ch.tag.endswith("}Data") or ch.tag == "Data"), None)
                    row_vals.append(data_el.text if data_el is not None else None)
                if any(v is not None for v in row_vals):
                    rows.append(row_vals)
            sheet_names.append(s_name)
            sheet_dfs[s_name] = pd.DataFrame(rows, dtype=object) if rows else pd.DataFrame()
            sheet_meta[s_name] = {"merged_ranges": [], "sum_formula_rows": set()}
        if sheet_names:
            return sheet_dfs, sheet_names, 0, sheet_meta

    raise ValueError("Not HTML or SpreadsheetML")


def load_excel_sheets_with_metadata(
    file_bytes: bytes,
) -> Tuple[Dict[str, pd.DataFrame], List[str], int, Dict[str, Dict[str, Any]]]:
    """
    Đọc tất cả các sheet trong tệp Excel (.xlsx/.xls), tự động tính lại các ô công thức chưa cache
    và trích xuất metadata cấu trúc (merged_ranges, sum_formula_rows) phục vụ gộp header 2 tầng
    và phát hiện dòng tổng bộ phận.
    Tự động sửa [Content_Types].xml hoặc fallback sang calamine / raw OOXML / HTML-XML khi gặp tệp xuất từ 1Office/WPS.

    Trả về: (sheet_dfs, sheet_names, evaluated_formula_cells, sheet_meta)
    """
    target_bytes = file_bytes
    try:
        wb_val = openpyxl.load_workbook(io.BytesIO(target_bytes), data_only=True)
        wb_form = openpyxl.load_workbook(io.BytesIO(target_bytes), data_only=False)
    except Exception as first_exc:
        fallback_errors: List[str] = [f"openpyxl: {first_exc}"]
        repaired = _repair_ooxml_workbook_bytes(file_bytes)
        if repaired is not None:
            try:
                wb_val = openpyxl.load_workbook(io.BytesIO(repaired), data_only=True)
                wb_form = openpyxl.load_workbook(io.BytesIO(repaired), data_only=False)
            except Exception as rep_exc:
                fallback_errors.append(f"repaired_openpyxl: {rep_exc}")
                wb_val = None  # type: ignore[assignment]
                wb_form = None  # type: ignore[assignment]
        else:
            wb_val = None  # type: ignore[assignment]
            wb_form = None  # type: ignore[assignment]

        if wb_val is None or wb_form is None:
            for name, fn in (
                ("calamine", _load_excel_via_calamine),
                ("raw_ooxml", _load_excel_via_raw_ooxml_zip),
                ("html_xml", _load_excel_via_html_or_xml),
            ):
                try:
                    res = fn(file_bytes)
                    logger.info("Đã đọc tệp Excel thành công qua fallback '%s' (%d sheets).", name, len(res[1]))
                    return res
                except Exception as fb_exc:
                    fallback_errors.append(f"{name}: {fb_exc}")
            logger.warning("Tất cả fallback đọc Excel đều thất bại: %s | magic=%s", " ; ".join(fallback_errors), file_bytes[:16].hex())
            raise RuntimeError(f"{first_exc} (fallbacks: {'; '.join(fallback_errors[1:])})") from first_exc

    evaluator = _ExcelFormulaEvaluator(wb_val=wb_val, wb_form=wb_form)
    sheet_dfs: Dict[str, pd.DataFrame] = {}
    sheet_meta: Dict[str, Dict[str, Any]] = {}

    try:
        for sheet_name in wb_form.sheetnames:
            ws_form = wb_form[sheet_name]
            max_row = ws_form.max_row or 0
            max_col = ws_form.max_column or 0

            merged_ranges: List[Tuple[int, int, int, int]] = []
            try:
                for mr in ws_form.merged_cells.ranges:
                    merged_ranges.append((mr.min_row - 1, mr.min_col - 1, mr.max_row - 1, mr.max_col - 1))
            except Exception:
                pass

            sum_formula_rows: Set[int] = set()
            if max_row == 0 or max_col == 0:
                sheet_dfs[sheet_name] = pd.DataFrame()
                sheet_meta[sheet_name] = {"merged_ranges": merged_ranges, "sum_formula_rows": sum_formula_rows}
                continue

            rows_data: List[List[Any]] = []
            for r in range(1, max_row + 1):
                row_vals: List[Any] = []
                sum_formula_cnt = 0
                for c in range(1, max_col + 1):
                    raw_f = ws_form.cell(row=r, column=c).value
                    if isinstance(raw_f, str) and re.match(r"^=\s*SUM\(", raw_f.strip(), re.IGNORECASE):
                        sum_formula_cnt += 1
                    row_vals.append(evaluator.get_cell_value(sheet_name, r, c))
                if sum_formula_cnt >= 2:
                    sum_formula_rows.add(r - 1)
                rows_data.append(row_vals)

            sheet_dfs[sheet_name] = pd.DataFrame(rows_data, dtype=object)
            sheet_meta[sheet_name] = {
                "merged_ranges": merged_ranges,
                "sum_formula_rows": sum_formula_rows,
            }
    finally:
        wb_val.close()
        wb_form.close()

    return sheet_dfs, list(wb_form.sheetnames), evaluator.evaluated_count, sheet_meta


def load_excel_sheets_with_formulas(
    file_bytes: bytes,
) -> Tuple[Dict[str, pd.DataFrame], List[str], int]:
    """
    Đọc tất cả các sheet trong tệp Excel (.xlsx) và tự động tính lại các ô công thức
    nếu giá trị cache trong workbook đang là None.

    Trả về: (sheet_dfs, sheet_names, evaluated_formula_cells)
    """
    sheet_dfs, sheet_names, evaluated_count, _ = load_excel_sheets_with_metadata(file_bytes)
    return sheet_dfs, sheet_names, evaluated_count
