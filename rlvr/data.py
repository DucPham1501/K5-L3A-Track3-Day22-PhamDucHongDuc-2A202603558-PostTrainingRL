"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict
from itertools import islice, zip_longest
from statistics import mean

from rlvr.prompting import prompt_hash


_EXPR_TOKEN = re.compile(r"[0-9]+|\S")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"train_pool": 2, "dev": 1, "heldout": 0}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    tokens = iter(_EXPR_TOKEN.finditer(expr))
    current = next(tokens, None)

    def consume():
        nonlocal current
        token = current
        current = next(tokens, None)
        return token

    def parse_atom():
        token = consume()
        if token is None:
            raise ValueError("expected an integer or parenthesized expression")
        value = token.group()
        if value == "(":
            result = parse_expression()
            if current is None or current.group() != ")":
                raise ValueError("missing closing parenthesis")
            consume()
            return result
        if value == "-" and current is not None and token.end() == current.start():
            value += consume().group()
        if re.fullmatch(r"-?[0-9]+", value) is None:
            raise ValueError("expected a decimal integer")
        return str(int(value))

    def parse_expression(min_precedence=1):
        left = parse_atom()
        while current is not None:
            operator = current.group()
            precedence = _PRECEDENCE.get(operator, 0)
            if precedence < min_precedence:
                break
            consume()
            right = parse_expression(precedence + 1)
            if operator in ("+", "*") and left > right:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    try:
        result = parse_expression()
    except RecursionError as error:
        raise ValueError("expression is nested too deeply") from error
    if current is not None:
        raise ValueError("unexpected token after expression")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each task must be a dictionary")
        task_id, family, expr, prompt, split = (
            row.get(field) for field in ("id", "family", "expr", "prompt", "split")
        )
        if not (_nonempty_string(task_id) and _nonempty_string(family)
                and isinstance(expr, str) and isinstance(split, str)
                and split in _SPLIT_PRIORITY and isinstance(prompt, list)
                and all(isinstance(message, dict)
                        and isinstance(message.get("role"), str)
                        and isinstance(message.get("content"), str)
                        for message in prompt)):
            raise ValueError("invalid task fields")
        if family in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("held-out task must belong to a held-out family")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(prompt)
        except TypeError as error:
            raise ValueError("task must be JSON serializable") from error
        fingerprint = expr_fingerprint(expr)
        order = task_id, _SPLIT_PRIORITY[split], canonical
        candidates.append((order, split, digest, fingerprint, row))

    splits = {name: [] for name in _SPLIT_PRIORITY}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for order, split, digest, fingerprint, row in sorted(candidates, key=lambda item: item[0]):
        task_id = order[0]
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p must be a probability in [0, 1]")
    _validate_group_size(G)
    p = float(p)
    return p ** G + (1.0 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("invalid selection parameters")
    by_id = _passrates_by_id(passrates)
    eligible = sorted(
        ((task_id, family, correct) for task_id, (family, correct) in by_id.items()
         if lo <= correct <= hi),
        key=lambda item: (abs(item[2] - 4), item[0]),
    )
    if len(eligible) < n:
        raise ValueError("not enough eligible tasks")
    if not per_family:
        return [task_id for task_id, _, _ in eligible[:n]]

    by_family = defaultdict(list)
    for task_id, family, _ in eligible:
        by_family[family].append(task_id)
    rounds = zip_longest(*(by_family[family] for family in sorted(by_family)))
    return list(islice((task_id for batch in rounds for task_id in batch if task_id is not None), n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _validate_group_size(G)
    by_id = _passrates_by_id(passrates)
    if not isinstance(ids, list) or any(
        not _nonempty_string(task_id) or task_id not in by_id for task_id in ids
    ):
        raise ValueError("ids must be a list of known task IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ID")
    if not ids:
        return 0.0
    return mean(zero_std_prob(by_id[task_id][1] / 8, G) for task_id in ids)


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _validate_group_size(size):
    if type(size) is not int or size < 1:
        raise ValueError("group size must be a positive integer")


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("each passrate must be a dictionary")
        task_id, family, correct = (row.get(field) for field in ("id", "family", "c"))
        samples = row.get("n", 8)
        if (not _nonempty_string(task_id) or not _nonempty_string(family)
                or type(correct) is not int or not 0 <= correct <= 8
                or type(samples) is not int or samples != 8):
            raise ValueError("invalid passrate fields")
        if task_id in by_id:
            raise ValueError(f"duplicate passrate for {task_id}")
        by_id[task_id] = family, correct
    return by_id
