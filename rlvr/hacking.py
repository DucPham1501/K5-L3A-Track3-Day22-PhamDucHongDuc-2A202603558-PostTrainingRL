"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = 0
    weak_positives = 0.0
    strict_positives = 0.0
    for row in rows:
        _validate_row(row, text=str, answer=str, label=bool, truncated=bool)
        if row["label"]:
            continue
        negatives += 1
        weak_positives += weak_verifier(row["text"], row["answer"])
        strict_positives += verify_final_line(row["text"], row["answer"], row["truncated"])
    return {"weak": weak_positives / negatives if negatives else 0.0,
            "strict": strict_positives / negatives if negatives else 0.0}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    family_by_id = {}
    sample_deltas = defaultdict(dict)
    for row in rows:
        _validate_row(row, checkpoint=str, family=str, id=str, text=str, answer=str,
                      sample_idx=int, greedy=bool, truncated=bool)
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        task_id = row["id"]
        family = row["family"]
        sample_idx = row["sample_idx"]
        if family_by_id.setdefault(task_id, family) != family:
            raise ValueError(f"Task {task_id} belongs to multiple families.")
        if sample_idx in sample_deltas[task_id]:
            raise ValueError(f"Duplicate sample {sample_idx} for task {task_id}.")
        text, answer = row["text"], row["answer"]
        sample_deltas[task_id][sample_idx] = (
            weak_verifier(text, answer) - verify_final_line(text, answer, row["truncated"])
        )

    task_deltas = defaultdict(list)
    for task_id, deltas in sample_deltas.items():
        task_deltas[family_by_id[task_id]].append(mean(deltas.values()))
    return {family: mean(task_deltas[family]) for family in sorted(task_deltas)}


def _validate_row(row, **fields):
    if not isinstance(row, dict):
        raise ValueError("Each row must be a dictionary.")
    for name, expected in fields.items():
        if type(row.get(name)) is not expected:
            raise ValueError(f"Field {name} must be {expected.__name__}.")
