"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import chain
from math import ceil, comb, fsum, isfinite
from random import Random
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("expected integer counts with 1 <= k <= n and 0 <= c <= n")
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (any(not isinstance(values, dict) for values in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("expected matching nonempty dictionaries and valid bootstrap parameters")
    if (any(not _nonempty_string(task_id) for task_id in a)
            or any(not _nonempty_string(family) for family in families.values())
            or any(not _finite_number(value) for value in chain(a.values(), b.values()))):
        raise ValueError("invalid task ID, family or score")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    strata = [(by_family[family], len(by_family[family])) for family in sorted(by_family)]
    rng = Random(seed)
    draw = rng.randrange
    samples = sorted(
        fsum(deltas[draw(size)] for deltas, size in strata for _ in range(size)) / len(a)
        for _ in range(iters)
    )
    estimate = fsum(chain.from_iterable(by_family.values())) / len(a)
    return estimate, samples[ceil(0.025 * iters) - 1], samples[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(rows, list) or not isinstance(k_list, Sequence)
            or isinstance(k_list, (str, bytes, bytearray))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("expected rows and distinct positive k values")

    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        _validate_scored_row(row)
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    summaries = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        families = defaultdict(list)
        for group in tasks.values():
            family = group[0]["family"]
            if (any(row["family"] != family for row in group)
                    or len({row["sample_idx"] for row in group}) != len(group)
                    or sum(row["greedy"] for row in group) != 1
                    or len(group) - 1 < max(k_list, default=1)):
                raise ValueError("inconsistent family, sample indexes or sample coverage")
            families[family].append(group)
        summaries[checkpoint] = _summarize_groups(tasks.values(), k_list)
        summaries[checkpoint]["by_family"] = {
            family: _summarize_groups(groups, k_list) for family, groups in sorted(families.items())
        }
    return summaries


def _validate_scored_row(row):
    if not isinstance(row, dict):
        raise ValueError("each scored row must be a dictionary")
    if (any(not _nonempty_string(row.get(field)) for field in ("checkpoint", "family", "id"))
            or any(type(row.get(field)) is not bool for field in ("greedy", "formatted", "truncated"))
            or any(type(row.get(field)) is not int or row[field] < 0
                   for field in ("correct", "sample_idx", "length"))
            or row["correct"] > 1):
        raise ValueError("invalid scored row fields")


def _summarize_groups(groups, k_list):
    counts = [
        (len(group) - 1, sum(row["correct"] for row in group if not row["greedy"]))
        for group in groups
    ]
    summary = {
        f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in counts) for k in k_list
    }
    rows = list(chain.from_iterable(groups))
    summary["greedy_accuracy"] = float(mean(row["correct"] for row in rows if row["greedy"]))
    summary["format_rate"] = sum(row["formatted"] for row in rows) / len(rows)
    summary["truncation_rate"] = sum(row["truncated"] for row in rows) / len(rows)
    summary["mean_length"] = float(mean(row["length"] for row in rows))
    return summary


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _finite_number(value):
    return type(value) is int or (type(value) is float and isfinite(value))
