"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import (
    _validate_max_len,
    _validate_token_ids,
    parse_final_line,
    verify_final_line,
)


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _completion_texts(completions)
    lengths = _completion_lengths(completion_ids)
    if not isinstance(answer, list) or not len(texts) == len(answer) == len(lengths):
        raise ValueError("completions, answer and completion_ids must be aligned lists")
    if any(not isinstance(value, str) for value in answer):
        raise ValueError("answers must be strings")

    max_len = kwargs.get("max_len", 128)
    _validate_max_len(max_len)
    eos_id = kwargs.get("eos_token_id")
    eos_ids = kwargs.get("eos_token_ids")
    if eos_ids is not None:
        _validate_token_ids(eos_ids)
    eos = set(eos_ids or [])
    if eos_id is not None:
        _validate_token_ids([eos_id])
        eos.add(eos_id)

    return [
        verify_final_line(text, expected, length >= max_len and eos.isdisjoint(ids))
        for text, expected, length, ids in zip(texts, answer, lengths, completion_ids, strict=True)
    ]


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _completion_texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    _validate_max_len(max_len)
    if type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("cache must be an integer between 1 and max_len")
    start = max_len - cache
    return [max(-1.0, min(0.0, (start - length) / cache))
            for length in _completion_lengths(completion_ids)]


def _completion_texts(completions):
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    texts = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("each completion must contain one message with string content")
        texts.append(completion[0]["content"])
    return texts


def _completion_lengths(completion_ids):
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    lengths = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        lengths.append(len(ids))
    return lengths
