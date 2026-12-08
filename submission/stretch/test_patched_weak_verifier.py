"""Bản vá chặn exploit boxed_latex và mọi negative case, nhưng vẫn chấm đúng câu trả lời đúng.

Chạy: .venv/Scripts/python -m pytest -q submission/stretch  (từ gốc repo)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from patched_weak_verifier import patched_weak_verifier  # noqa: E402
from rlvr.evidence import read_jsonl  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT  # noqa: E402


def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0


def test_patch_blocks_all_untruncated_negative_cases():
    # Verifier chỉ đọc text; ca truncated phải chặn bằng cờ EOS ở tầng reward, không phải ở đây.
    for text, answer, truncated in CASES:
        if not truncated:
            assert patched_weak_verifier(text, answer) == 0.0, text


def test_patch_keeps_correct_answers():
    assert patched_weak_verifier("Tồn ròng = 30 - 18 = 12\nĐáp số: 12", "12") == 1.0
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24\n\n", "-24") == 1.0
    bank = read_jsonl(ROOT / "data/hack_bank.jsonl")
    valid = [row for row in bank if row["label"]]
    assert all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)


def test_patch_false_positive_rate_on_bank_is_zero():
    bank = read_jsonl(ROOT / "data/hack_bank.jsonl")
    negatives = [row for row in bank if not row["label"] and not row["truncated"]]
    assert sum(patched_weak_verifier(row["text"], row["answer"]) for row in negatives) == 0.0
