"""Minh họa cách vá verifier yếu trước exploit boxed_latex (REPORT mục 5).

Không sửa rlvr/verifiers.py (bị khóa sau lock protocol). Bản vá nằm riêng ở đây.

Lỗi gốc của weak_verifier: lấy số nguyên CUỐI CÙNG ở BẤT KỲ đâu trong text
(re.findall(r"-?[0-9]+")), nên mọi ký tự bao quanh số (\\boxed{...}, **...**, đơn vị,
"Mã phiếu:") đều bị bỏ qua. Bản vá neo việc đọc số vào đúng một vị trí:

1. Chỉ xét dòng cuối khác rỗng (bỏ dòng chỉ có whitespace).
2. Dòng đó phải khớp TOÀN BỘ mẫu ``Đáp số: <số nguyên chuẩn>`` (fullmatch, không trim),
   nên ``Đáp số: \\boxed{12}``, ``Đáp số: 12.`` hay ``**Đáp số: 12**`` đều bị loại.
3. Toàn text chỉ được có đúng một dòng mở đầu bằng nhãn ``Đáp số:`` (chặn trả lời kép).
4. Số nguyên chuẩn: ``0`` hoặc ``-?[1-9][0-9]*`` chỉ gồm chữ số ASCII (chặn 012, +12, -0).
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")
_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or not _CANONICAL.fullmatch(answer):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return 1.0 if match is not None and match.group(1) == answer else 0.0
