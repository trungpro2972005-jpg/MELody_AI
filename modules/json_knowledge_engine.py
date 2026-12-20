"""Bộ xử lý hỏi đáp tổng quát cho kho 11 JSON của MELody AI.

- Không phụ thuộc knowledge_id cụ thể.
- Duyệt dict/list lồng nhau.
- Tìm câu hỏi mẫu trong toàn bộ đơn vị kiến thức.
- Ưu tiên bản ghi định danh cụ thể (ví dụ 3/4).
- Trả lời dựa trên dữ liệu JSON, không tự bổ sung kiến thức ngoài kho.

Tích hợp: truyền `knowledge_units` đã được knowledge_loader nạp vào
`JSONKnowledgeEngine(...).generate(query, ranked_results)`.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


NOT_FOUND_ANSWER = (
    "Mình chưa tìm thấy nội dung phù hợp trong kho JSON nhạc lý "
    "để trả lời chính xác câu hỏi này."
)

QUESTION_STOPWORDS = {
    "la", "gi", "nhu", "the", "nao", "trong", "cua", "co",
    "nhung", "mot", "cac", "cho", "hay", "va", "duoc", "khong",
    "tai", "sao", "gom", "ve", "bao", "nhieu", "se", "vay",
    "minh", "giup", "toi", "ban", "xin", "hoi", "nhe", "a",
    "thi", "la", "de", "can", "voi", "tu", "nay", "do", "o",
    "bai", "hat", "ky", "thuat", "am", "nhac", "ly", "mot",
    "cac", "nhung", "theo", "duoc", "hay", "la", "co the",
}
GENERIC_TOPIC_WORDS = {
    "nhac", "ly", "am", "ky", "hieu", "cach", "phuong", "phap",
    "loai", "dang", "khai", "niem", "co", "ban", "phan", "biet",
    "so", "sanh", "khac", "nhau", "nhip", "not", "dau", "hop",
}

FIELD_LABELS_VI = {
    "definition": "Định nghĩa", "meaning": "Ý nghĩa",
    "description": "Mô tả", "summary": "Tóm tắt",
    "explanation": "Giải thích", "function": "Chức năng",
    "role": "Vai trò", "purpose": "Mục đích",
    "application": "Ứng dụng", "usage": "Cách sử dụng",
    "common_use": "Cách sử dụng phổ biến", "instruments": "Nhạc cụ",
    "structure": "Cấu trúc", "components": "Thành phần",
    "basic_components": "Thành phần cơ bản", "basic_elements": "Yếu tố cơ bản",
    "elements": "Các yếu tố", "members": "Các thành phần",
    "parts": "Các phần", "formula": "Công thức",
    "semitone_formula": "Công thức bán cung", "interval_pattern": "Mẫu khoảng cách",
    "types": "Các loại", "variants": "Các dạng", "categories": "Các nhóm",
    "forms": "Các hình thức", "kinds": "Các kiểu",
    "rules": "Quy tắc", "steps": "Các bước", "procedure": "Quy trình",
    "process": "Quy trình", "sequence": "Trình tự", "order": "Thứ tự",
    "sharp_order": "Thứ tự dấu thăng", "flat_order": "Thứ tự dấu giáng",
    "reading_steps": "Các bước đọc", "reading_method": "Phương pháp đọc",
    "construction_method": "Cách xây dựng", "methods": "Các phương pháp",
    "relationship": "Mối quan hệ", "reverse_relationship": "Quan hệ ngược lại",
    "comparison": "So sánh", "differences": "Điểm khác nhau",
    "similarities": "Điểm giống nhau", "position": "Vị trí",
    "location": "Vị trí", "reference_position": "Vị trí quy ước",
    "reference_note": "Nốt mốc", "symbol": "Ký hiệu",
    "symbols": "Các ký hiệu", "notation": "Cách ghi ký hiệu",
    "notation_system": "Hệ thống ký hiệu", "appearance": "Hình dạng",
    "characteristics": "Đặc điểm", "features": "Đặc trưng",
    "properties": "Tính chất", "quality": "Chất lượng",
    "main_characteristic": "Đặc điểm chính", "sound_effect": "Hiệu quả âm thanh",
    "operation": "Cách hoạt động", "duration": "Trường độ",
    "note_values": "Các giá trị nốt nhạc", "rest_values": "Các giá trị dấu lặng",
    "equivalent_quarter_notes": "Quy đổi theo nốt đen", "counting": "Cách đếm",
    "time_signature": "Số chỉ nhịp", "upper_number": "Số phía trên",
    "lower_number": "Số phía dưới", "beat_pattern": "Mẫu phách",
    "main_beats": "Số phách chính", "beat_unit": "Đơn vị phách",
    "common_time_signatures": "Các số chỉ nhịp thường gặp",
    "simple_meter": "Nhịp đơn", "compound_meter": "Nhịp kép",
    "examples": "Ví dụ", "example": "Ví dụ", "result": "Kết quả",
    "common_mistakes": "Những lỗi thường gặp", "related_terms": "Thuật ngữ liên quan",
    "notes": "Các nốt", "name": "Tên", "english": "Tên tiếng Anh",
    "degree": "Bậc", "step": "Bước", "number": "Số lượng",
    "value": "Giá trị", "relative_order": "Thứ tự tương đối",
    "pitch_change": "Sự thay đổi cao độ", "notation_contexts": "Ngữ cảnh ký âm",
    "main_note": "Nốt chính", "auxiliary_note": "Nốt phụ",
    "ascending_notes": "Các nốt đi lên", "descending_notes": "Các nốt đi xuống",
    "line_notes_bottom_to_top": "Các nốt trên dòng kẻ từ dưới lên",
    "space_notes_bottom_to_top": "Các nốt trong khe từ dưới lên",
    "sharp_keys": "Các giọng có dấu thăng", "flat_keys": "Các giọng có dấu giáng",
    "italian_terms": "Thuật ngữ tiếng Ý", "bpm_notation": "Ký hiệu BPM",
    "common_progressions_in_c_major": "Các tiến hành hợp âm trong Đô trưởng",
}

INTENT_KEY_FRAGMENTS = {
    "function": ("function", "role", "purpose", "effect"),
    "application": ("application", "usage", "use", "instrument"),
    "structure": ("structure", "component", "element", "member", "part", "formula", "composition"),
    "types": ("type", "variant", "category", "form", "kind", "family", "classification"),
    "order": ("order", "sequence", "direction"),
    "process": ("step", "procedure", "process", "stage", "reading", "construction", "method", "instruction"),
    "methods": ("method", "approach", "technique", "procedure", "reading"),
    "relationship": ("relationship", "relation", "relative", "parallel", "comparison"),
    "comparison": ("comparison", "difference", "similarit", "relationship", "relation"),
    "position": ("position", "location", "placement", "reference_position", "line", "space"),
    "notes_on_staff": ("line_notes", "space_notes", "staff_notes", "notes_on_staff"),
    "symbol": ("symbol", "notation", "appearance", "sign"),
    "characteristics": ("characteristic", "feature", "property", "quality", "pattern", "sound_effect"),
    "duration": ("duration", "note_value", "rest_value", "time_signature", "counting", "beat_unit", "equivalent_quarter_notes"),
    "accent": ("accent_pattern", "strong_beat", "weak_beat", "beat_pattern", "pattern"),
    "example": ("example", "sample"),
    "rules": ("rule",),
    "common_mistakes": ("common_mistake", "mistake", "error"),
    "related_terms": ("related_term", "related"),
}


def normalize_text(value: Any) -> str:
    """Chuẩn hóa tiếng Việt nhưng giữ dấu #, b và dấu / trong ký hiệu."""
    text = str(value or "").replace("Đ", "D").replace("đ", "d").lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9/#]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_musical_question(value: Any) -> str:
    """Chuẩn hóa tên nốt tiếng Việt trong ngữ cảnh gam/hợp âm."""
    text = normalize_text(value)
    note_map = {"do": "c", "re": "d", "mi": "e", "fa": "f", "sol": "g", "la": "a", "si": "b"}
    for note_name, letter in note_map.items():
        text = re.sub(rf"\b{note_name}(?=\s+(?:truong|thu)\b)", letter, text)
        text = re.sub(rf"\bnot\s+{note_name}\b", f"not {letter}", text)
    return text


def tokens(value: Any, remove_stopwords: bool = False) -> list[str]:
    normalized = normalize_text(value)
    result = re.findall(r"[a-z]+#?|[0-9]+(?:/[0-9]+)?", normalized)
    if remove_stopwords:
        result = [t for t in result if t not in QUESTION_STOPWORDS and t not in GENERIC_TOPIC_WORDS]
    return result


def phrase_in_query(phrase: Any, query_normalized: str) -> bool:
    candidate = normalize_text(phrase)
    if not candidate:
        return False
    return f" {candidate} " in f" {query_normalized} "


def iter_nodes(value: Any, path: tuple[str, ...] = ()):
    """Duyệt dict/list đệ quy, trả về mọi object dict cùng đường dẫn."""
    if isinstance(value, dict):
        yield value, path
        for key, child in value.items():
            key_text = str(key)
            if key_text.startswith("_"):
                continue
            if key_text in {"aliases", "synonyms", "keywords", "tags", "related_terms", "common_mistakes"}:
                continue
            if isinstance(child, (dict, list)):
                yield from iter_nodes(child, path + (key_text,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if isinstance(child, (dict, list)):
                yield from iter_nodes(child, path + (str(index),))


def _unit_identity_strings(unit: dict[str, Any]) -> list[str]:
    values = [unit.get("id", ""), unit.get("name", "")]
    # related_terms chỉ dùng để liên kết kiến thức, không phải alias định danh;
    # dùng chúng như alias sẽ khiến nhiều chủ đề bị khớp nhầm.
    for field in ("aliases",):
        data = unit.get(field, [])
        if isinstance(data, list):
            values.extend(x for x in data if isinstance(x, str))
        elif isinstance(data, str):
            values.append(data)
    return [str(x) for x in values if str(x).strip()]


def _identity_score(query: str, unit: dict[str, Any]) -> float:
    qn = normalize_text(query)
    q_tokens = set(tokens(query, remove_stopwords=True))
    if not q_tokens:
        return 0.0

    best = 0.0
    for label in _unit_identity_strings(unit):
        ln = normalize_text(label)
        lt = set(tokens(label, remove_stopwords=True))
        if not ln:
            continue
        if phrase_in_query(label, qn):
            # Cho phép alias khái niệm cha (ví dụ "hợp âm") được khớp
            # nguyên cụm, kể cả khi từng từ là token chung.
            best = max(best, 0.90 + min(len(lt), 5) * 0.025)
            continue
        if not lt:
            continue
        shared = q_tokens & lt
        if not shared:
            continue
        precision = len(shared) / max(1, len(lt))
        recall = len(shared) / max(1, len(q_tokens))
        f1 = 2 * precision * recall / max(0.0001, precision + recall)
        best = max(best, f1)
    return best


def _intent_fit_score(unit: dict[str, Any], intent: str) -> float:
    fragments = INTENT_KEY_FRAGMENTS.get(intent, ())
    if not fragments:
        return 0.0
    found = 0
    if intent in {"function", "application", "rules", "common_mistakes", "related_terms"}:
        root_value = unit.get(intent)
        if root_value not in (None, "", [], {}):
            found += 3
    for node, _ in iter_nodes(unit.get("structure", {})):
        for key, value in node.items():
            k = str(key).lower()
            if any(fragment in k for fragment in fragments) and value not in (None, "", [], {}):
                found += 1
    score = min(0.20, found * 0.025)
    structure = unit.get("structure", {})
    if intent == "accent":
        if isinstance(structure, dict) and "accent_patterns" in structure:
            score += 0.65
        if isinstance(structure, dict) and ("strong_beat" in structure or "weak_beat" in structure):
            score += 0.20
    if intent in {"definition", "general"}:
        return (0.05 if unit.get("definition") else 0.0) + score
    return score


def infer_intent(query: str) -> str:
    q = normalize_text(query)

    if any(x in q for x in ("khac nhau", "phan biet", "so sanh", "giong nhau")):
        return "comparison"
    # Ý hỏi trường độ cần ưu tiên hơn cụm "các loại".
    if any(x in q for x in ("truong do", "keo dai", "bao lau", "may phach", "may not den")):
        return "duration"
    if "phach" in q and any(x in q for x in ("manh", "nhe", "nhan", "trong am")):
        return "accent"
    if any(x in q for x in ("thuoc loai", "loai nhip nao", "bao nhieu loai", "cac loai", "nhung loai", "co may loai", "cac dang", "nhung dang")):
        return "types"
    if "thu tu nhien" not in q and any(x in q for x in ("thu tu", "theo thu tu", "xep theo")):
        return "order"
    if any(x in q for x in ("cac buoc", "quy trinh", "trinh tu", "tien hanh", "thuc hien nhu the nao", "doc nhu the nao", "cach xac dinh", "xac dinh nhu the nao")):
        return "process"
    if any(x in q for x in ("phuong phap", "cac cach", "lam the nao de")):
        return "methods"
    if any(x in q for x in ("quan he", "lien he", "tuong quan", "song song voi", "cung ten voi")):
        return "relationship"
    if any(x in q for x in ("tac dung", "chuc nang", "vai tro", "de lam gi")):
        return "function"
    if any(x in q for x in ("ung dung", "su dung", "duoc dung", "thuong dung", "ap dung")):
        return "application"
    if any(x in q for x in ("vi du", "cho vi du", "lay vi du", "minh hoa")):
        return "example"
    if any(x in q for x in ("loi thuong gap", "de nham", "nham lan", "sai lam")):
        return "common_mistakes"
    if any(x in q for x in ("nam o dau", "vi tri", "dong nao", "khe nao", "nam tren", "dat o")):
        return "position"
    if any(x in q for x in ("ky hieu", "hinh dang", "bieu tuong", "viet nhu the nao")):
        return "symbol"
    if any(x in q for x in ("dac diem", "tinh chat", "nhan biet", "co nhung gi")):
        return "characteristics"
    if any(x in q for x in ("gom nhung not", "cau tao", "cong thuc", "thanh phan", "gom boi")):
        return "structure"
    if any(x in q for x in ("la gi", "la sao", "nghia la sao", "co nghia la gi", "khai niem", "duoc hieu la gi")):
        return "definition"
    return "general"


CATEGORY_PHRASES = (
    "hop am", "gam", "giong", "quang", "ky hieu dieu huong",
    "cau truc ban nhac", "cuong do", "toc do", "khuong nhac",
    "nhip", "tiet tau", "trang tri",
)


def _category_score(query: str, unit: dict[str, Any]) -> float:
    qn = normalize_text(query)
    unit_category = normalize_text(unit.get("_category_name", unit.get("category_name", "")))
    explicit = [phrase for phrase in CATEGORY_PHRASES if phrase_in_query(phrase, qn)]
    if not explicit:
        return 0.0
    matched = [phrase for phrase in explicit if phrase in unit_category]
    if matched:
        return 0.65
    # Tránh một chủ đề khác chiếm kết quả chỉ vì từ đa nghĩa như "dung".
    return -0.50


def select_unit(
    query: str,
    knowledge_units: list[dict[str, Any]],
    ranked_results: list[dict[str, Any]] | None = None,
    intent: str | None = None,
) -> dict[str, Any] | None:
    """Chọn đơn vị dựa trên tên/ID/alias, không lấy top Reranker mù quáng."""
    intent = intent or infer_intent(query)
    rank = {
        str(row.get("knowledge_id")): index
        for index, row in enumerate(ranked_results or [])
        if isinstance(row, dict) and row.get("knowledge_id")
    }
    best_unit = None
    best_score = 0.0
    for unit in knowledge_units:
        if not isinstance(unit, dict):
            continue
        ident = _identity_score(query, unit)
        fit = _intent_fit_score(unit, intent)
        category_fit = _category_score(query, unit)
        feature_bonus = 0.0
        structure = unit.get("structure", {})
        qn = normalize_text(query)
        if intent == "order" and isinstance(structure, dict):
            if "thang" in qn and "sharp_order" in structure:
                feature_bonus += 0.75
            if "giang" in qn and "flat_order" in structure:
                feature_bonus += 0.75
            dynamics_symbols = {"pp", "p", "mp", "mf", "f", "ff"}
            if dynamics_symbols.issubset(set(tokens(query))):
                if "relative_order" in structure:
                    feature_bonus += 0.90
            if "cham" in qn and "nhanh" in qn and any(key in structure for key in ("slow", "moderate", "fast")):
                feature_bonus += 0.65
        rank_bonus = 0.0
        uid = str(unit.get("id", ""))
        if uid in rank:
            rank_bonus = max(0.0, 0.025 - rank[uid] * 0.003)
        score = ident + fit + category_fit + feature_bonus + rank_bonus
        if score > best_score:
            best_score = score
            best_unit = unit
    if best_score < 0.34:
        return None
    return best_unit


def _text_for_similarity(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(_text_for_similarity(v) for v in value)
    if isinstance(value, dict):
        return " ".join(_text_for_similarity(v) for v in value.values())
    return str(value) if value is not None else ""


def _similarity(query: str, candidate: str) -> float:
    q = set(tokens(query, remove_stopwords=True))
    c = set(tokens(candidate, remove_stopwords=True))
    if not q or not c:
        return 0.0
    common = q & c
    precision = len(common) / len(c)
    recall = len(common) / len(q)
    return 2 * precision * recall / max(0.0001, precision + recall)


def _format_value(value: Any, depth: int = 0) -> str:
    """Render dữ liệu có cấu trúc thành câu dễ đọc, giữ nguyên dữ liệu."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Có" if value else "Không"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    if depth >= 6:
        return ""
    if isinstance(value, list):
        parts = []
        for item in value:
            part = _format_value(item, depth + 1)
            if part:
                parts.append(part)
        return "; ".join(parts)
    if isinstance(value, dict):
        preferred = ("name", "title", "label", "type", "time_signature", "symbol", "component", "interval")
        title = next((str(value[k]) for k in preferred if isinstance(value.get(k), (str, int, float)) and str(value[k]).strip()), "")
        parts = []
        for key, child in value.items():
            key_s = str(key)
            if key_s in preferred or key_s.startswith("_"):
                continue
            if key_s in {"aliases", "synonyms", "keywords", "tags"}:
                continue
            part = _format_value(child, depth + 1)
            if not part:
                continue
            label = FIELD_LABELS_VI.get(key_s, key_s.replace("_", " ").capitalize())
            parts.append(f"{label}: {part}")
        body = "; ".join(parts)
        if title and body:
            return f"{title}: {body}"
        return title or body
    return str(value)


def _find_signature(
    query: str,
    unit: dict[str, Any],
    intent: str,
) -> dict[str, Any] | None:
    signatures = re.findall(r"(?<!\d)(\d{1,2}\s*/\s*\d{1,2})(?!\d)", str(query))
    if len(signatures) != 1:
        return None
    target = re.sub(r"\s+", "", signatures[0])
    candidates = []
    for node, path in iter_nodes(unit.get("structure", {})):
        value = node.get("time_signature") or node.get("signature")
        if value is None or re.sub(r"\s+", "", str(value)) != target:
            continue
        score = 0
        if node.get("meaning") or node.get("definition"):
            score += 5
        if node.get("counting"):
            score += 1
        if intent == "types" and (node.get("type") or node.get("category") or "simple_meter" in path or "compound_meter" in path):
            score += 8
        q_tokens = set(tokens(query, remove_stopwords=True))
        if intent == "accent" and (node.get("pattern") or node.get("beat_pattern")):
            score += 12
        if "dem" in normalize_text(query) and node.get("counting"):
            score += 10
        candidates.append((score, node, path))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    score, node, path = candidates[0]
    # Ở intent general/definition cần record có meaning, tránh lấy bảng nhấn phách.
    if intent in {"general", "definition"} and not (node.get("meaning") or node.get("definition")):
        return None
    return {"node": node, "path": path, "identifier": target, "score": score}


def _find_best_example(
    query: str,
    unit: dict[str, Any],
) -> dict[str, Any] | None:
    examples = unit.get("examples", [])
    if not isinstance(examples, list):
        return None
    best = None
    best_score = 0.0
    q_norm = normalize_text(query)
    for example in examples:
        if not isinstance(example, dict):
            continue
        question = example.get("question")
        if not isinstance(question, str) or not question.strip():
            continue
        score = _similarity(query, question)
        q_sig = re.findall(r"(?<!\d)(\d{1,2}\s*/\s*\d{1,2})(?!\d)", q_norm)
        e_sig = re.findall(r"(?<!\d)(\d{1,2}\s*/\s*\d{1,2})(?!\d)", normalize_text(question))
        if q_sig and e_sig and re.sub(r"\s+", "", q_sig[0]) == re.sub(r"\s+", "", e_sig[0]):
            score += 0.35
        # Ưu tiên Q/A rõ ràng; các ví dụ dạng kết quả cũng được hỗ trợ.
        if example.get("answer"):
            score += 0.02
        elif example.get("result"):
            score += 0.01
        if score > best_score:
            best_score = score
            best = example
    if best is None or best_score < 0.48:
        return None
    return best



def _specific_identifiers(text: str) -> tuple[set[str], set[str]]:
    """Lấy số chỉ nhịp và tên nốt/hợp âm nêu tường minh để tránh ghép sai ví dụ."""
    raw = normalize_text(text)
    signatures = {
        re.sub(r"\s+", "", x)
        for x in re.findall(r"(?<!\d)(\d{1,2}\s*/\s*\d{1,2})(?!\d)", raw)
    }
    notes = set()
    # Nốt/hợp âm có dấu hiệu rõ: nốt C, C trưởng/thứ, C7, Am7, C/E...
    for match in re.finditer(r"\b(?:not|hop am)\s+([a-g])(?:#|b)?\b", raw):
        notes.add(match.group(1))
    for match in re.finditer(r"\b([a-g])(?:#|b)?\s+(?:truong|thu)\b", raw):
        notes.add(match.group(1))
    # Tên nốt tiếng Việt sau cụm hợp âm/gam, ví dụ "Hợp âm Đô trưởng".
    vietnamese_notes = {"do": "c", "re": "d", "mi": "e", "fa": "f", "sol": "g", "la": "a", "si": "b"}
    for match in re.finditer(r"\b(?:hop am|gam)\s+(do|re|mi|fa|sol|la|si)\s+(?:truong|thu)\b", raw):
        notes.add(vietnamese_notes[match.group(1)])
    for match in re.finditer(r"\b([a-g](?:#|b)?(?:maj7|m7|dim7|dim|aug|sus2|sus4|add9|m|7))\b", raw):
        notes.add(match.group(1))
    for match in re.finditer(r"\b([a-g](?:#|b)?)/([a-g](?:#|b)?)\b", raw):
        notes.add(match.group(1))
        notes.add(match.group(2))
    return signatures, notes


def _find_global_example(
    query: str,
    knowledge_units: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Tìm câu hỏi mẫu trong toàn bộ 131 đơn vị, không chỉ top-k Reranker."""
    best = None
    best_score = 0.0
    q_norm = normalize_musical_question(query)
    q_signatures, q_notes = _specific_identifiers(query)

    for unit in knowledge_units:
        if _category_score(query, unit) < 0:
            continue
        examples = unit.get("examples", [])
        if not isinstance(examples, list):
            continue
        identity = _identity_score(query, unit)
        for example in examples:
            if not isinstance(example, dict):
                continue
            question = example.get("question")
            if not isinstance(question, str) or not question.strip():
                continue
            e_signatures, e_notes = _specific_identifiers(question)
            # Không dùng câu hỏi mẫu về C để trả lời cho câu hỏi về G,
            # hoặc dùng một số chỉ nhịp khác với số người dùng nêu.
            if q_signatures and e_signatures and q_signatures != e_signatures:
                continue
            if q_notes and e_notes and q_notes != e_notes:
                continue
            e_norm = normalize_musical_question(question)
            score = 1.0 if q_norm == e_norm else _similarity(q_norm, e_norm)
            if q_signatures and e_signatures and q_signatures == e_signatures:
                score += 0.25
            if q_notes and e_notes and q_notes == e_notes:
                score += 0.12
            if identity > 0:
                score += min(identity, 1.0) * 0.08
            if example.get("answer"):
                score += 0.015
            if score > best_score:
                best_score = score
                best = {"unit": unit, "example": example, "score": score}

    if best is None or best_score < 0.68:
        return None
    return best


def _find_global_signature_record(
    query: str,
    knowledge_units: list[dict[str, Any]],
    intent: str,
) -> dict[str, Any] | None:
    signatures = re.findall(r"(?<!\d)(\d{1,2}\s*/\s*\d{1,2})(?!\d)", str(query))
    if len(signatures) != 1:
        return None
    target = re.sub(r"\s+", "", signatures[0])
    qn = normalize_text(query)
    scored = []

    for unit in knowledge_units:
        if _category_score(query, unit) < 0:
            continue
        identity = _identity_score(query, unit)
        for node, path in iter_nodes(unit.get("structure", {})):
            value = node.get("time_signature") or node.get("signature")
            if value is None or re.sub(r"\s+", "", str(value)) != target:
                continue
            score = identity + _category_score(query, unit)
            if intent in {"definition", "general"}:
                if node.get("meaning") or node.get("definition"):
                    score += 5
                if node.get("counting"):
                    score += 0.5
            elif intent == "types":
                if any(part in path for part in ("simple_meter", "compound_meter", "common_types")):
                    score += 8
                if node.get("main_beats") is not None or node.get("beat_unit"):
                    score += 1
            elif intent == "accent":
                if node.get("pattern") or node.get("beat_pattern"):
                    score += 10
                if "accent_patterns" in path:
                    score += 5
            elif intent == "duration":
                if node.get("counting") or node.get("duration"):
                    score += 2
            if "dem" in qn and node.get("counting"):
                score += 5
            scored.append((score, unit, node, path))

    if not scored:
        return None
    scored.sort(key=lambda row: row[0], reverse=True)
    score, unit, node, path = scored[0]

    if intent in {"definition", "general"}:
        meaning = node.get("meaning") or node.get("definition")
        if meaning:
            meaning = str(meaning).strip()
            if meaning:
                answer = f"Trong nhịp {target}, {meaning[0].lower() + meaning[1:]}"
                if node.get("counting"):
                    answer += f" Cách đếm: {_format_value(node['counting'])}."
                return {"unit": unit, "node": node, "answer": answer, "identifier": target}

    if intent == "types":
        detail_fields = ("main_beats", "beat_unit", "beat_pattern", "characteristics", "counting")
        details = []
        for field in detail_fields:
            if node.get(field) not in (None, "", [], {}):
                label = FIELD_LABELS_VI.get(field, field)
                details.append(f"{label}: {_format_value(node[field])}")
        if details:
            return {"unit": unit, "node": node, "answer": f"Nhịp {target}: " + "; ".join(details), "identifier": target}

    if intent == "accent":
        pattern = node.get("pattern") or node.get("beat_pattern")
        if pattern:
            return {"unit": unit, "node": node, "answer": f"Trong nhịp {target}, mẫu phách là: {_format_value(pattern)}. Cách đếm: {_format_value(node.get('counting', ''))}.", "identifier": target}

    if intent == "duration" and node.get("counting"):
        return {"unit": unit, "node": node, "answer": f"Trong nhịp {target}, cách đếm là {_format_value(node['counting'])}.", "identifier": target}

    return None


def _format_example(example: dict[str, Any]) -> str:
    if example.get("answer"):
        return str(example["answer"]).strip()
    parts = []
    if example.get("step_by_step"):
        steps = example["step_by_step"]
        if isinstance(steps, list):
            parts.extend(f"Bước {i}: {str(step).strip()}" for i, step in enumerate(steps, 1))
        else:
            parts.append(_format_value(steps))
    for field in ("result", "explanation", "reasoning"):
        if example.get(field):
            parts.append(str(example[field]).strip())
    if not parts:
        parts = [_format_value(example)]
    return " ".join(x for x in parts if x)


def _matches_intent_key(key: str, intent: str) -> bool:
    fragments = INTENT_KEY_FRAGMENTS.get(intent, ())
    return any(fragment in key.lower() for fragment in fragments)


def _extract_intent_content(
    unit: dict[str, Any],
    intent: str,
    query: str,
) -> str:
    """Lấy dữ liệu phù hợp từ root fields và toàn bộ structure."""
    if intent in {"definition", "general"}:
        for field in ("definition", "description", "meaning", "summary"):
            value = unit.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()

    root_fields = {
        "function": ("function",),
        "application": ("application",),
        "rules": ("rules",),
        "common_mistakes": ("common_mistakes",),
        "related_terms": ("related_terms",),
        "structure": ("structure",),
        "types": ("structure",),
        "order": ("structure", "rules"),
        "process": ("structure", "rules"),
        "methods": ("structure", "application", "rules"),
        "relationship": ("structure",),
        "comparison": ("structure",),
        "position": ("structure",),
        "notes_on_staff": ("structure",),
        "symbol": ("structure",),
        "characteristics": ("structure",),
        "duration": ("structure",),
        "example": ("structure", "examples"),
        "accent": ("structure",),
    }.get(intent, ("structure",))

    extracted: list[tuple[int, str, str]] = []
    seen = set()
    for root_field in root_fields:
        value = unit.get(root_field)
        if value in (None, "", [], {}):
            continue
        if root_field == "structure":
            for node, path in iter_nodes(value):
                if intent in {"process", "methods", "order"} and ("step" in node or any(str(k).startswith("step_") for k in node)) and (node.get("name") or node.get("description") or node.get("explanation")):
                    step_number = node.get("step")
                    title = node.get("name") or node.get("title") or ""
                    detail = node.get("description") or node.get("explanation") or node.get("definition") or ""
                    step_text = " ".join(x for x in (str(title).strip(), str(detail).strip()) if x)
                    if step_number is not None:
                        step_text = f"Bước {step_number}: {step_text}"
                    if step_text:
                        identity = ("step_record", step_text)
                        if identity not in seen:
                            seen.add(identity)
                            extracted.append((0, "", step_text))
                for key, child in node.items():
                    key_s = str(key).lower()
                    if key_s in {"step", "name", "title", "description", "explanation"} and intent in {"process", "methods", "order"} and ("step" in node or any(str(k).startswith("step_") for k in node)):
                        continue
                    if intent == "order":
                        qn = normalize_text(query)
                        if "thang" in qn and key_s == "flat_order":
                            continue
                        if "giang" in qn and key_s == "sharp_order":
                            continue
                    if key_s.startswith("_") or key_s in {"aliases", "keywords", "tags", "related_terms"}:
                        continue
                    if not _matches_intent_key(key_s, intent):
                        # Với hỏi cấu tạo, lấy các trường con có nội dung mô tả.
                        if intent == "structure" and key_s in {"description", "explanation", "notes", "components"}:
                            pass
                        else:
                            continue
                    rendered = _format_value(child)
                    if not rendered:
                        continue
                    identity = (key_s, rendered)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    label = FIELD_LABELS_VI.get(key_s, key_s.replace("_", " ").capitalize())
                    # Step key được sắp xếp theo phần số để giữ trình tự.
                    step_match = re.fullmatch(r"step_(\d+)", key_s)
                    if step_match:
                        label = f"Bước {step_match.group(1)}"
                    priority = 0 if any(q in key_s for q in tokens(query, remove_stopwords=True)) else 1
                    extracted.append((priority, label, rendered))
        elif isinstance(value, list):
            if root_field == "rules" and intent == "order":
                qn = normalize_text(query)
                wanted = "thang" if "thang" in qn else "giang" if "giang" in qn else ""
                value = [
                    item for item in value
                    if isinstance(item, str)
                    and "thu tu" in normalize_text(item)
                    and (not wanted or wanted in normalize_text(item))
                ]
            rendered_items = [_format_value(item) for item in value]
            rendered_items = [x for x in rendered_items if x]
            if rendered_items:
                label = FIELD_LABELS_VI.get(root_field, root_field.replace("_", " ").capitalize())
                extracted.append((1, label, "; ".join(rendered_items)))
        else:
            rendered = _format_value(value)
            if rendered:
                extracted.append((1, FIELD_LABELS_VI.get(root_field, root_field), rendered))

    if not extracted:
        return ""

    extracted.sort(key=lambda item: item[0])
    parts = [f"{label}: {content}" if label else content for _, label, content in extracted[:8]]
    return " ".join(parts)


def _specific_value_answer(query: str, unit: dict[str, Any], intent: str) -> str:
    """Trả lời từ bản ghi cụ thể trong structure nếu query có mã nhận diện."""
    matched = _find_signature(query, unit, intent)
    if not matched:
        return ""
    node = matched["node"]
    identifier = matched["identifier"]
    q = normalize_text(query)
    if "phach" in q and any(x in q for x in ("manh", "nhe", "nhan", "trong am")) and node.get("pattern"):
        return f"Trong nhịp {identifier}, mẫu phách là: {_format_value(node['pattern'])}. Cách đếm: {_format_value(node.get('counting', ''))}."
    if intent == "accent":
        pattern = node.get("pattern") or node.get("beat_pattern")
        if pattern:
            return f"Trong nhịp {identifier}, mẫu phách là: {_format_value(pattern)}. Cách đếm: {_format_value(node.get('counting', ''))}."
    if intent == "types":
        details = []
        for field in ("type", "category", "main_beats", "beat_unit", "beat_pattern", "characteristics", "counting"):
            if node.get(field) not in (None, "", [], {}):
                details.append(f"{FIELD_LABELS_VI.get(field, field)}: {_format_value(node[field])}")
        if details:
            return f"Nhịp {identifier}: " + "; ".join(details)
    meaning = node.get("meaning") or node.get("definition") or node.get("characteristics")
    if meaning:
        parts = [f"Trong nhịp {identifier}, {str(meaning).strip()}"]
        if node.get("counting"):
            parts.append(f"Cách đếm: {_format_value(node['counting'])}.")
        return " ".join(parts)
    return _format_value(node)


class JSONKnowledgeEngine:
    """Bộ xử lý Q&A dùng trực tiếp 131 đơn vị trong 11 file JSON."""

    def __init__(self, knowledge_units: list[dict[str, Any]]):
        self.knowledge_units = [u for u in knowledge_units if isinstance(u, dict)]

    def generate(
        self,
        query: str,
        ranked_results: list[dict[str, Any]] | None = None,
        intent: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            return {"answer": NOT_FOUND_ANSWER, "unit": None, "answer_type": "not_found"}

        intent = intent or infer_intent(query)

        # 1. Tìm bản ghi định danh cụ thể trong toàn bộ kho JSON trước.
        # Ví dụ: 3/4 phải được xử lý theo ý định (ý nghĩa/loại nhịp/phách mạnh).
        global_signature = _find_global_signature_record(
            query, self.knowledge_units, intent
        )
        if global_signature:
            return {
                "answer": global_signature["answer"],
                "unit": global_signature["unit"],
                "answer_type": "specific_json_record",
            }

        # 2. Tìm câu hỏi mẫu phù hợp trên toàn bộ kho JSON.
        # Đây là cơ chế quan trọng để không dùng nhầm ví dụ C thay cho G,
        # hoặc một ví dụ cùng từ khóa nhưng khác khái niệm.
        aggregate_intents = {"order", "types", "accent", "common_mistakes", "rules", "related_terms"}
        asks_for_all_rest_values = (
            intent == "duration"
            and "dau lang" in normalize_text(query)
            and any(term in normalize_text(query) for term in ("cac loai", "nhung loai", "tat ca", "moi loai"))
        )
        global_example = None
        if intent not in aggregate_intents and not asks_for_all_rest_values:
            global_example = _find_global_example(query, self.knowledge_units)
        if global_example:
            example_unit = global_example["unit"]
            answer = _format_example(global_example["example"])
            if answer:
                return {"answer": answer, "unit": example_unit, "answer_type": "matched_example"}

        unit = select_unit(query, self.knowledge_units, ranked_results, intent)
        if unit is None:
            return {"answer": NOT_FOUND_ANSWER, "unit": None, "answer_type": "topic_not_found"}

        # 2. Bản ghi định danh cụ thể, ví dụ 3/4.
        specific = _specific_value_answer(query, unit, intent)
        if specific:
            return {"answer": specific, "unit": unit, "answer_type": "specific_json_record"}

        # 3. Trích xuất theo ý định từ tất cả các nhánh JSON.
        content = _extract_intent_content(unit, intent, query)
        if content:
            return {"answer": content, "unit": unit, "answer_type": intent}

        # 4. Không fallback sang một chủ đề khác. Chỉ cho câu hỏi khái niệm
        # phép dùng definition; câu hỏi chuyên biệt thiếu trường thì báo thiếu.
        if intent in {"definition", "general"} and unit.get("definition"):
            return {"answer": str(unit["definition"]).strip(), "unit": unit, "answer_type": "definition"}

        return {"answer": NOT_FOUND_ANSWER, "unit": unit, "answer_type": "insufficient_data"}
