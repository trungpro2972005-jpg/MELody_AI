
import re
from typing import Any

from modules.config import DEFAULT_TOP_K

from modules.knowledge_loader import (
    load_knowledge_units,
    KnowledgeLoaderError,
)

from modules.retrieval import (
    RetrievalEngine,
    RetrievalError,
    normalize_text,
    tokenize,
)

from modules.reranker import (
    Reranker,
    RerankerError,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

EXAMPLE_MATCH_THRESHOLD = 0.80
MAX_FUNCTION_ITEMS = 2

OUT_OF_DOMAIN_RESPONSE = (
    "Xin lỗi, mình chỉ hỗ trợ giải đáp các câu hỏi "
    "về nhạc lý cơ bản. Bạn hãy thử đặt câu hỏi "
    "liên quan đến âm nhạc nhé!"
)

STOPWORDS = {
    "la", "gi", "nhu", "the", "nao",
    "trong", "cua", "co", "nhung",
    "mot", "cac", "cho", "hay", "va",
    "duoc", "khong", "tai", "sao",
    "gom", "ve", "bao", "nhieu",
    "hop", "am", "nhac", "ban",
    "khac", "phan", "biet", "so", "sanh",
    "se", "vay", "co", "la", "nhung",
}

NOTE_MAPPING = {
    "do": "c",
    "re": "d",
    "mi": "e",
    "fa": "f",
    "sol": "g",
    "la": "a",
    "si": "b",
}

MUSIC_DOMAIN_TERMS = {
    "am nhac",
    "nhac ly",
    "nhac",
    "music",
    "music theory",
    "ban nhac",
    "not nhac",
    "khuong nhac",
    "hop am",
    "hoa am",
    "giai dieu",
    "gam",
    "giong",
    "quang",
    "nhip",
    "tiet tau",
    "dau lang",
    "dau hoa",
    "dau thang",
    "dau giang",
    "dau binh",
    "cao do",
    "truong do",
    "cuong do",
    "toc do",
    "ky hieu am nhac",
    "ky hieu dieu huong",
    "khoa sol",
    "khoa fa",
    "khoa do",
    "not den",
    "not trang",
    "not tron",
    "not moc don",
    "not moc kep",
    "hop am truong",
    "hop am thu",
    "hop am bay",
    "hop am giam",
    "hop am tang",
    "hop am rai",
    "hop am dao",
    "nhac cu",
    "doc not",
    "doc ban nhac",
    "doc nhac",
    "phach",
    "nhip do",
    "nhip kep",
    "hoa bieu",
    "hoa am chu",
    "hoa am at",
    "tien hanh hoa am",
    "not goc",
    "not bass",
    "not be",
    "not thang",
    "not giang",
    "not tu nhien",
    "quang ba",
    "quang bon",
    "quang nam",
    "legato",
    "staccato",
    "fermata",
    "crescendo",
    "diminuendo",
    "arpeggio",
    "tempo",
    "melody",
    "harmony",
    "chord",
    "major chord",
    "minor chord",
    "treble clef",
    "bass clef",
    "time signature",
    "key signature",
    "rest",
    "rhythm",
    "interval",
    "scale",
}

CHORD_SYMBOL_PATTERN = re.compile(
    r"(?<![a-z0-9])"
    r"[a-g](?:#|b)?"
    r"(?:maj7|m7|dim7|dim|aug|sus2|sus4|add9|m|7)"
    r"(?![a-z0-9])"
)

NOTE_SYMBOL_PATTERN = re.compile(
    r"\bnot\s+[a-g]\b"
)


class ResponseGeneratorError(Exception):
    """Lỗi trong quá trình tạo câu trả lời."""


# ============================================================
# 2. QUESTION NORMALIZATION
# ============================================================

def normalize_question(text: str) -> str:
    """
    Chuẩn hóa câu hỏi và tên nốt tiếng Việt.
    Ví dụ: Đô trưởng -> C trưởng.
    """

    # Một số hàm chuẩn hóa bỏ ký tự "đ" thay vì chuyển thành "d".
    # Chuẩn hóa riêng trước để không mất tên nốt Đô và các từ tiếng Việt
    # bắt đầu bằng đ (độ, định, điệu, được, ...).
    text = str(text).replace("Đ", "D").replace("đ", "d")
    text = normalize_text(text)

    for note_name, letter in NOTE_MAPPING.items():
        text = re.sub(
            rf"\b{note_name}\s+(?=truong|thu)\b",
            letter + " ",
            text,
        )

    return text


def get_meaningful_tokens(text: str) -> set[str]:
    """Lấy các từ khóa chính trong câu hỏi."""

    return {
        token
        for token in tokenize(normalize_question(text))
        if token not in STOPWORDS
    }


# ============================================================
# 3. CHECK MUSIC DOMAIN
# ============================================================

def build_domain_phrases(
    knowledge_units: list[dict[str, Any]],
) -> set[str]:
    """Xây dựng danh sách thuật ngữ âm nhạc từ JSON."""

    phrases = set(MUSIC_DOMAIN_TERMS)

    def add_phrase(value: Any) -> None:
        if not isinstance(value, str) or not value.strip():
            return

        normalized = normalize_question(value)
        tokens = tokenize(normalized)

        if not tokens:
            return

        if len(tokens) >= 2:
            phrases.add(" ".join(tokens))

        elif len(tokens[0]) >= 5 and tokens[0] not in STOPWORDS:
            phrases.add(tokens[0])

    nested_label_fields = (
        "name", "title", "label", "concept", "term",
        "display_name", "canonical_name", "english_name",
        "symbol_name", "aliases", "synonyms",
    )
    non_concept_keys = {
        "definition", "description", "summary", "content",
        "function", "application", "structure", "examples",
        "reasoning", "source", "source_file", "page",
        "reference_position", "reference_note",
        "line_notes_bottom_to_top", "space_notes_bottom_to_top",
        "common_use", "keywords", "tags", "topics",
    }

    def add_nested_phrases(value: Any) -> None:
        """Thu thập tên/alias của các khái niệm ở mọi cấp JSON."""
        if isinstance(value, dict):
            for field in nested_label_fields:
                label_value = value.get(field)
                if isinstance(label_value, str):
                    add_phrase(label_value)
                elif isinstance(label_value, list):
                    for label in label_value:
                        add_phrase(label)

            for key, child in value.items():
                if key == "examples":
                    continue
                # Các khóa dạng treble_clef, rest_values... có thể
                # chứa tên khái niệm hữu ích cho nhận diện lĩnh vực.
                if "_" in str(key) and key not in non_concept_keys:
                    add_phrase(str(key).replace("_", " "))
                add_nested_phrases(child)

        elif isinstance(value, list):
            for item in value:
                add_nested_phrases(item)

    for unit in knowledge_units:
        add_phrase(unit.get("name"))
        add_phrase(unit.get("_category_name"))

        aliases = unit.get("aliases", [])

        if isinstance(aliases, list):
            for alias in aliases:
                add_phrase(alias)

        examples = unit.get("examples", [])

        if isinstance(examples, list):
            for example in examples:
                if isinstance(example, dict):
                    add_phrase(example.get("question"))

        # Bổ sung thuật ngữ nằm trong structure hoặc các nhánh lồng nhau.
        for field, value in unit.items():
            if field not in {"examples", "_source_file"}:
                add_nested_phrases(value)

    return phrases


def is_music_related_query(
    query: str,
    domain_phrases: set[str],
) -> bool:
    """Kiểm tra câu hỏi có thuộc lĩnh vực âm nhạc hay không."""

    normalized = normalize_question(query)
    tokens = tokenize(normalized)
    normalized_query = " ".join(tokens)
    padded_query = f" {normalized_query} "

    # Kiểm tra thêm bản chuẩn hóa chưa đổi tên nốt thành chữ cái.
    # Điều này giữ được các câu như “Đô trưởng và La thứ có quan hệ thế nào?”.
    raw_text = str(query).replace("Đ", "D").replace("đ", "d")
    raw_normalized = " ".join(tokenize(normalize_text(raw_text)))
    raw_padded = f" {raw_normalized} "

    for phrase in domain_phrases:
        phrase_tokens = tokenize(normalize_question(phrase))

        if not phrase_tokens:
            continue

        normalized_phrase = " ".join(phrase_tokens)

        if (
            f" {normalized_phrase} " in padded_query
            or f" {normalized_phrase} " in raw_padded
        ):
            return True

    raw_tokens = set(raw_normalized.split())
    note_names = {"do", "re", "mi", "fa", "sol", "la", "si"}
    if (
        raw_tokens & note_names
        and ({"truong", "thu"} & raw_tokens)
        and any(word in raw_tokens for word in {"gam", "giong", "hoa", "bieu", "quan", "he"})
    ):
        return True

    if CHORD_SYMBOL_PATTERN.search(normalized):
        return True

    if NOTE_SYMBOL_PATTERN.search(normalized):
        return True

    return False


# ============================================================
# 4. MATCH QUESTION WITH JSON EXAMPLES
# ============================================================

def calculate_example_similarity(
    query: str,
    example_question: str,
) -> float:
    """Tính độ tương đồng giữa câu hỏi và câu hỏi mẫu bằng F1."""

    query_tokens = get_meaningful_tokens(query)
    example_tokens = get_meaningful_tokens(example_question)

    if not query_tokens or not example_tokens:
        return 0.0

    common = query_tokens & example_tokens

    precision = len(common) / len(example_tokens)
    recall = len(common) / len(query_tokens)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def find_matching_example(
    query: str,
    ranked_results: list[dict[str, Any]],
    knowledge_map: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Tìm câu hỏi mẫu phù hợp trong các kiến thức đã xếp hạng."""

    best_match = None
    best_score = 0.0
    visited_ids = set()

    for result in ranked_results:
        knowledge_id = result.get("knowledge_id")

        if not knowledge_id or knowledge_id in visited_ids:
            continue

        visited_ids.add(knowledge_id)

        unit = knowledge_map.get(knowledge_id)

        if not unit:
            continue

        # Không lấy câu hỏi mẫu từ một kiến thức khác chủ đề.
        if unit_topic_match_score(query, unit) <= 0:
            continue

        examples = unit.get("examples", [])

        if not isinstance(examples, list):
            continue

        for example in examples:
            if not isinstance(example, dict):
                continue

            question = example.get("question", "")
            answer = example.get("answer", "")

            if not question or not answer:
                continue

            score = calculate_example_similarity(
                query,
                question,
            )

            if score > best_score:
                best_score = score

                best_match = {
                    "knowledge_id": knowledge_id,
                    "question": question,
                    "answer": answer,
                    "reasoning": example.get("reasoning", ""),
                    "similarity": score,
                }

    if best_score >= EXAMPLE_MATCH_THRESHOLD:
        return best_match

    return None


# Các từ chỉ loại khái niệm chung, không đủ để xác định chủ đề.
# Ví dụ: với "nốt giáng", từ phân biệt chủ đề là "giáng",
# không phải từ chung "nốt".
TOPIC_GENERIC_TOKENS = {
    "not", "nhac", "ban", "ly", "ky", "hieu",
    "dau", "hop", "am",
}

# Từ ngữ hỏi đáp được loại khỏi tập từ khóa chủ đề.
QUERY_FILLER_STOPWORDS = STOPWORDS - {"hop", "am"}


def get_query_topic_tokens(query: str) -> set[str]:
    """Lấy các từ khóa thực sự phân biệt chủ đề trong câu hỏi."""

    tokens = {
        token
        for token in tokenize(normalize_question(query))
        if token not in QUERY_FILLER_STOPWORDS
    }

    return tokens - TOPIC_GENERIC_TOKENS


def get_unit_topic_text(unit: dict[str, Any]) -> str:
    """
    Thu thập thông tin định danh kiến thức để kiểm tra đúng chủ đề.
    Không sử dụng ví dụ hoặc toàn bộ cấu trúc để tránh khớp lan man.
    """

    topic_fields = (
        "id",
        "name",
        "_category_name",
        "category_name",
        "aliases",
        "keywords",
        "tags",
        "topics",
        "description",
        "definition",
        "summary",
        "content",
    )

    values: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            if value.strip():
                values.append(value)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    for field in topic_fields:
        if field in unit:
            collect(unit[field])

    return " ".join(values)


def unit_topic_match_score(
    query: str,
    unit: dict[str, Any],
) -> float:
    """
    Tính mức khớp chủ đề giữa câu hỏi và metadata/nội dung định nghĩa
    của một đơn vị JSON. Trả về 0 nếu không có từ khóa chủ đề chung.
    """

    query_tokens = get_query_topic_tokens(query)

    if not query_tokens:
        return 1.0

    topic_text = get_unit_topic_text(unit)
    unit_tokens = set(tokenize(normalize_question(topic_text)))

    # Nếu người dùng hỏi về hợp âm, ứng viên cũng phải thực sự
    # đề cập đến hợp âm, tránh lấy kiến thức chỉ có từ "trưởng".
    normalized_query = " ".join(
        tokenize(normalize_question(query))
    )
    normalized_topic = " ".join(
        tokenize(normalize_question(topic_text))
    )

    if (
        "hop am" in normalized_query
        and "hop am" not in normalized_topic
    ):
        return 0.0

    matched = query_tokens & unit_tokens

    if not matched:
        return 0.0

    return len(matched) / len(query_tokens)


# Các cách diễn đạt trực tiếp của hai khái niệm vừa được bổ sung
# trong 02_gam_giong.json. Dùng để chọn đúng đơn vị kiến thức,
# không phụ thuộc việc Reranker xếp một mục tổng quát lên trước.
EXPLICIT_CONCEPT_ALIASES = {
    "dau_thang": (
        "dau thang",
        "not thang",
        "sharp sign",
        "sharp accidental",
    ),
    "dau_giang": (
        "dau giang",
        "not giang",
        "flat sign",
        "flat accidental",
    ),
    # Chọn đúng đơn vị 08_khuong_nhac_not_nhac.json thay vì
    # để Reranker lấy nhầm khái niệm khuông nhạc tổng quát.
    "not_phu": (
        "dong ke phu",
        "khe phu",
        "dong ke va khe phu",
        "not phu",
        "not ngoai khuong nhac",
        "not nam ngoai khuong nhac",
        "ledger lines",
        "ledger spaces",
    ),
}


def get_explicit_concept_ids(query: str) -> list[str]:
    """Nhận diện ID khái niệm được gọi tên trực tiếp trong câu hỏi."""

    normalized = " ".join(
        tokenize(normalize_question(query))
    )
    padded_query = f" {normalized} "

    matched_ids = []
    for knowledge_id, aliases in EXPLICIT_CONCEPT_ALIASES.items():
        for alias in aliases:
            normalized_alias = " ".join(tokenize(normalize_question(alias)))
            if normalized_alias and f" {normalized_alias} " in padded_query:
                matched_ids.append(knowledge_id)
                break

    return matched_ids


def select_intent_unit(
    query: str,
    ranked_results: list[dict[str, Any]],
    knowledge_units: list[dict[str, Any]],
    intent: str,
) -> dict[str, Any] | None:
    """Chọn đơn vị kiến thức theo cả tên chủ đề và cấu trúc cần trả lời."""
    normalized = normalize_question(query)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Giữ ưu tiên thứ hạng Reranker, sau đó bổ sung kho JSON để tránh
    # bỏ sót đơn vị có trường dữ liệu phù hợp nhưng nằm ngoài top-k.
    by_id = {str(unit.get("id")): unit for unit in knowledge_units}
    for result in ranked_results:
        unit = by_id.get(str(result.get("knowledge_id", "")))
        if unit and str(unit.get("id")) not in seen:
            candidates.append(unit)
            seen.add(str(unit.get("id")))
    for unit in knowledge_units:
        uid = str(unit.get("id", ""))
        if uid not in seen:
            candidates.append(unit)
            seen.add(uid)

    def has_key(value: Any, keys: set[str]) -> bool:
        return bool(_find_field_values(value, keys))

    best_unit = None
    best_score = float("-inf")
    query_tokens = set(get_query_topic_tokens(query))
    for unit in candidates:
        identity_values = [
            str(unit.get("id", "")), str(unit.get("name", "")),
            *[str(x) for x in unit.get("aliases", []) if isinstance(x, str)],
            *[str(x) for x in unit.get("keywords", []) if isinstance(x, str)],
        ]
        identity = " ".join(identity_values)
        identity_tokens = set(tokenize(normalize_question(identity)))
        score = len(query_tokens & identity_tokens) / max(1, len(query_tokens))
        structure = unit.get("structure", {})

        if intent == "order":
            if "thang" in normalized and has_key(structure, {"sharp_order"}):
                score += 5
            elif "giang" in normalized and has_key(structure, {"flat_order"}):
                score += 5
            elif has_key(structure, {"sharp_order", "flat_order"}):
                score += 2
        elif intent == "process":
            if has_key(structure, {"steps", "step_by_step", "procedure", "process", "stages", "sequence"}):
                score += 5
            if isinstance(unit.get("rules"), list) and unit.get("rules"):
                score += 2
        elif intent == "types":
            if has_key(structure, {"types", "variants", "categories", "forms"}):
                score += 5
        elif intent == "methods":
            if has_key(structure, {"methods", "approaches", "techniques"}):
                score += 5
        elif intent == "relationship":
            if has_key(structure, {"relationship", "reverse_relationship", "relation", "relations", "relative_minor", "relative_major", "parallel"}):
                score += 5
            # Phân biệt giọng song song (khác âm chủ, cùng hóa biểu)
            # với giọng cùng tên (cùng âm chủ, khác tính chất trưởng/thứ).
            raw_query = normalize_text(str(query).replace("Đ", "D").replace("đ", "d"))
            major_match = re.search(r"\b(do|re|mi|fa|sol|la|si)\s+truong\b", raw_query)
            minor_match = re.search(r"\b(do|re|mi|fa|sol|la|si)\s+thu\b", raw_query)
            if major_match and minor_match:
                major_note = major_match.group(1)
                minor_note = minor_match.group(1)
                unit_name = normalize_question(str(unit.get("name", "")) + " " + " ".join(identity_values))
                if major_note != minor_note and ("song song" in unit_name or "relative" in unit_name or "cung hoa bieu" in unit_name):
                    score += 12
                elif major_note == minor_note and ("cung ten" in unit_name or "parallel" in unit_name):
                    score += 12

        # Ưu tiên đơn vị có tên/alias khớp rõ chủ đề được nêu.
        if intent == "process" and "hoa bieu" in normalized:
            if "hoa bieu" in normalize_question(identity):
                score += 10

        # Nếu câu hỏi nêu rõ một chủ đề cha (ví dụ hóa biểu), không chọn
        # một khái niệm con chỉ trùng một từ như “dấu thăng”.
        if "hoa bieu" in normalized and "hoa bieu" not in normalize_question(identity):
            score -= 5

        if score > best_score:
            best_score = score
            best_unit = unit

    return best_unit if best_score > 0 else None


def select_primary_result(
    query: str,
    ranked_results: list[dict[str, Any]],
    knowledge_map: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Chọn kết quả vừa có thứ hạng tốt, vừa khớp chủ đề câu hỏi.
    Giữ nguyên thứ tự Reranker khi điểm khớp chủ đề bằng nhau.
    """

    query_tokens = get_query_topic_tokens(query)

    # Câu hỏi không có từ khóa chủ đề đủ đặc trưng:
    # giữ hành vi cũ, lấy kết quả đứng đầu Reranker.
    if not query_tokens:
        return ranked_results[0] if ranked_results else None

    best_result = None
    best_score = 0.0

    for result in ranked_results:
        knowledge_id = result.get("knowledge_id")
        unit = knowledge_map.get(knowledge_id)

        if not unit:
            continue

        score = unit_topic_match_score(query, unit)

        if score > best_score:
            best_score = score
            best_result = result

    return best_result


# ============================================================
# 5. DETECT QUESTION INTENT
# ============================================================

def detect_question_intent(query: str) -> str:
    """Xác định loại câu hỏi."""

    text = normalize_question(query)

    # Câu hỏi về giá trị hoặc trường độ.
    if any(
        phrase in text
        for phrase in [
            "bao nhieu",
            "gia tri",
            "truong do",
            "keo dai",
            "bao lau",
            "may not den",
            "may phach",
            "may nhip",
        ]
    ):
        return "duration"

    if any(
        phrase in text
        for phrase in [
            "khac nhau",
            "phan biet",
            "so sanh",
        ]
    ):
        return "comparison"

    # "Thứ tự" là ý hỏi về trình tự, nhưng trong cụm "gam thứ tự nhiên"
    # từ "thứ" là tên loại gam, không phải yêu cầu sắp xếp.
    is_natural_minor_scale = bool(
        re.search(r"\bgam\s+thu\s+tu\s+nhien\b", text)
    )
    if not is_natural_minor_scale and any(phrase in text for phrase in (
        "thu tu", "theo thu tu", "xep theo thu tu",
        "thu tu nao", "dau tien",
    )):
        return "order"

    if any(phrase in text for phrase in (
        "cac buoc", "buoc nao", "trinh tu", "quy trinh",
        "tien hanh nhu the nao", "thuc hien nhu the nao",
    )):
        return "process"

    if any(phrase in text for phrase in (
        "quan he", "lien he", "co moi quan he",
        "song song voi", "tuong quan",
    )):
        return "relationship"

    if any(phrase in text for phrase in (
        "phuong phap", "cac cach", "cach nao", "lam the nao de",
    )):
        return "methods"

    if any(phrase in text for phrase in (
        "cac loai", "nhung loai", "co may loai",
        "gom may dang", "nhung dang nao",
    )):
        return "types"

    if any(
        phrase in text
        for phrase in [
            "cac not tren dong",
            "not tren dong",
            "cac not tren khe",
            "not tren khe",
            "cac not tren khuong nhac",
            "not tren khuong nhac",
        ]
    ):
        return "notes_on_staff"

    if any(
        phrase in text
        for phrase in [
            "vi tri",
            "nam o dong",
            "nam tren dong",
            "tren dong nao",
            "dong nao",
            "dat o dong",
            "duoc dat o",
            "o dau",
            "nam o dau",
            "nam tren dau",
        ]
    ):
        return "position"

    if any(
        phrase in text
        for phrase in [
            "ky hieu",
            "hinh dang",
            "bieu tuong",
        ]
    ):
        return "symbol"

    if any(
        phrase in text
        for phrase in [
            "dac diem",
            "nhan biet",
            "co nhung gi",
        ]
    ):
        return "characteristics"

    if any(
        phrase in text
        for phrase in [
            "tac dung",
            "chuc nang",
            "vai tro",
            "de lam gi",
        ]
    ):
        return "function"

    if any(
        phrase in text
        for phrase in [
            "gom nhung not",
            "nhung not nao",
            "cac not nao",
            "not gi",
            "cau tao",
            "cong thuc",
            "thanh phan",
            "gom nhung thanh phan",
        ]
    ):
        return "structure"

    if any(
        phrase in text
        for phrase in [
            "la gi",
            "khai niem",
            "la nhu the nao",
        ]
    ):
        return "definition"

    if any(
        phrase in text
        for phrase in [
            "ung dung",
            "su dung",
            "duoc dung",
            "thuong dung",
            "dung cho",
            "nhac cu nao",
            "ap dung",
        ]
    ):
        return "application"

    return "general"


# ============================================================
# 6. FORMAT KNOWLEDGE CONTENT
# ============================================================

def clean_text(text: str) -> str:
    """Chuẩn hóa khoảng trắng."""

    return re.sub(r"\s+", " ", str(text)).strip()


def limit_sentences(
    text: str,
    max_sentences: int = 2,
) -> str:
    """Giới hạn số câu trả lời."""

    text = clean_text(text)

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    return " ".join(sentences[:max_sentences])


def format_list(
    values: Any,
    limit: int = MAX_FUNCTION_ITEMS,
) -> str:
    """Chuyển danh sách thành câu trả lời ngắn."""

    if isinstance(values, str):
        return clean_text(values)

    if not isinstance(values, list):
        return ""

    items = [
        clean_text(item)
        for item in values
        if isinstance(item, str) and item.strip()
    ]

    return "; ".join(items[:limit])


def render_structure(value: Any) -> str:
    """Chuyển cấu trúc JSON lồng nhau thành văn bản."""

    if isinstance(value, dict):
        parts = []

        for key, item in value.items():
            content = render_structure(item)

            if content:
                label = NESTED_FIELD_LABELS.get(
                    str(key),
                    str(key).replace("_", " ").capitalize(),
                )
                parts.append(f"{label}: {content}")

        return "; ".join(parts)

    if isinstance(value, list):
        return "; ".join(
            render_structure(item)
            for item in value
            if item is not None
        )

    if value is None:
        return ""

    return str(value)


def limit_characters(
    text: str,
    max_length: int = 450,
) -> str:
    """Giới hạn độ dài nội dung."""

    text = clean_text(text)

    if len(text) <= max_length:
        return text

    shortened = text[:max_length].rsplit(" ", 1)[0]

    return shortened + "..."


# ============================================================
# 6A. FIND AND READ NESTED CONCEPTS IN JSON
# ============================================================

NESTED_LABEL_FIELDS = (
    "name",
    "title",
    "label",
    "concept",
    "term",
    "display_name",
    "canonical_name",
    "english_name",
    "symbol_name",
)

NESTED_ALIAS_FIELDS = (
    "aliases",
    "synonyms",
    "alternative_names",
)

NESTED_FIELD_LABELS = {
    "reference_position": "Vị trí quy ước",
    "position": "Vị trí",
    "location": "Vị trí",
    "reference_note": "Nốt mốc",
    "degree": "Bậc trong gam",
    "name": "Tên",
    "english": "Tên tiếng Anh",
    "english_name": "Tên tiếng Anh",
    "definition": "Định nghĩa",
    "description": "Mô tả",
    "meaning": "Ý nghĩa",
    "summary": "Tóm tắt",
    "symbol_name": "Tên ký hiệu",
    "symbol": "Ký hiệu",
    "line_notes_bottom_to_top": "Các nốt trên dòng kẻ (từ dưới lên)",
    "space_notes_bottom_to_top": "Các nốt trong khe (từ dưới lên)",
    "common_use": "Cách sử dụng phổ biến",
    "function": "Chức năng",
    "role": "Vai trò",
    "purpose": "Mục đích",
    "application": "Ứng dụng",
    "usage": "Cách sử dụng",
    "instruments": "Nhạc cụ thường dùng",
    "characteristics": "Đặc điểm",
    "features": "Đặc trưng",
    "appearance": "Hình dạng",
    "components": "Thành phần",
    "elements": "Các yếu tố",
    "notes": "Các nốt",
    "interval_pattern": "Khoảng cách giữa các bậc",
    "example": "Ví dụ",
    "letter_names": "Tên nốt theo chữ cái",
    "semitone_positions": "Vị trí bán cung",
    "semitones": "Số nửa cung",
    "semitone": "Nửa cung",
    "tones": "Số cung",
    "whole_tones": "Số cung",
    "quality": "Tính chất quãng",
    "interval_number": "Số bậc của quãng",
    "interval_size": "Độ lớn quãng",
    "formula": "Công thức",
    "steps": "Các bước",
    "ascending_notes": "Các nốt theo chiều đi lên",
    "descending_notes": "Các nốt theo chiều đi xuống",
}


def _normalise_phrase(value: Any) -> str:
    """Chuẩn hóa tên/alias thành cụm từ để so khớp."""
    if not isinstance(value, str) or not value.strip():
        return ""
    return " ".join(tokenize(normalize_question(value.replace("_", " "))))


def _collect_nested_labels(
    node: dict[str, Any],
    node_key: str | None = None,
) -> list[str]:
    """Lấy tên, tên tiếng Anh và bí danh của một đối tượng JSON."""
    labels: list[str] = []

    if node_key:
        key_label = node_key.replace("_", " ").strip()
        if key_label:
            labels.append(key_label)

    for field in NESTED_LABEL_FIELDS:
        value = node.get(field)
        if isinstance(value, str) and value.strip():
            labels.append(value)
        elif isinstance(value, list):
            labels.extend(
                item for item in value
                if isinstance(item, str) and item.strip()
            )

    for field in NESTED_ALIAS_FIELDS:
        value = node.get(field)
        if isinstance(value, str) and value.strip():
            labels.append(value)
        elif isinstance(value, list):
            labels.extend(
                item for item in value
                if isinstance(item, str) and item.strip()
            )

    # Loại bỏ nhãn trùng sau chuẩn hóa, vẫn giữ thứ tự ban đầu.
    unique: list[str] = []
    seen: set[str] = set()
    for label in labels:
        normalized = _normalise_phrase(label)
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(label)

    return unique


# Các từ thường xuất hiện trong cách đặt câu hỏi nhưng không phải
# tên của khái niệm. Dùng riêng cho nhận diện khái niệm con để giữ lại
# những từ có thể mang nghĩa âm nhạc, ví dụ "Đô" trong "Khóa Đô".
NESTED_QUERY_FILLER_TOKENS = {
    "la", "gi", "nhu", "the", "nao", "nam", "o", "dong",
    "tren", "duoi", "khe", "tu", "dat", "duoc",
    "dung", "cho", "tai", "vi", "tri", "bao", "nhieu",
    "co", "tac", "chuc", "nang", "vai", "tro", "ung",
    "su", "theo", "phia", "can", "biet", "phan", "so",
    "sanh", "khac", "nhau", "gom", "cac", "nhung", "mot",
    "loai", "dang", "hinh", "thuc", "cu", "nao",
}


def _get_nested_query_tokens(query: str) -> list[str]:
    """Lấy từ khóa chủ đề của câu hỏi, bỏ từ hỏi và từ chỉ vị trí."""
    return [
        token
        for token in tokenize(normalize_question(query))
        if token not in NESTED_QUERY_FILLER_TOKENS
        and token not in TOPIC_GENERIC_TOKENS
    ]


def _is_subsequence(shorter: list[str], longer: list[str]) -> bool:
    """Kiểm tra các token của shorter xuất hiện đúng thứ tự trong longer."""
    if not shorter:
        return False

    index = 0
    for token in longer:
        if token == shorter[index]:
            index += 1
            if index == len(shorter):
                return True
    return False


def find_nested_concept_matches(
    query: str,
    knowledge_units: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Tìm khái niệm con được gọi tên trong câu hỏi.

    Hỗ trợ cả hai chiều:
    - Tên đầy đủ trong câu hỏi, ví dụ "Khóa Đô tenor".
    - Tên cha chung là tiền tố của nhiều tên con, ví dụ "Khóa Đô"
      có thể khớp đồng thời "Khóa Đô alto" và "Khóa Đô tenor".

    Hàm duyệt đệ quy mọi nhánh dict/list và bỏ qua examples.
    """
    normalized_query = " ".join(
        tokenize(normalize_question(query))
    )
    padded_query = f" {normalized_query} "
    query_tokens = _get_nested_query_tokens(query)

    matches: list[dict[str, Any]] = []
    seen_paths: set[tuple[str, tuple[str, ...]]] = set()

    def walk(
        value: Any,
        unit: dict[str, Any],
        path: tuple[str, ...],
        node_key: str | None = None,
    ) -> None:
        if isinstance(value, dict):
            labels = _collect_nested_labels(value, node_key)
            best_score = 0
            best_label = ""
            best_match_type = ""

            for label in labels:
                normalized_label = _normalise_phrase(label)
                label_tokens = normalized_label.split()

                # Mặc định cần ít nhất hai từ để tránh khớp quá rộng.
                # Cho phép nhãn một từ nếu đó là thuật ngữ riêng biệt được
                # người dùng hỏi trực tiếp, ví dụ Legato, Staccato, Crescendo.
                is_exact_single_term = (
                    len(label_tokens) == 1
                    and len(query_tokens) == 1
                    and label_tokens[0] == query_tokens[0]
                    and len(label_tokens[0]) >= 4
                )
                if len(label_tokens) < 2 and not is_exact_single_term:
                    continue

                score = 0
                match_type = ""

                # Ưu tiên cao nhất: tên đầy đủ xuất hiện nguyên cụm.
                if f" {normalized_label} " in padded_query:
                    score = 10000 + len(label_tokens)
                    match_type = "exact"

                # Trường hợp người dùng nêu tên con, có thể kèm từ nối:
                # "Khóa Đô loại tenor" vẫn nhận ra "Khóa Đô tenor".
                elif len(query_tokens) >= len(label_tokens) and _is_subsequence(
                    label_tokens, query_tokens
                ):
                    score = 8000 + len(label_tokens)
                    match_type = "specific_subsequence"

                # Trường hợp người dùng chỉ nêu tên cha chung:
                # "Khóa Đô" là tiền tố của cả "Khóa Đô alto" và tenor.
                elif (
                    len(query_tokens) >= 2
                    and len(label_tokens) > len(query_tokens)
                    and label_tokens[:len(query_tokens)] == query_tokens
                ):
                    score = 5000 + len(query_tokens)
                    match_type = "parent_prefix"

                if score > best_score:
                    best_score = score
                    best_label = label
                    best_match_type = match_type

            if best_score > 0:
                unit_id = str(unit.get("id", ""))
                identity = (unit_id, path)

                if identity not in seen_paths:
                    seen_paths.add(identity)
                    matches.append({
                        "unit": unit,
                        "node": value,
                        "label": (
                            value.get("name")
                            or value.get("title")
                            or value.get("label")
                            or best_label
                        ),
                        "matched_label": best_label,
                        "match_type": best_match_type,
                        "score": best_score,
                        "path": path,
                    })

            for key, child in value.items():
                if key == "examples":
                    continue
                walk(
                    child,
                    unit,
                    path + (str(key),),
                    str(key),
                )

        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(
                    item,
                    unit,
                    path + (str(index),),
                    node_key,
                )

    for unit in knowledge_units:
        for field, value in unit.items():
            if field in {"examples", "_source_file"}:
                continue
            if isinstance(value, (dict, list)):
                walk(value, unit, (str(field),), str(field))

    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches


def _nested_value_text(value: Any) -> str:
    """Chuyển giá trị con trong JSON thành văn bản dễ đọc."""
    if value is None:
        return ""

    if isinstance(value, str):
        return clean_text(value)

    if isinstance(value, list):
        parts = [
            _nested_value_text(item)
            for item in value
            if item is not None
        ]
        return "; ".join(part for part in parts if part)

    if isinstance(value, dict):
        return clean_text(render_structure(value))

    return str(value)


def _get_first_nested_field(
    node: dict[str, Any],
    field_names: tuple[str, ...],
) -> tuple[str, str] | None:
    """Lấy trường đầu tiên có dữ liệu trong danh sách ưu tiên."""
    for field in field_names:
        if field in node:
            value = _nested_value_text(node[field])
            if value:
                return field, value
    return None


def generate_from_nested_concept(
    query: str,
    node: dict[str, Any],
    intent: str,
) -> str:
    """
    Sinh câu trả lời từ một đối tượng con trong JSON.

    Tên trường được chọn theo ý định câu hỏi; những trường chưa
    biết trước vẫn có thể được hiển thị bằng cơ chế fallback.
    """
    normalized_query = normalize_question(query)

    if intent == "position":
        asks_staff_notes = any(
            phrase in normalized_query
            for phrase in (
                "not tren dong",
                "cac not tren dong",
                "not tren khe",
                "cac not tren khe",
                "not tren khuong nhac",
                "cac not tren khuong nhac",
            )
        )

        fields = [
            "reference_position",
            "position",
            "location",
            "reference_note",
        ]

        if asks_staff_notes:
            fields = [
                "line_notes_bottom_to_top",
                "space_notes_bottom_to_top",
                *fields,
            ]

    elif intent == "notes_on_staff":
        fields = [
            "line_notes_bottom_to_top",
            "space_notes_bottom_to_top",
            "reference_position",
            "reference_note",
        ]

    elif intent == "symbol":
        fields = [
            "symbol",
            "symbol_name",
            "notation",
            "sign",
            "appearance",
            "definition",
        ]

    elif intent == "function":
        fields = [
            "function",
            "role",
            "purpose",
            "common_use",
            "usage",
            "application",
            "definition",
        ]

    elif intent == "application":
        fields = [
            "application",
            "common_use",
            "usage",
            "instruments",
            "definition",
        ]

    elif intent == "structure":
        fields = [
            "structure",
            "components",
            "elements",
            "members",
            "notes",
            "tones",
            "intervals",
            "formula",
            "line_notes_bottom_to_top",
            "space_notes_bottom_to_top",
            "definition",
        ]

    elif intent == "characteristics":
        fields = [
            "characteristics",
            "features",
            "appearance",
            "description",
            "definition",
        ]

    elif intent in {"definition", "general"}:
        # Một số khái niệm con trong JSON không có trường definition,
        # mà dùng description/meaning/function để giải thích bản chất.
        fields = [
            "definition",
            "description",
            "meaning",
            "summary",
            "explanation",
            "function",
            "role",
            "purpose",
        ]

    else:
        fields = ["definition"]

    # Những câu hỏi về nốt trên khuông cần cả dòng và khe,
    # không chỉ lấy trường đầu tiên tìm được.
    asks_staff_notes = any(
        phrase in normalized_query
        for phrase in (
            "not tren dong",
            "cac not tren dong",
            "not tren khe",
            "cac not tren khe",
            "not tren khuong nhac",
            "cac not tren khuong nhac",
        )
    )

    if intent == "notes_on_staff" or (
        intent == "position" and asks_staff_notes
    ):
        lines: list[str] = []
        for field in fields:
            value = _nested_value_text(node.get(field))
            if value:
                label = NESTED_FIELD_LABELS.get(
                    field,
                    field.replace("_", " ").capitalize(),
                )
                lines.append(f"{label}: {value}")

        if lines:
            return limit_characters(" ".join(lines), max_length=700)

    # Với câu hỏi cấu tạo, lấy tất cả trường cấu tạo đang có.
    if intent == "structure":
        structure_value = node.get("structure")
        if structure_value:
            return limit_characters(
                _nested_value_text(structure_value),
                max_length=700,
            )

        structure_fields = [
            "components",
            "elements",
            "members",
            "notes",
            "tones",
            "intervals",
            "formula",
            "line_notes_bottom_to_top",
            "space_notes_bottom_to_top",
        ]
        lines = []
        for field in structure_fields:
            value = _nested_value_text(node.get(field))
            if value:
                label = NESTED_FIELD_LABELS.get(
                    field,
                    field.replace("_", " ").capitalize(),
                )
                lines.append(f"{label}: {value}")

        if lines:
            return limit_characters(" ".join(lines), max_length=700)

    selected = _get_first_nested_field(node, tuple(fields))

    if selected:
        field, value = selected

        if intent in {"definition", "general"}:
            # Trình bày dữ liệu nhận diện của khái niệm con bằng tiếng Việt.
            # Ví dụ: Chủ âm (Tonic), bậc I, thay vì in nguyên các khóa
            # degree/name/english/function từ JSON.
            concept_name = next((
                clean_text(str(node.get(key)))
                for key in ("name", "title", "label", "concept", "term")
                if node.get(key)
            ), "")
            english_name = next((
                clean_text(str(node.get(key)))
                for key in ("english", "english_name")
                if node.get(key)
            ), "")
            degree = node.get("degree", node.get("scale_degree"))

            heading = concept_name or "Khái niệm này"
            if english_name and english_name.lower() not in heading.lower():
                heading += f" ({english_name})"

            if field in {"function", "role", "purpose"}:
                detail = clean_text(value).rstrip(" .;:")
                degree_text = (
                    f" là bậc {clean_text(str(degree))} của gam"
                    if degree not in (None, "") else ""
                )
                if detail.lower().startswith("là "):
                    detail = detail[3:].strip()
                    if degree_text:
                        return limit_characters(
                            f"{heading}{degree_text} và là {detail}.",
                            max_length=700,
                        )
                    return limit_characters(
                        f"{heading} là {detail}.",
                        max_length=700,
                    )
                if degree_text:
                    return limit_characters(
                        f"{heading}{degree_text}. {detail}",
                        max_length=700,
                    )
                return limit_characters(f"{heading}: {detail}", max_length=700)

            lines = [value]
            if degree not in (None, ""):
                lines.append(f"Bậc trong gam: {clean_text(str(degree))}")
            if english_name:
                lines.append(f"Tên tiếng Anh: {english_name}")
            return limit_characters(". ".join(lines), max_length=700)

        extra_fields: list[str] = []
        if intent == "position":
            extra_fields = ["reference_note"]
        elif intent == "application":
            extra_fields = ["instruments"]

        lines = [value]
        for extra_field in extra_fields:
            if extra_field == field:
                continue
            extra_value = _nested_value_text(node.get(extra_field))
            if extra_value:
                label = NESTED_FIELD_LABELS.get(
                    extra_field,
                    extra_field.replace("_", " ").capitalize(),
                )
                lines.append(f"{label}: {extra_value}")

        return limit_characters(" ".join(lines), max_length=700)

    # Fallback: nếu schema của nhánh con dùng tên trường khác,
    # vẫn sử dụng dữ liệu hiện diện trong chính đối tượng đó.
    fallback = render_structure({
        key: value
        for key, value in node.items()
        if key not in {
            "aliases", "synonyms", "alternative_names",
            "keywords", "tags", "examples",
        }
    })

    return limit_characters(fallback, max_length=700)

def format_nested_comparison(
    matches: list[dict[str, Any]],
) -> str:
    """So sánh hai hoặc nhiều khái niệm con dựa trên dữ liệu JSON."""
    sections: list[str] = []

    for match in matches[:4]:
        node = match["node"]
        label = clean_text(str(match.get("label") or "Khái niệm"))

        facts: list[str] = []

        definition = _nested_value_text(node.get("definition"))
        if definition:
            facts.append(definition)

        for field in (
            "reference_position",
            "reference_note",
            "common_use",
            "function",
            "application",
            "semitones",
            "semitone",
            "tones",
            "whole_tones",
            "quality",
            "interval_number",
            "interval_size",
            "formula",
            "steps",
            "ascending_notes",
            "descending_notes",
        ):
            value = _nested_value_text(node.get(field))
            if value:
                field_label = NESTED_FIELD_LABELS.get(
                    field,
                    field.replace("_", " ").capitalize(),
                )
                facts.append(f"{field_label}: {value}")

        if facts:
            sections.append(f"{label}: " + "; ".join(facts))

    return " ".join(sections)


def format_nested_variant_answer(
    query: str,
    matches: list[dict[str, Any]],
    intent: str,
) -> str:
    """Trả lời nhiều biến thể cùng một khái niệm cha trong JSON."""
    if len(matches) < 2:
        return ""

    unit_ids = {
        str(match.get("unit", {}).get("id", ""))
        for match in matches
    }
    if len(unit_ids) != 1:
        return ""

    # Chỉ gom nhóm khi tất cả nhãn cùng bắt đầu bằng tên khái niệm
    # mà người dùng nêu, tránh ghép các kết quả chỉ tình cờ liên quan.
    labels = [
        clean_text(str(match.get("label") or ""))
        for match in matches
    ]
    label_tokens = [
        _normalise_phrase(label).split()
        for label in labels
    ]
    if not label_tokens or any(not tokens for tokens in label_tokens):
        return ""

    common_prefix: list[str] = []
    for token_group in zip(*label_tokens):
        if len(set(token_group)) == 1:
            common_prefix.append(token_group[0])
        else:
            break

    query_tokens = _get_nested_query_tokens(query)
    if len(common_prefix) < 2 or not query_tokens:
        return ""
    if common_prefix[:len(query_tokens)] != query_tokens:
        return ""

    # Giữ cách viết có dấu từ nhãn đầu tiên, chỉ lấy phần tiền tố chung.
    first_words = labels[0].split()
    title = " ".join(first_words[:len(common_prefix)])

    sections: list[str] = []
    for match in matches:
        node = match["node"]
        label = clean_text(str(match.get("label") or "Khái niệm con"))
        answer = generate_from_nested_concept(
            query=query,
            node=node,
            intent=intent,
        )
        if answer:
            sections.append(f"{label}: {answer}")

    if len(sections) < 2:
        return ""

    return (
        f"{title} có {len(sections)} dạng được nêu trong kho kiến thức: "
        + " | ".join(sections)
    )


# ============================================================
# 7. HANDLE REST DURATION
# ============================================================

def format_rest_duration(
    query: str,
    unit: dict[str, Any],
) -> str:
    """
    Trả lời câu hỏi về giá trị trường độ dấu lặng
    dựa trên structure.rest_values trong JSON.
    """

    structure = unit.get("structure", {})
    rest_values = structure.get("rest_values", [])

    if not isinstance(rest_values, list) or not rest_values:
        return ""

    normalized_query = normalize_question(query)

    matched_rest = None

    for rest in rest_values:
        name = normalize_question(rest.get("name", ""))

        if name and name in normalized_query:
            matched_rest = rest
            break

    if matched_rest is None:
        values = []

        for rest in rest_values:
            name = rest.get("name", "")
            value = rest.get("equivalent_quarter_notes")

            if name and value is not None:
                values.append(f"{name}: {value} nốt đen")

        if values:
            return (
                "Giá trị các dấu lặng: "
                + "; ".join(values)
                + "."
            )

        return ""

    name = matched_rest.get("name", "")
    value = matched_rest.get("equivalent_quarter_notes")

    if value is None:
        return ""

    return f"{name} có trường độ bằng {value} nốt đen."


# ============================================================
# 7A. INTENT-AWARE EXTRACTION FROM JSON STRUCTURES
# ============================================================

FIELD_LABELS_VI = {
    "sharp_order": "Thứ tự dấu thăng",
    "flat_order": "Thứ tự dấu giáng",
    "steps": "Các bước",
    "procedure": "Quy trình",
    "process": "Quy trình",
    "methods": "Các phương pháp",
    "types": "Các loại",
    "relationship": "Mối quan hệ",
    "reverse_relationship": "Quan hệ ngược lại",
    "key_signature": "Hóa biểu",
    "quick_identification": "Cách nhận diện nhanh",
    "sharp_rule": "Quy tắc với hóa biểu thăng",
    "flat_rule": "Quy tắc với hóa biểu giáng",
    "exception": "Trường hợp đặc biệt",
    "rules": "Các nguyên tắc",
    "identification_signs": "Dấu hiệu nhận biết",
}


def _flatten_text_items(value: Any) -> list[str]:
    """Làm phẳng list/dict thành các mục văn bản, giữ nguyên thứ tự JSON."""
    if value is None:
        return []
    if isinstance(value, str):
        return [clean_text(value)] if clean_text(value) else []
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            result.extend(_flatten_text_items(item))
        return result
    if isinstance(value, dict):
        result = []
        for key, item in value.items():
            label = FIELD_LABELS_VI.get(str(key), str(key).replace("_", " ").capitalize())
            child = _flatten_text_items(item)
            if not child:
                continue
            if isinstance(item, (dict, list)):
                result.append(f"{label}: " + "; ".join(child))
            else:
                result.append(f"{label}: {child[0]}")
        return result
    return []


def _find_field_values(value: Any, accepted_keys: set[str]) -> list[tuple[str, Any]]:
    """Tìm các trường có tên phù hợp ở mọi cấp của dict/list."""
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized_key = str(key).strip().lower()
            if normalized_key in accepted_keys and child not in (None, "", [], {}):
                found.append((normalized_key, child))
            found.extend(_find_field_values(child, accepted_keys))
    elif isinstance(value, list):
        for child in value:
            found.extend(_find_field_values(child, accepted_keys))
    return found


def generate_intent_aware_answer(
    query: str,
    unit: dict[str, Any],
    intent: str,
) -> str:
    """Trích đúng trường dữ liệu JSON theo ý định câu hỏi."""
    structure = unit.get("structure", {})
    normalized = normalize_question(query)

    if intent == "order":
        if "thang" in normalized:
            keys = {"sharp_order"}
        elif "giang" in normalized:
            keys = {"flat_order"}
        else:
            keys = {"sharp_order", "flat_order"}
        matches = _find_field_values(structure, keys)
        if matches:
            lines = []
            for key, value in matches:
                label = FIELD_LABELS_VI.get(key, key)
                items = _flatten_text_items(value)
                if items:
                    lines.append(f"{label}: " + " → ".join(items))
            if lines:
                return " ".join(lines)
        # Nếu thứ tự được lưu trong rules thay vì trường riêng.
        rules = unit.get("rules", [])
        wanted = "thang" if "thang" in normalized else "giang" if "giang" in normalized else ""
        selected = [r for r in rules if isinstance(r, str) and (not wanted or wanted in normalize_question(r)) and "thu tu" in normalize_question(r)]
        if selected:
            return " ".join(selected)

    if intent == "process":
        keys = {"steps", "step_by_step", "procedure", "process", "stages", "sequence"}
        matches = _find_field_values(structure, keys)
        if matches:
            sections = []
            for key, value in matches:
                label = FIELD_LABELS_VI.get(key, key.replace("_", " ").capitalize())
                items = _flatten_text_items(value)
                if items:
                    sections.append(f"{label}: " + "; ".join(items))
            if sections:
                return limit_characters(" ".join(sections), 1000)
        rules = unit.get("rules", [])
        if isinstance(rules, list) and rules:
            return "Các bước/nguyên tắc thực hiện: " + " ".join(
                f"{i}. {clean_text(item)}" for i, item in enumerate(rules, 1)
                if isinstance(item, str) and item.strip()
            )

    if intent == "relationship":
        keys = {
            "relationship", "reverse_relationship", "relation", "relations",
            "relative_minor", "relative_major", "parallel", "key_signature",
        }
        matches = _find_field_values(structure, keys)
        if matches:
            sections = []
            for key, value in matches:
                label = FIELD_LABELS_VI.get(key, key.replace("_", " ").capitalize())
                items = _flatten_text_items(value)
                if items:
                    sections.append(f"{label}: " + "; ".join(items))
            if sections:
                return limit_characters(" ".join(sections), 1000)
        # Dùng định nghĩa nếu schema lưu quan hệ ở cấp gốc.
        for field in ("definition", "summary"):
            if unit.get(field):
                return limit_sentences(unit[field], 3)

    if intent == "methods":
        matches = _find_field_values(structure, {"methods", "approaches", "techniques"})
        if matches:
            items = []
            for _, value in matches:
                items.extend(_flatten_text_items(value))
            if items:
                return "Các phương pháp: " + " ".join(
                    f"{i}. {item}" for i, item in enumerate(items, 1)
                )

    if intent == "types":
        matches = _find_field_values(structure, {"types", "variants", "categories", "forms"})
        if matches:
            sections = []
            for _, value in matches:
                if isinstance(value, list):
                    for index, item in enumerate(value, 1):
                        if isinstance(item, dict):
                            name = item.get("name") or item.get("type") or item.get("title") or f"Loại {index}"
                            description = item.get("description") or item.get("definition") or item.get("function") or ""
                            sections.append(f"{name}: {clean_text(str(description))}".strip())
                        else:
                            sections.append(f"{index}. {clean_text(str(item))}")
                else:
                    sections.extend(_flatten_text_items(value))
            if sections:
                return limit_characters("Các loại được nêu trong kho kiến thức: " + " ".join(sections), 1200)

    return ""


# ============================================================
# 7B. HANDLE TIME SIGNATURE QUESTIONS
# ============================================================


def find_time_signature_answer(
    query: str,
    knowledge_units: list[dict[str, Any]],
) -> tuple[dict[str, Any], str] | None:
    """Lấy ý nghĩa số chỉ nhịp trực tiếp từ dữ liệu JSON."""

    query_text = clean_text(str(query)).lower()

    # Nhận diện dạng 3/4, 3 / 4
    match = re.search(
        r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)",
        query_text,
    )

    if not match:
        return None

    upper, lower = match.groups()
    signature = f"{upper}/{lower}"

    unit = next(
        (
            item for item in knowledge_units
            if item.get("id") == "so_chi_nhip"
        ),
        None,
    )

    if not unit:
        return None

    structure = unit.get("structure", {})
    if not isinstance(structure, dict):
        return None

    common_signatures = structure.get(
        "common_time_signatures", []
    )

    matched = next(
        (
            item for item in common_signatures
            if isinstance(item, dict)
            and str(item.get("time_signature", "")).replace(
                " ", ""
            ) == signature
        ),
        None,
    )

    if not matched:
        return None

    meaning = clean_text(matched.get("meaning", ""))

    if not meaning:
        return None

    answer_parts = [f"Trong nhịp {signature}, {meaning}"]

    lower_number = structure.get("lower_number", {})
    mapping = lower_number.get("mapping", [])

    note_value = next(
        (
            item.get("note_value")
            for item in mapping
            if isinstance(item, dict)
            and str(item.get("number")) == lower
        ),
        None,
    )

    if note_value:
        answer_parts.append(
            f"Số {upper} phía trên cho biết số đơn vị trường độ "
            f"trong một ô nhịp; số {lower} phía dưới quy ước "
            f"{str(note_value).lower()} làm đơn vị trường độ."
        )

    counting = matched.get("counting")

    if counting:
        answer_parts.append(
            f"Cách đếm: {clean_text(counting)}."
        )

    return unit, " ".join(answer_parts)


# ============================================================
# 8. GENERATE ANSWER FROM JSON KNOWLEDGE
# ============================================================

def generate_from_knowledge(
    query: str,
    unit: dict[str, Any],
    intent: str,
) -> str:
    """Tạo câu trả lời dựa trên nội dung JSON."""

    specialized = generate_intent_aware_answer(query, unit, intent)
    if specialized:
        return specialized

    if intent == "duration":
        return format_rest_duration(query, unit)

    if intent == "function":
        function = format_list(unit.get("function"))

        if function:
            return function

    if intent == "application":
        application = format_list(unit.get("application"))

        if application:
            return application

    if intent == "structure":
        structure = unit.get("structure")

        if structure:
            return limit_characters(
                render_structure(structure)
            )

    if intent in {"definition", "general"}:
        definition = unit.get("definition", "")

        if definition:
            return limit_sentences(
                definition,
                max_sentences=2,
            )

    if intent == "comparison":
        return ""

    definition = unit.get("definition", "")

    if definition:
        return limit_sentences(
            definition,
            max_sentences=2,
        )

    return ""


# ============================================================
# 9. RESPONSE GENERATOR
# ============================================================

class ResponseGenerator:
    """Bộ sinh câu trả lời chạy cục bộ."""

    def __init__(self):

        print(
            "Đang nạp dữ liệu cho Response Generator..."
        )

        self.knowledge_units = load_knowledge_units()

        self.knowledge_map = {
            unit["id"]: unit
            for unit in self.knowledge_units
        }

        self.domain_phrases = build_domain_phrases(
            self.knowledge_units
        )

        print(
            "Số kiến thức đã nạp:",
            len(self.knowledge_map),
        )

        print(
            "Số thuật ngữ nhận diện:",
            len(self.domain_phrases),
        )

        print("Response Generator đã sẵn sàng.")

    def generate(
        self,
        query: str,
        ranked_results: list[dict[str, Any]],
        citations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Tạo câu trả lời cuối cùng từ kết quả Reranker."""

        if not isinstance(query, str) or not query.strip():
            raise ResponseGeneratorError(
                "Câu hỏi không được để trống."
            )

        citations = citations or []

        # Kiểm tra phạm vi câu hỏi.
        if not is_music_related_query(
            query,
            self.domain_phrases,
        ):
            return {
                "answer": OUT_OF_DOMAIN_RESPONSE,
                "knowledge_id": None,
                "knowledge_name": None,
                "source_file": None,
                "answer_type": "out_of_domain",
                "citations": [],
            }

        intent = detect_question_intent(query)

        # ----------------------------------------------------
        # XỬ LÝ RIÊNG CÂU HỎI VỀ SỐ CHỈ NHỊP
        # ----------------------------------------------------
        if intent != "comparison":
            time_signature_result = find_time_signature_answer(
                query=query,
                knowledge_units=self.knowledge_units,
            )

            if time_signature_result:
                time_signature_unit, time_signature_answer = (
                    time_signature_result
                )

                return {
                    "answer": clean_text(time_signature_answer),
                    "knowledge_id": time_signature_unit.get("id"),
                    "knowledge_name": time_signature_unit.get("name"),
                    "source_file": time_signature_unit.get("_source_file"),
                    "answer_type": "time_signature",
                    "citations": citations,
                }

        # ----------------------------------------------------
        # ƯU TIÊN KHÁI NIỆM ĐƯỢC GỌI TÊN TRỰC TIẾP
        # ----------------------------------------------------
        # Ví dụ: "Nốt giáng là gì?" phải chọn đơn vị dau_giang,
        # không lấy một mục tổng quát về hóa biểu hoặc khuông nhạc
        # chỉ vì mục đó có điểm Reranker cao hơn.
        explicit_concept_ids = get_explicit_concept_ids(query)
        normalized_query_for_concepts = normalize_question(query)
        if any(term in normalized_query_for_concepts for term in (
            "hoa bieu", "thu tu", "trong gam", "trong giong",
            "trong ban nhac", "xac dinh giong",
        )):
            explicit_concept_ids = []

        if explicit_concept_ids:
            concept_units = [
                self.knowledge_map[knowledge_id]
                for knowledge_id in explicit_concept_ids
                if knowledge_id in self.knowledge_map
            ]

            if len(concept_units) == 1:
                unit = concept_units[0]
                answer = generate_from_knowledge(
                    query=query,
                    unit=unit,
                    intent=intent,
                )

                if not answer:
                    answer = unit.get("definition", "")

                if answer:
                    return {
                        "answer": clean_text(answer),
                        "knowledge_id": unit.get("id"),
                        "knowledge_name": unit.get("name"),
                        "source_file": unit.get("_source_file"),
                        "answer_type": (
                            "definition" if intent == "general" else intent
                        ),
                        "citations": citations,
                    }

            elif len(concept_units) >= 2:
                # Khi câu hỏi nhắc đồng thời dấu thăng và dấu giáng,
                # trả lời dựa trên định nghĩa của cả hai đơn vị JSON.
                definitions = [
                    clean_text(unit.get("definition", ""))
                    for unit in concept_units
                    if unit.get("definition")
                ]

                if definitions:
                    return {
                        "answer": " ".join(definitions),
                        "knowledge_id": ",".join(
                            unit.get("id", "") for unit in concept_units
                        ),
                        "knowledge_name": " và ".join(
                            unit.get("name", "") for unit in concept_units
                        ),
                        "source_file": concept_units[0].get("_source_file"),
                        "answer_type": "comparison",
                        "citations": citations,
                    }

        # ----------------------------------------------------
        # ƯU TIÊN CÂU HỎI CẦN TRUY XUẤT CẤU TRÚC / DANH SÁCH
        # ----------------------------------------------------
        # Các câu hỏi về thứ tự, quy trình, quan hệ, loại và phương pháp
        # phải đọc toàn bộ trường tương ứng ở đơn vị cha; không để một
        # khái niệm con trùng từ khóa chiếm quyền trả lời.
        if intent in {"order", "process", "relationship", "types", "methods"}:
            intent_unit = select_intent_unit(
                query=query,
                ranked_results=ranked_results,
                knowledge_units=self.knowledge_units,
                intent=intent,
            )
            if intent_unit:
                intent_answer = generate_from_knowledge(
                    query=query,
                    unit=intent_unit,
                    intent=intent,
                )
                if intent_answer:
                    return {
                        "answer": clean_text(intent_answer),
                        "knowledge_id": intent_unit.get("id"),
                        "knowledge_name": intent_unit.get("name"),
                        "source_file": intent_unit.get("_source_file"),
                        "answer_type": intent,
                        "citations": citations,
                    }

        # ----------------------------------------------------
        # TÌM KHÁI NIỆM CON TRONG CẤU TRÚC JSON LỒNG NHAU
        # ----------------------------------------------------
        # Ví dụ: Khóa Sol nằm trong structure.treble_clef.
        # Cơ chế này áp dụng chung cho mọi nhánh dict/list có tên,
        # nhãn hoặc bí danh được gọi trực tiếp trong câu hỏi.
        nested_matches = find_nested_concept_matches(
            query=query,
            knowledge_units=self.knowledge_units,
        )

        # Nếu người dùng chỉ nêu tên khái niệm cha nhưng JSON có
        # nhiều khái niệm con cùng tên mở đầu, trả lời đủ các biến thể.
        # Ví dụ "Khóa Đô" gồm Khóa Đô alto và Khóa Đô tenor.
        if intent != "comparison" and len(nested_matches) >= 2:
            variant_answer = format_nested_variant_answer(
                query=query,
                matches=nested_matches,
                intent=intent,
            )

            if variant_answer:
                variant_unit = nested_matches[0]["unit"]
                return {
                    "answer": clean_text(variant_answer),
                    "knowledge_id": variant_unit.get("id"),
                    "knowledge_name": variant_unit.get("name"),
                    "source_file": variant_unit.get("_source_file"),
                    "answer_type": (
                        intent if intent != "general" else "nested_variants"
                    ),
                    "citations": citations,
                }

        if intent == "comparison" and len(nested_matches) >= 2:
            comparison_answer = format_nested_comparison(
                nested_matches
            )

            if comparison_answer:
                comparison_units = []
                seen_unit_ids = set()

                for match in nested_matches:
                    matched_unit = match["unit"]
                    matched_id = matched_unit.get("id")

                    if matched_id not in seen_unit_ids:
                        seen_unit_ids.add(matched_id)
                        comparison_units.append(matched_unit)

                return {
                    "answer": comparison_answer,
                    "knowledge_id": ",".join(
                        str(item.get("id", ""))
                        for item in comparison_units
                    ),
                    "knowledge_name": " / ".join(
                        str(item.get("name", ""))
                        for item in comparison_units
                    ),
                    "source_file": (
                        comparison_units[0].get("_source_file")
                        if comparison_units else None
                    ),
                    "answer_type": "comparison",
                    "citations": citations,
                }

        if nested_matches:
            nested_match = nested_matches[0]
            nested_unit = nested_match["unit"]
            nested_node = nested_match["node"]

            nested_answer = generate_from_nested_concept(
                query=query,
                node=nested_node,
                intent=intent,
            )

            if nested_answer:
                return {
                    "answer": clean_text(nested_answer),
                    "knowledge_id": nested_unit.get("id"),
                    "knowledge_name": nested_unit.get("name"),
                    "source_file": nested_unit.get("_source_file"),
                    "answer_type": (
                        intent if intent != "general" else "nested_concept"
                    ),
                    "citations": citations,
                }

        # Nếu truy xuất không trả về ứng viên, nhưng câu hỏi gọi đúng
        # một khái niệm có ID riêng trong JSON, vẫn có thể trả lời từ
        # đơn vị kiến thức chính xác đã được nạp trong knowledge_map.
        if not ranked_results:
            return {
                "answer": (
                    "Mình chưa tìm thấy kiến thức phù hợp "
                    "trong kho dữ liệu nhạc lý."
                ),
                "knowledge_id": None,
                "knowledge_name": None,
                "source_file": None,
                "answer_type": "not_found",
                "citations": citations,
            }

        # Ưu tiên xử lý câu hỏi về trường độ dấu lặng.
        if intent == "duration":

            for result in ranked_results:
                knowledge_id = result.get("knowledge_id")
                unit = self.knowledge_map.get(knowledge_id)

                if not unit:
                    continue

                if unit_topic_match_score(query, unit) <= 0:
                    continue

                structure = unit.get("structure", {})

                if not isinstance(structure, dict):
                    continue

                if "rest_values" not in structure:
                    continue

                answer = generate_from_knowledge(
                    query=query,
                    unit=unit,
                    intent=intent,
                )

                if answer:
                    return {
                        "answer": clean_text(answer),
                        "knowledge_id": knowledge_id,
                        "knowledge_name": unit.get("name"),
                        "source_file": unit.get("_source_file"),
                        "answer_type": "duration",
                        "citations": citations,
                    }

        # Với câu hỏi về thứ tự/quy trình/quan hệ/các loại, ưu tiên
        # đọc trực tiếp cấu trúc JSON thay vì để ví dụ mẫu che mất dữ liệu.
        if intent in {"order", "process", "relationship", "types", "methods"}:
            matched_example = None
        else:
            matched_example = find_matching_example(
                query=query,
                ranked_results=ranked_results,
                knowledge_map=self.knowledge_map,
            )

        if matched_example:

            knowledge_id = matched_example["knowledge_id"]

            unit = self.knowledge_map[knowledge_id]

            answer = matched_example["answer"]

            normalized_query = normalize_question(query)

            # Chỉ bổ sung reasoning khi người dùng yêu cầu.
            if (
                any(
                    phrase in normalized_query
                    for phrase in [
                        "tai sao",
                        "vi sao",
                        "giai thich",
                    ]
                )
                and matched_example.get("reasoning")
            ):
                answer += " " + matched_example["reasoning"]

            answer_type = "matched_example"

        else:

            # Chọn kiến thức có liên quan trực tiếp đến chủ đề câu hỏi.
            # Không sử dụng kết quả đứng đầu nếu nó thuộc chủ đề khác.
            primary_result = select_primary_result(
                query=query,
                ranked_results=ranked_results,
                knowledge_map=self.knowledge_map,
            )

            if primary_result is None:
                return {
                    "answer": (
                        "Mình chưa tìm thấy kiến thức đúng chủ đề "
                        "trong kho JSON để trả lời chính xác câu hỏi này. "
                        "Bạn thử diễn đạt cụ thể hơn nhé."
                    ),
                    "knowledge_id": None,
                    "knowledge_name": None,
                    "source_file": None,
                    "answer_type": "topic_not_found",
                    "citations": citations,
                }

            knowledge_id = primary_result.get(
                "knowledge_id"
            )

            unit = self.knowledge_map.get(
                knowledge_id
            )

            if not unit:
                return {
                    "answer": (
                        "Không thể xác định nội dung kiến thức "
                        "gốc từ kết quả tìm kiếm."
                    ),
                    "knowledge_id": knowledge_id,
                    "knowledge_name": primary_result.get("name"),
                    "source_file": primary_result.get("source_file"),
                    "answer_type": "knowledge_missing",
                    "citations": citations,
                }

            answer = generate_from_knowledge(
                query=query,
                unit=unit,
                intent=intent,
            )

            answer_type = intent

        if not answer:
            answer = (
                "Mình chưa có đủ thông tin trong kho kiến thức "
                "để trả lời chính xác câu hỏi này."
            )

            answer_type = "insufficient_data"

        return {
            "answer": clean_text(answer),
            "knowledge_id": knowledge_id,
            "knowledge_name": unit.get("name"),
            "source_file": unit.get("_source_file"),
            "answer_type": answer_type,
            "citations": citations,
        }


# ============================================================
# 10. DISPLAY RESPONSE
# ============================================================

def display_response(
    response: dict[str, Any],
) -> None:
    """Hiển thị câu trả lời của MELody AI."""

    print("\n" + "=" * 60)
    print("MELody AI - CÂU TRẢ LỜI")
    print("=" * 60)

    print("\n" + response["answer"])

    if response.get("knowledge_name"):
        print(
            "\nKiến thức:",
            response["knowledge_name"],
        )

    if response.get("knowledge_id"):
        print(
            "Knowledge ID:",
            response["knowledge_id"],
        )

    citations = response.get("citations", [])

    if citations:
        print("\nNGUỒN THAM KHẢO:")

        for citation in citations:
            title = citation.get("title", "Tài liệu")
            page = citation.get("page", "Không rõ")

            print(f"- {title}, trang {page}")

    print("\n" + "=" * 60)


# ============================================================
# 11. MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("MODULE 8 - RESPONSE GENERATOR MELody AI")
    print("=" * 60)

    try:

        retrieval_engine = RetrievalEngine()

        reranker = Reranker(
            retrieval_engine=retrieval_engine
        )

        generator = ResponseGenerator()

        print("\nHệ thống đã sẵn sàng.")

        while True:

            query = input(
                "\nNhập câu hỏi (exit để thoát): "
            ).strip()

            if query.lower() in {"exit", "quit"}:
                print("Đã kết thúc chương trình.")
                break

            if not query:
                print("Vui lòng nhập câu hỏi.")
                continue

            # Kiểm tra phạm vi trước khi tìm kiếm.
            if not is_music_related_query(
                query,
                generator.domain_phrases,
            ):

                response = generator.generate(
                    query=query,
                    ranked_results=[],
                )

                display_response(response)
                continue

            # Module 5: Truy xuất ứng viên.
            candidates = reranker.retrieve_candidates(
                query
            )

            # Module 6: Sắp xếp lại kết quả.
            ranked_results = reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=DEFAULT_TOP_K,
            )

            # Module 8: Sinh câu trả lời.
            response = generator.generate(
                query=query,
                ranked_results=ranked_results,
            )

            display_response(response)

    except (
        ResponseGeneratorError,
        RerankerError,
        RetrievalError,
        KnowledgeLoaderError,
    ) as error:

        print("\nLỖI MODULE 8:")
        print(error)

    except KeyboardInterrupt:
        print("\nĐã dừng chương trình.")

    except Exception as error:
        print("\nLỖI KHÔNG XÁC ĐỊNH:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    main()
