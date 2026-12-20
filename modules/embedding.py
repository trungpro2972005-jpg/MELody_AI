
import json
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from modules.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    EMBEDDING_BATCH_SIZE,
    DATABASE_DIR,
)

from modules.knowledge_loader import (
    load_knowledge_units,
    KnowledgeLoaderError,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

EMBEDDINGS_FILE = DATABASE_DIR / "knowledge_embeddings.npz"

METADATA_FILE = DATABASE_DIR / "knowledge_embedding_metadata.json"

CHUNK_OVERLAP = 30

SECTION_FIELDS = [
    ("aliases", "Từ khóa và tên gọi khác"),
    ("definition", "Định nghĩa"),
    ("structure", "Cấu tạo và nội dung chi tiết"),
    ("function", "Chức năng"),
    ("rules", "Quy tắc"),
    ("examples", "Ví dụ"),
    ("application", "Ứng dụng"),
    ("common_mistakes", "Những lỗi thường gặp"),
    ("related_terms", "Thuật ngữ liên quan"),
]


class EmbeddingError(Exception):
    """Lỗi trong quá trình tạo vector embedding."""


# ============================================================
# 2. CONVERT JSON DATA INTO TEXT
# ============================================================

def render_value(value: Any) -> str:
    """
    Chuyển dữ liệu JSON thành văn bản.

    Hỗ trợ:
    - String
    - Number
    - Boolean
    - List
    - Dictionary

    Không làm mất nội dung dữ liệu lồng nhau.
    """

    if value is None:
        return ""

    if isinstance(value, dict):
        parts = []

        for key, item in value.items():
            text = render_value(item)

            if text:
                label = key.replace("_", " ")
                parts.append(f"{label}: {text}")

        return "; ".join(parts)

    if isinstance(value, list):
        parts = [
            render_value(item)
            for item in value
        ]

        return "; ".join(
            part for part in parts if part
        )

    if isinstance(value, bool):
        return "Có" if value else "Không"

    return str(value)


# ============================================================
# 3. TOKENIZATION HELPERS
# ============================================================

def encode_token_ids(
    text: str,
    tokenizer: Any,
    add_special_tokens: bool = False,
) -> list[int]:
    """
    Mã hóa văn bản thành token ID.

    Ưu tiên sử dụng backend tokenizer để tránh
    cảnh báo độ dài token trong quá trình đo.
    """

    backend = getattr(
        tokenizer,
        "backend_tokenizer",
        None,
    )

    if backend is not None:
        encoded = backend.encode(
            text,
            add_special_tokens=add_special_tokens,
        )

        return encoded.ids

    # Phương án dự phòng cho tokenizer không có backend
    return tokenizer.encode(
        text,
        add_special_tokens=add_special_tokens,
    )


def format_labeled_text(
    label: str,
    text: str,
) -> str:
    """
    Gắn nhãn cho một đoạn nội dung.
    """

    if label:
        return f"{label}: {text}"

    return text


# ============================================================
# 4. SPLIT OVERSIZED TEXT
# ============================================================

def split_oversized_text(
    text: str,
    label: str,
    tokenizer: Any,
    max_tokens: int,
) -> list[str]:
    """
    Chia một đoạn văn bản quá dài thành nhiều phần.

    Mỗi phần giữ lại nhãn ngữ cảnh.
    Có sử dụng token overlap để hạn chế mất ngữ nghĩa
    giữa các đoạn liên tiếp.
    """

    prefix = (
        f"{label} - "
        if label
        else ""
    )

    prefix_ids = encode_token_ids(
        prefix,
        tokenizer,
    )

    available_tokens = (
        max_tokens - len(prefix_ids) - 8
    )

    if available_tokens < 16:
        raise EmbeddingError(
            f"Nhãn nội dung quá dài, không thể chia chunk: {label}"
        )

    content_ids = encode_token_ids(
        text,
        tokenizer,
    )

    if len(content_ids) <= available_tokens:
        return [
            format_labeled_text(label, text)
        ]

    overlap = min(
        CHUNK_OVERLAP,
        available_tokens // 4,
    )

    step = max(
        1,
        available_tokens - overlap,
    )

    chunks = []

    for index, start in enumerate(
        range(0, len(content_ids), step),
        start=1,
    ):

        end = min(
            start + available_tokens,
            len(content_ids),
        )

        piece_ids = content_ids[start:end]

        piece_text = tokenizer.decode(
            piece_ids,
            skip_special_tokens=True,
        ).strip()

        if piece_text:
            chunk_label = (
                f"{label} - phần {index}"
                if label
                else f"Phần {index}"
            )

            chunks.append(
                format_labeled_text(
                    chunk_label,
                    piece_text,
                )
            )

        if end >= len(content_ids):
            break

    return chunks


# ============================================================
# 5. SEMANTIC BLOCK EXTRACTION
# ============================================================

def extract_semantic_blocks(
    value: Any,
    tokenizer: Any,
    max_tokens: int,
    label: str = "",
) -> list[str]:
    """
    Tách dữ liệu thành các đoạn có ý nghĩa hoàn chỉnh.

    Nguyên tắc:

    - Giữ nguyên object nếu còn trong giới hạn token.
    - Giữ nguyên cặp question-answer.
    - Danh sách dài được tách theo từng phần tử.
    - Dictionary dài được tách theo từng trường.
    - Nội dung chữ quá dài mới chia theo token.
    """

    rendered = render_value(value)

    if not rendered.strip():
        return []

    candidate = format_labeled_text(
        label,
        rendered,
    )

    candidate_length = len(
        encode_token_ids(
            candidate,
            tokenizer,
        )
    )

    # Trường hợp nội dung còn nằm trong giới hạn:
    # giữ nguyên toàn bộ nội dung.
    if candidate_length <= max_tokens:
        return [candidate]

    # --------------------------------------------------------
    # 5.1. HANDLE DICTIONARY
    # --------------------------------------------------------

    if isinstance(value, dict):

        # Đặc biệt xử lý ví dụ question-answer.
        # Ưu tiên giữ câu hỏi và câu trả lời trong cùng block.

        if (
            "question" in value
            and "answer" in value
        ):

            question = render_value(
                value.get("question")
            )

            answer = render_value(
                value.get("answer")
            )

            qa_content = (
                f"Câu hỏi: {question}\n"
                f"Trả lời: {answer}"
            )

            qa_candidate = format_labeled_text(
                label,
                qa_content,
            )

            qa_length = len(
                encode_token_ids(
                    qa_candidate,
                    tokenizer,
                )
            )

            blocks = []

            if qa_length <= max_tokens:

                blocks.append(qa_candidate)

            else:
                # Nếu riêng câu trả lời quá dài,
                # lặp lại câu hỏi ở từng phần trả lời.

                answer_prefix = (
                    f"Câu hỏi: {question}\n"
                    f"Trả lời:"
                )

                answer_blocks = split_oversized_text(
                    text=answer,
                    label=format_labeled_text(
                        label,
                        answer_prefix,
                    ),
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                )

                blocks.extend(answer_blocks)

            # Xử lý các trường bổ sung như reasoning.
            # Không bỏ sót nội dung ngoài question-answer.

            for key, item in value.items():

                if key in {"question", "answer"}:
                    continue

                child_label = (
                    f"{label} - "
                    f"{key.replace('_', ' ')}"
                )

                blocks.extend(
                    extract_semantic_blocks(
                        value=item,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        label=child_label,
                    )
                )

            return blocks

        # Dictionary thông thường: chia theo từng trường.

        blocks = []

        for key, item in value.items():

            child_label = (
                f"{label} - {key.replace('_', ' ')}"
                if label
                else key.replace("_", " ")
            )

            blocks.extend(
                extract_semantic_blocks(
                    value=item,
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                    label=child_label,
                )
            )

        return blocks

    # --------------------------------------------------------
    # 5.2. HANDLE LIST
    # --------------------------------------------------------

    if isinstance(value, list):

        blocks = []

        for index, item in enumerate(
            value,
            start=1,
        ):

            child_label = (
                f"{label} - mục {index}"
                if label
                else f"Mục {index}"
            )

            blocks.extend(
                extract_semantic_blocks(
                    value=item,
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                    label=child_label,
                )
            )

        return blocks

    # --------------------------------------------------------
    # 5.3. HANDLE LONG TEXT
    # --------------------------------------------------------

    return split_oversized_text(
        text=str(value),
        label=label,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
    )


# ============================================================
# 6. PACK SEMANTIC BLOCKS INTO CHUNKS
# ============================================================

def pack_semantic_blocks(
    blocks: list[str],
    context: str,
    tokenizer: Any,
    max_seq_length: int,
) -> list[str]:
    """
    Ghép các block hoàn chỉnh thành chunks.

    Kiểm tra độ dài token của toàn bộ văn bản
    bao gồm cả phần ngữ cảnh và token đặc biệt.
    """

    chunks = []
    current_blocks = []

    for block in blocks:

        candidate_blocks = (
            current_blocks + [block]
        )

        candidate_text = (
            context
            + "\n"
            + "\n".join(candidate_blocks)
        )

        candidate_length = len(
            encode_token_ids(
                candidate_text,
                tokenizer,
                add_special_tokens=True,
            )
        )

        # Nếu vẫn trong giới hạn, tiếp tục ghép.
        if candidate_length <= max_seq_length:

            current_blocks.append(block)
            continue

        # Lưu chunk hiện tại trước khi chuyển sang chunk mới.
        if current_blocks:

            chunks.append(
                context
                + "\n"
                + "\n".join(current_blocks)
            )

            current_blocks = []

        # Kiểm tra block riêng lẻ.
        single_text = (
            context
            + "\n"
            + block
        )

        single_length = len(
            encode_token_ids(
                single_text,
                tokenizer,
                add_special_tokens=True,
            )
        )

        if single_length > max_seq_length:

            raise EmbeddingError(
                "Có một semantic block vượt giới hạn token "
                "sau khi ghép ngữ cảnh. "
                "Cần kiểm tra lại quy trình chia nội dung.\n"
                f"Block: {block[:150]}"
            )

        current_blocks.append(block)

    # Lưu phần còn lại.
    if current_blocks:

        chunks.append(
            context
            + "\n"
            + "\n".join(current_blocks)
        )

    return chunks


# ============================================================
# 7. BUILD EMBEDDING CHUNKS
# ============================================================

def build_embedding_chunks(
    knowledge_units: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
) -> list[dict[str, Any]]:
    """
    Chuyển các đơn vị kiến thức thành chunks.

    Bảo toàn:
    - Knowledge ID.
    - Tên kiến thức.
    - Danh mục.
    - Nội dung từng phần.
    - File JSON nguồn.

    Ưu tiên giữ nguyên các nội dung có cấu trúc.
    """

    chunks = []

    for unit in knowledge_units:

        knowledge_id = unit["id"]
        knowledge_name = unit["name"]

        category_id = unit.get(
            "_category_id",
            "",
        )

        category_name = unit.get(
            "_category_name",
            "",
        )

        source_file = unit.get(
            "_source_file",
            "",
        )

        for section_key, section_name in SECTION_FIELDS:

            raw_content = unit.get(section_key)

            if raw_content is None:
                continue

            context = (
                f"Chủ đề: {category_name}. "
                f"Kiến thức: {knowledge_name}. "
                f"Nội dung: {section_name}."
            )

            # Tính số token còn lại sau khi đưa ngữ cảnh vào.
            context_length = len(
                encode_token_ids(
                    context + "\n",
                    tokenizer,
                    add_special_tokens=True,
                )
            )

            # Dự phòng để tránh vượt giới hạn do cách
            # tokenizer ghép các token ở ranh giới văn bản.
            max_content_tokens = (
                max_seq_length - context_length - 4
            )

            if max_content_tokens < 32:
                raise EmbeddingError(
                    f"Ngữ cảnh quá dài tại kiến thức: {knowledge_id}"
                )

            # Bước 1: Tách thành các semantic blocks.
            semantic_blocks = extract_semantic_blocks(
                value=raw_content,
                tokenizer=tokenizer,
                max_tokens=max_content_tokens,
                label=section_name,
            )

            if not semantic_blocks:
                continue

            # Bước 2: Ghép các block thành chunks.
            text_chunks = pack_semantic_blocks(
                blocks=semantic_blocks,
                context=context,
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
            )

            # Bước 3: Tạo metadata cho từng chunk.
            for index, chunk_text in enumerate(
                text_chunks,
                start=1,
            ):

                chunk_id = (
                    f"{knowledge_id}_"
                    f"{section_key}_"
                    f"{index}"
                )

                chunks.append({
                    "chunk_id": chunk_id,
                    "knowledge_id": knowledge_id,
                    "name": knowledge_name,
                    "category_id": category_id,
                    "category_name": category_name,
                    "section": section_key,
                    "section_name": section_name,
                    "source_file": source_file,
                    "chunk_index": index,
                    "text": chunk_text,
                })

    return chunks


# ============================================================
# 8. EMBEDDING ENGINE
# ============================================================

class EmbeddingEngine:
    """
    Quản lý mô hình Vietnamese-SBERT.

    Chức năng:
    - Tải mô hình.
    - Kiểm tra số chiều vector.
    - Chuyển văn bản thành embeddings.
    - Chuyển câu hỏi thành query embedding.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
    ):

        print(
            f"Đang tải embedding model: {model_name}"
        )

        try:
            self.model = SentenceTransformer(
                model_name
            )

        except Exception as error:
            raise EmbeddingError(
                f"Không thể tải embedding model: {error}"
            ) from error

        # Sử dụng tên phương thức mới nếu thư viện hỗ trợ.
        dimension_method = getattr(
            self.model,
            "get_embedding_dimension",
            None,
        )

        if callable(dimension_method):
            self.dimension = dimension_method()

        else:
            self.dimension = (
                self.model.get_sentence_embedding_dimension()
            )

        self.dimension = int(self.dimension)

        self.max_seq_length = int(
            self.model.max_seq_length
        )

        self.tokenizer = self.model.tokenizer

        if self.dimension != EMBEDDING_DIMENSION:
            raise EmbeddingError(
                f"Sai số chiều embedding. "
                f"Yêu cầu: {EMBEDDING_DIMENSION}, "
                f"thực tế: {self.dimension}"
            )

        print("Embedding model đã sẵn sàng.")
        print("Số chiều vector:", self.dimension)
        print("Độ dài token tối đa:", self.max_seq_length)

    # --------------------------------------------------------
    # ENCODE TEXTS
    # --------------------------------------------------------

    def encode_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """
        Chuyển danh sách văn bản thành vector.
        """

        if not texts:
            raise EmbeddingError(
                "Không có văn bản để tạo embedding."
            )

        # Kiểm tra độ dài từng chunk trước khi embedding.
        for index, text in enumerate(texts):

            token_count = len(
                encode_token_ids(
                    text,
                    self.tokenizer,
                    add_special_tokens=True,
                )
            )

            if token_count > self.max_seq_length:
                raise EmbeddingError(
                    f"Chunk thứ {index + 1} vượt giới hạn token. "
                    f"Số token: {token_count}, "
                    f"giới hạn: {self.max_seq_length}."
                )

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        except Exception as error:
            raise EmbeddingError(
                f"Lỗi khi tạo embeddings: {error}"
            ) from error

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise EmbeddingError(
                "Embeddings phải có dạng ma trận 2 chiều."
            )

        if embeddings.shape[1] != self.dimension:
            raise EmbeddingError(
                "Kích thước vector không đúng cấu hình."
            )

        if not np.isfinite(embeddings).all():
            raise EmbeddingError(
                "Embeddings chứa giá trị không hợp lệ."
            )

        return embeddings

    # --------------------------------------------------------
    # ENCODE QUERY
    # --------------------------------------------------------

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        """
        Chuyển câu hỏi người dùng thành vector.

        Module 5 sử dụng hàm này để tìm kiếm
        kiến thức có ngữ nghĩa tương đồng.
        """

        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError(
                "Câu hỏi không được để trống."
            )

        vector = self.model.encode(
            query.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return np.asarray(
            vector,
            dtype=np.float32,
        )


# ============================================================
# 9. SAVE EMBEDDINGS AND METADATA
# ============================================================

def save_embeddings(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
) -> None:
    """
    Lưu vector và metadata vào database.

    File NPZ:
    - chunk_ids
    - knowledge_ids
    - texts
    - embeddings

    File JSON:
    - Thông tin chi tiết của từng chunk.
    """

    if len(chunks) != len(embeddings):
        raise EmbeddingError(
            "Số chunks và số vector không khớp."
        )

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    chunk_ids = np.array(
        [item["chunk_id"] for item in chunks],
        dtype=str,
    )

    knowledge_ids = np.array(
        [item["knowledge_id"] for item in chunks],
        dtype=str,
    )

    texts = np.array(
        [item["text"] for item in chunks],
        dtype=str,
    )

    # Lưu vector.
    np.savez_compressed(
        EMBEDDINGS_FILE,
        chunk_ids=chunk_ids,
        knowledge_ids=knowledge_ids,
        texts=texts,
        embeddings=embeddings,
    )

    # Lưu metadata.
    metadata = {
        "source_type": "json_knowledge",
        "model_name": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "total_chunks": len(chunks),
        "total_knowledge_units": len(
            set(knowledge_ids.tolist())
        ),
        "chunks": [
            {
                key: value
                for key, value in item.items()
                if key != "text"
            }
            for item in chunks
        ],
    }

    with METADATA_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nĐã lưu dữ liệu embedding:")
    print("Vector:", EMBEDDINGS_FILE)
    print("Metadata:", METADATA_FILE)


# ============================================================
# 10. CREATE KNOWLEDGE EMBEDDINGS
# ============================================================

def create_knowledge_embeddings() -> dict[str, Any]:
    """
    Quy trình embedding hoàn chỉnh cho kho JSON.

    Chỉ xử lý dữ liệu từ knowledge_loader.py.
    Không đọc hoặc embedding dữ liệu PDF.
    """

    print("\nĐang nạp kho kiến thức JSON...")

    knowledge_units = load_knowledge_units()

    print(
        "Số đơn vị kiến thức:",
        len(knowledge_units),
    )

    if not knowledge_units:
        raise EmbeddingError(
            "Kho kiến thức JSON hiện không có dữ liệu."
        )

    # Khởi tạo mô hình.
    engine = EmbeddingEngine()

    # Chia dữ liệu thành chunks.
    print("\nĐang tạo các semantic chunks...")

    chunks = build_embedding_chunks(
        knowledge_units=knowledge_units,
        tokenizer=engine.tokenizer,
        max_seq_length=engine.max_seq_length,
    )

    if not chunks:
        raise EmbeddingError(
            "Không tạo được chunks từ kho kiến thức."
        )

    # Kiểm tra ID chunk.
    chunk_ids = [
        item["chunk_id"]
        for item in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise EmbeddingError(
            "Phát hiện chunk_id bị trùng lặp."
        )

    print("Tổng số chunks:", len(chunks))

    # Tạo embeddings.
    print("\nĐang chuyển đổi văn bản thành vector...")

    texts = [
        item["text"]
        for item in chunks
    ]

    embeddings = engine.encode_texts(texts)

    # Lưu kết quả.
    save_embeddings(
        chunks=chunks,
        embeddings=embeddings,
    )

    return {
        "total_knowledge_units": len(knowledge_units),
        "total_chunks": len(chunks),
        "embedding_dimension": engine.dimension,
        "embeddings_shape": embeddings.shape,
    }


# ============================================================
# 11. MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("MODULE 4 - EMBEDDING MELody AI")
    print("=" * 60)

    try:
        result = create_knowledge_embeddings()

        print("\n" + "=" * 60)
        print("KẾT QUẢ EMBEDDING")
        print("=" * 60)

        print(
            "Số đơn vị kiến thức:",
            result["total_knowledge_units"],
        )

        print(
            "Số chunks:",
            result["total_chunks"],
        )

        print(
            "Số chiều vector:",
            result["embedding_dimension"],
        )

        print(
            "Kích thước ma trận:",
            result["embeddings_shape"],
        )

        print("=" * 60)
        print("MODULE 4 HOÀN THÀNH!")

    except (
        EmbeddingError,
        KnowledgeLoaderError,
    ) as error:

        print("\nLỖI MODULE 4:")
        print(error)

    except Exception as error:

        print("\nLỖI KHÔNG XÁC ĐỊNH:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    main()
