
import json
import math
import re
import unicodedata

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from modules.config import (
    EMBEDDING_DIMENSION,
    VECTOR_CANDIDATES,
    KEYWORD_CANDIDATES,
    DEFAULT_TOP_K,
    RRF_K,
)

from modules.embedding import (
    EmbeddingEngine,
    EmbeddingError,
    EMBEDDINGS_FILE,
    METADATA_FILE,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BM25_K1 = 1.5
BM25_B = 0.75

PHRASE_BOOST = 1.5

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[#b°+][a-z0-9]*)?(?:/[a-z0-9]+)?"
)


class RetrievalError(Exception):
    """Lỗi trong quá trình tìm kiếm kiến thức."""


# ============================================================
# 2. TEXT NORMALIZATION AND TOKENIZATION
# ============================================================

def normalize_text(text: str) -> str:
    """
    Chuẩn hóa văn bản để tìm kiếm từ khóa.

    - Chuyển thành chữ thường.
    - Loại bỏ dấu tiếng Việt.
    - Chuẩn hóa đ và các ký hiệu thăng, giáng.
    - Giữ lại ký hiệu âm nhạc cần thiết.
    """

    text = str(text).lower()

    text = text.replace("♯", "#")
    text = text.replace("♭", "b")

    text = text.replace("đ", "d")

    normalized = unicodedata.normalize(
        "NFD",
        text,
    )

    normalized = "".join(
        char
        for char in normalized
        if unicodedata.category(char) != "Mn"
    )

    return normalized


def tokenize(text: str) -> list[str]:
    """
    Tách văn bản thành các từ khóa.

    Hỗ trợ:
    - Thuật ngữ nhạc lý.
    - Tên nốt C, D, E, F, G, A, B.
    - Ký hiệu C#, F#m, Bb, C7, C/E...
    - Từ khóa tiếng Việt có dấu.
    """

    normalized = normalize_text(text)

    return TOKEN_PATTERN.findall(normalized)


# ============================================================
# 3. LOAD EMBEDDING DATA AND METADATA
# ============================================================

def load_embedding_data() -> dict[str, Any]:
    """
    Đọc vector embeddings và metadata được tạo ở Module 4.

    Kiểm tra:
    - File đầu vào tồn tại.
    - Kích thước vector hợp lệ.
    - Số lượng chunks và metadata khớp nhau.
    - ID chunk không trùng.
    - Dữ liệu tìm kiếm chỉ thuộc nguồn JSON.
    """

    if not EMBEDDINGS_FILE.exists():
        raise RetrievalError(
            f"Không tìm thấy file embeddings: {EMBEDDINGS_FILE}"
        )

    if not METADATA_FILE.exists():
        raise RetrievalError(
            f"Không tìm thấy file metadata: {METADATA_FILE}"
        )

    try:
        with np.load(
            EMBEDDINGS_FILE,
            allow_pickle=False,
        ) as archive:

            chunk_ids = archive["chunk_ids"].astype(str)
            knowledge_ids = archive["knowledge_ids"].astype(str)
            texts = archive["texts"].astype(str)

            embeddings = np.asarray(
                archive["embeddings"],
                dtype=np.float32,
            )

    except Exception as error:
        raise RetrievalError(
            f"Không thể đọc dữ liệu embeddings: {error}"
        ) from error

    try:
        with METADATA_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

            metadata = json.load(file)

    except Exception as error:
        raise RetrievalError(
            f"Không thể đọc metadata: {error}"
        ) from error

    chunks = metadata.get("chunks")

    if not isinstance(chunks, list):
        raise RetrievalError(
            "Metadata không chứa danh sách chunks hợp lệ."
        )

    # Kiểm tra kích thước vector
    if embeddings.ndim != 2:
        raise RetrievalError(
            "Embeddings phải là ma trận 2 chiều."
        )

    if embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise RetrievalError(
            f"Sai số chiều vector: {embeddings.shape[1]}, "
            f"yêu cầu {EMBEDDING_DIMENSION}."
        )

    # Kiểm tra số lượng dữ liệu
    total = len(chunk_ids)

    if not (
        total == len(knowledge_ids)
        == len(texts)
        == len(chunks)
        == embeddings.shape[0]
    ):
        raise RetrievalError(
            "Số lượng embeddings, chunks và metadata không khớp."
        )

    # Kiểm tra ID trùng lặp
    if len(set(chunk_ids.tolist())) != total:
        raise RetrievalError(
            "Phát hiện chunk_id bị trùng lặp."
        )

    # Kiểm tra liên kết metadata
    metadata_ids = [
        item.get("chunk_id")
        for item in chunks
    ]

    if metadata_ids != chunk_ids.tolist():
        raise RetrievalError(
            "Thứ tự chunk_id trong metadata không khớp file embeddings."
        )

    # Bảo đảm nguồn dữ liệu hiện tại chỉ là JSON
    for item in chunks:
        source_file = item.get("source_file", "")

        if source_file and Path(source_file).suffix.lower() != ".json":
            raise RetrievalError(
                f"Phát hiện nguồn không phải JSON: {source_file}"
            )

    if not np.isfinite(embeddings).all():
        raise RetrievalError(
            "Embeddings chứa giá trị không hợp lệ."
        )

    if total == 0:
        raise RetrievalError(
            "Kho embeddings hiện không có dữ liệu."
        )

    return {
        "chunk_ids": chunk_ids,
        "knowledge_ids": knowledge_ids,
        "texts": texts,
        "embeddings": embeddings,
        "chunks": chunks,
        "total_chunks": total,
    }


# ============================================================
# 4. VECTOR SEARCH
# ============================================================

def get_top_indices(
    scores: np.ndarray,
    top_n: int,
) -> np.ndarray:
    """
    Lấy chỉ số của top N kết quả có điểm cao nhất.
    """

    if top_n <= 0:
        return np.array([], dtype=np.int64)

    count = min(
        top_n,
        len(scores),
    )

    if count == 0:
        return np.array([], dtype=np.int64)

    if count == len(scores):
        indices = np.argsort(scores)[::-1]

    else:
        candidates = np.argpartition(
            scores,
            -count,
        )[-count:]

        indices = candidates[
            np.argsort(scores[candidates])[::-1]
        ]

    return indices


# ============================================================
# 5. RETRIEVAL ENGINE
# ============================================================

class RetrievalEngine:
    """
    Hệ thống tìm kiếm kiến thức MELody AI.

    Bao gồm:
    1. Vector Search.
    2. Keyword Search sử dụng BM25.
    3. Hybrid Search sử dụng Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        load_embedding_model: bool = True,
    ):

        print("Đang tải dữ liệu Retrieval...")

        data = load_embedding_data()

        self.chunk_ids = data["chunk_ids"]
        self.knowledge_ids = data["knowledge_ids"]
        self.texts = data["texts"]
        self.embeddings = data["embeddings"]
        self.chunks = data["chunks"]

        self.total_chunks = data["total_chunks"]

        # Khởi tạo embedding model để mã hóa câu hỏi
        self.embedding_engine = None

        if load_embedding_model:
            try:
                self.embedding_engine = EmbeddingEngine()

            except EmbeddingError as error:
                raise RetrievalError(
                    f"Không thể khởi tạo embedding model: {error}"
                ) from error

        # Chuẩn bị dữ liệu tìm kiếm từ khóa
        self._prepare_keyword_index()

        print("Retrieval đã sẵn sàng.")
        print("Tổng số chunks:", self.total_chunks)

    # ========================================================
    # 5.1. PREPARE KEYWORD INDEX
    # ========================================================

    def _prepare_keyword_index(self) -> None:
        """
        Chuẩn bị dữ liệu phục vụ Keyword Search.

        Tính:
        - Danh sách token của từng chunk.
        - Độ dài từng chunk.
        - Tần suất xuất hiện của mỗi từ khóa.
        - Độ dài trung bình của các chunk.
        """

        self.normalized_texts = []
        self.document_tokens = []
        self.document_lengths = []

        document_frequency = Counter()

        for text in self.texts:

            normalized = normalize_text(text)

            tokens = tokenize(text)

            self.normalized_texts.append(normalized)
            self.document_tokens.append(tokens)

            length = len(tokens)

            self.document_lengths.append(length)

            document_frequency.update(
                set(tokens)
            )

        self.document_frequency = document_frequency

        self.average_document_length = (
            sum(self.document_lengths) / self.total_chunks
            if self.total_chunks > 0
            else 1.0
        )

    # ========================================================
    # 5.2. VECTOR SEARCH
    # ========================================================

    def vector_search(
        self,
        query: str,
        top_n: int = VECTOR_CANDIDATES,
    ) -> list[dict[str, Any]]:
        """
        Tìm kiếm ngữ nghĩa bằng cosine similarity.

        Vì vector trong Module 4 đã được chuẩn hóa L2,
        tích vô hướng giữa query và vector tương đương
        cosine similarity.
        """

        if self.embedding_engine is None:
            raise RetrievalError(
                "Embedding model chưa được khởi tạo."
            )

        if not isinstance(query, str) or not query.strip():
            raise RetrievalError(
                "Câu hỏi không được để trống."
            )

        query_vector = self.embedding_engine.encode_query(
            query.strip()
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        ).reshape(-1)

        if query_vector.shape[0] != EMBEDDING_DIMENSION:
            raise RetrievalError(
                "Kích thước vector câu hỏi không hợp lệ."
            )

        # Vector similarity
        similarities = np.dot(
            self.embeddings,
            query_vector,
        )

        indices = get_top_indices(
            similarities,
            top_n,
        )

        results = []

        for rank, index in enumerate(
            indices,
            start=1,
        ):

            results.append({
                "index": int(index),
                "vector_rank": rank,
                "vector_score": float(similarities[index]),
            })

        return results

    # ========================================================
    # 5.3. KEYWORD SEARCH - BM25
    # ========================================================

    def keyword_search(
        self,
        query: str,
        top_n: int = KEYWORD_CANDIDATES,
    ) -> list[dict[str, Any]]:
        """
        Tìm kiếm từ khóa bằng thuật toán BM25.

        BM25 đánh giá mức độ liên quan dựa trên:
        - Từ khóa xuất hiện trong câu hỏi.
        - Tần suất từ khóa trong chunk.
        - Mức độ phổ biến của từ khóa trong toàn bộ kho.
        - Độ dài của chunk.
        """

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        query_frequency = Counter(query_tokens)

        document_count = self.total_chunks

        scores = np.zeros(
            document_count,
            dtype=np.float32,
        )

        for index, doc_tokens in enumerate(
            self.document_tokens
        ):

            term_frequency = Counter(doc_tokens)

            doc_length = self.document_lengths[index]

            score = 0.0

            for term, query_count in query_frequency.items():

                tf = term_frequency.get(term, 0)

                if tf == 0:
                    continue

                df = self.document_frequency.get(
                    term,
                    0,
                )

                # Inverse Document Frequency
                idf = math.log(
                    1 + (
                        document_count - df + 0.5
                    ) / (
                        df + 0.5
                    )
                )

                denominator = tf + BM25_K1 * (
                    1 - BM25_B
                    + BM25_B
                    * doc_length
                    / max(self.average_document_length, 1.0)
                )

                bm25_score = (
                    idf
                    * tf
                    * (BM25_K1 + 1)
                    / denominator
                )

                score += query_count * bm25_score

            # Tăng điểm khi toàn bộ cụm truy vấn xuất hiện liên tiếp
            normalized_query = normalize_text(query).strip()

            if (
                len(normalized_query) >= 3
                and normalized_query in self.normalized_texts[index]
            ):
                score += PHRASE_BOOST

            scores[index] = score

        # Không trả về các chunk không có từ khóa phù hợp
        matched_indices = np.flatnonzero(
            scores > 0
        )

        if len(matched_indices) == 0:
            return []

        matched_scores = scores[matched_indices]

        local_order = get_top_indices(
            matched_scores,
            top_n,
        )

        indices = matched_indices[local_order]

        results = []

        for rank, index in enumerate(
            indices,
            start=1,
        ):

            results.append({
                "index": int(index),
                "keyword_rank": rank,
                "keyword_score": float(scores[index]),
            })

        return results

    # ========================================================
    # 5.4. HYBRID SEARCH - RECIPROCAL RANK FUSION
    # ========================================================

    def hybrid_search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        vector_candidates: int = VECTOR_CANDIDATES,
        keyword_candidates: int = KEYWORD_CANDIDATES,
    ) -> list[dict[str, Any]]:
        """
        Kết hợp Vector Search và Keyword Search.

        RRF:
            score = 1 / (k + rank)

        Kết quả của hai phương pháp được cộng điểm
        dựa trên thứ hạng, không cộng trực tiếp
        cosine similarity với BM25 score.
        """

        if not isinstance(query, str) or not query.strip():
            raise RetrievalError(
                "Câu hỏi không được để trống."
            )

        if top_k <= 0:
            raise RetrievalError(
                "top_k phải lớn hơn 0."
            )

        if vector_candidates <= 0 or keyword_candidates <= 0:
            raise RetrievalError(
                "Số lượng candidates phải lớn hơn 0."
            )

        print("\nĐang thực hiện Vector Search...")

        vector_results = self.vector_search(
            query,
            top_n=vector_candidates,
        )

        print(
            "Vector Search tìm được:",
            len(vector_results),
            "kết quả",
        )

        print("\nĐang thực hiện Keyword Search...")

        keyword_results = self.keyword_search(
            query,
            top_n=keyword_candidates,
        )

        print(
            "Keyword Search tìm được:",
            len(keyword_results),
            "kết quả",
        )

        # Lưu điểm và thứ hạng từ từng phương pháp
        vector_map = {
            item["index"]: item
            for item in vector_results
        }

        keyword_map = {
            item["index"]: item
            for item in keyword_results
        }

        # Hợp nhất tập ứng viên
        candidate_indices = (
            set(vector_map.keys())
            | set(keyword_map.keys())
        )

        if not candidate_indices:
            return []

        # Reciprocal Rank Fusion
        hybrid_scores = {}

        for index in candidate_indices:

            score = 0.0

            if index in vector_map:

                rank = vector_map[index]["vector_rank"]

                score += 1.0 / (
                    RRF_K + rank
                )

            if index in keyword_map:

                rank = keyword_map[index]["keyword_rank"]

                score += 1.0 / (
                    RRF_K + rank
                )

            hybrid_scores[index] = score

        # Sắp xếp ứng viên theo điểm RRF
        ranked_indices = sorted(
            candidate_indices,
            key=lambda index: (
                -hybrid_scores[index],
                index,
            ),
        )

        # Lấy top K kết quả
        final_indices = ranked_indices[:top_k]

        final_results = []

        for index in final_indices:

            metadata = dict(
                self.chunks[index]
            )

            vector_info = vector_map.get(index)
            keyword_info = keyword_map.get(index)

            matched_by = []

            if vector_info is not None:
                matched_by.append("vector")

            if keyword_info is not None:
                matched_by.append("keyword")

            metadata.update({
                "text": str(self.texts[index]),
                "vector_score": (
                    vector_info["vector_score"]
                    if vector_info is not None
                    else None
                ),
                "vector_rank": (
                    vector_info["vector_rank"]
                    if vector_info is not None
                    else None
                ),
                "keyword_score": (
                    keyword_info["keyword_score"]
                    if keyword_info is not None
                    else None
                ),
                "keyword_rank": (
                    keyword_info["keyword_rank"]
                    if keyword_info is not None
                    else None
                ),
                "hybrid_score": float(
                    hybrid_scores[index]
                ),
                "matched_by": matched_by,
            })

            final_results.append(metadata)

        return final_results

    # ========================================================
    # 5.5. GENERAL SEARCH FUNCTION
    # ========================================================

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Hàm tìm kiếm chính cho các module phía sau.

        Module 6 - Reranker có thể gọi hàm này
        để nhận danh sách kết quả ứng viên.
        """

        return self.hybrid_search(
            query=query,
            top_k=top_k,
        )


# ============================================================
# 6. DISPLAY SEARCH RESULTS
# ============================================================

def display_results(
    results: list[dict[str, Any]],
) -> None:
    """
    Hiển thị kết quả tìm kiếm để kiểm tra.
    """

    print("\n" + "=" * 65)
    print("KẾT QUẢ HYBRID SEARCH - MELody AI")
    print("=" * 65)

    if not results:
        print("Không tìm thấy kiến thức phù hợp.")
        return

    for index, result in enumerate(
        results,
        start=1,
    ):

        print(f"\nKẾT QUẢ {index}")
        print("-" * 65)

        print("Chunk ID:", result["chunk_id"])
        print("Knowledge ID:", result["knowledge_id"])
        print("Tên kiến thức:", result["name"])

        print("Danh mục:", result["category_name"])
        print("Phần nội dung:", result["section_name"])

        print("File nguồn:", result["source_file"])

        print("Phương pháp tìm thấy:", result["matched_by"])

        print(
            "Vector Score:",
            (
                round(result["vector_score"], 6)
                if result["vector_score"] is not None
                else "Không có"
            ),
        )

        print(
            "Keyword Score:",
            (
                round(result["keyword_score"], 6)
                if result["keyword_score"] is not None
                else "Không có"
            ),
        )

        print(
            "Hybrid Score:",
            round(result["hybrid_score"], 6),
        )

        print("\nNỘI DUNG:")
        print(result["text"][:1000])

    print("\n" + "=" * 65)


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MODULE 5 - HYBRID RETRIEVAL MELody AI")
    print("=" * 65)

    try:
        engine = RetrievalEngine()

        print("\nHệ thống đã sẵn sàng tìm kiếm.")
        query = input(
            "\nNhập câu hỏi nhạc lý: "
        ).strip()

        if not query:
            print("Bạn chưa nhập câu hỏi.")
            return

        results = engine.search(
            query=query,
            top_k=DEFAULT_TOP_K,
        )

        display_results(results)

    except (
        RetrievalError,
        EmbeddingError,
    ) as error:

        print("\nLỖI MODULE 5:")
        print(error)

    except KeyboardInterrupt:

        print("\nĐã dừng chương trình.")

    except Exception as error:

        print("\nLỖI KHÔNG XÁC ĐỊNH:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    main()
