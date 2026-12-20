
import math
from typing import Any

from modules.config import (
    DEFAULT_TOP_K,
    VECTOR_CANDIDATES,
    KEYWORD_CANDIDATES,
    RRF_WEIGHT,
    KEYWORD_WEIGHT,
    COVERAGE_WEIGHT,
)

from modules.retrieval import (
    RetrievalEngine,
    RetrievalError,
    normalize_text,
    tokenize,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

CANDIDATE_POOL_SIZE = (
    VECTOR_CANDIDATES + KEYWORD_CANDIDATES
)

# Ưu tiên mức độ liên quan trong tên kiến thức.
TITLE_WEIGHT = 0.85
CONTENT_WEIGHT = 0.10
CATEGORY_WEIGHT = 0.05

# Những từ ít mang ý nghĩa phân biệt khi tìm kiếm.
STOPWORDS = {
    "la", "gi", "nhu", "the", "nao",
    "trong", "cua", "co", "nhung",
    "mot", "cac", "cho", "hay", "va",
    "duoc", "khong", "tai", "sao",
    "gom", "bao", "nhieu", "ve",
}


class RerankerError(Exception):
    """Lỗi trong quá trình sắp xếp lại kết quả."""


# ============================================================
# 2. TEXT AND COVERAGE SCORING
# ============================================================

def get_query_tokens(query: str) -> set[str]:
    """
    Lấy các từ khóa quan trọng trong câu hỏi.
    """

    return {
        token
        for token in tokenize(query)
        if token not in STOPWORDS
    }


def calculate_coverage(
    query_tokens: set[str],
    text: str,
) -> float:
    """
    Tính tỷ lệ từ khóa của câu hỏi xuất hiện
    trong một nội dung.
    """

    if not query_tokens:
        return 0.0

    content_tokens = set(tokenize(text))

    matched = query_tokens & content_tokens

    return len(matched) / len(query_tokens)


def calculate_relevance_coverage(
    query_tokens: set[str],
    result: dict[str, Any],
) -> dict[str, float]:
    """
    Đánh giá mức độ phù hợp giữa câu hỏi và:

    - Tên kiến thức.
    - Nội dung chunk.
    - Danh mục kiến thức.
    """

    name_score = calculate_coverage(
        query_tokens,
        result.get("name", ""),
    )

    content_score = calculate_coverage(
        query_tokens,
        result.get("text", ""),
    )

    category_score = calculate_coverage(
        query_tokens,
        result.get("category_name", ""),
    )

    coverage_score = (
        TITLE_WEIGHT * name_score
        + CONTENT_WEIGHT * content_score
        + CATEGORY_WEIGHT * category_score
    )

    return {
        "title_coverage": name_score,
        "content_coverage": content_score,
        "category_coverage": category_score,
        "coverage_score": coverage_score,
    }


# ============================================================
# 3. RERANKER ENGINE
# ============================================================

class Reranker:
    """
    Sắp xếp lại kết quả Hybrid Search.

    Sử dụng ba tiêu chí:

    1. RRF score:
       Thứ hạng từ Hybrid Search.

    2. Keyword score:
       Mức độ khớp từ khóa.

    3. Coverage score:
       Mức độ phù hợp giữa câu hỏi và kiến thức.

    Không cần tải thêm mô hình AI.
    """

    def __init__(
        self,
        retrieval_engine: RetrievalEngine | None = None,
        candidate_pool_size: int = CANDIDATE_POOL_SIZE,
    ):

        print("Đang khởi tạo Reranker...")

        if candidate_pool_size <= 0:
            raise RerankerError(
                "candidate_pool_size phải lớn hơn 0."
            )

        self.retrieval_engine = (
            retrieval_engine
            if retrieval_engine is not None
            else RetrievalEngine()
        )

        self.candidate_pool_size = candidate_pool_size

        total_weight = (
            RRF_WEIGHT
            + KEYWORD_WEIGHT
            + COVERAGE_WEIGHT
        )

        if total_weight <= 0:
            raise RerankerError(
                "Tổng trọng số Reranker không hợp lệ."
            )

        # Chuẩn hóa trọng số để tổng bằng 1.
        self.rrf_weight = RRF_WEIGHT / total_weight
        self.keyword_weight = KEYWORD_WEIGHT / total_weight
        self.coverage_weight = COVERAGE_WEIGHT / total_weight

        print("Reranker đã sẵn sàng.")
        print("Số ứng viên tối đa:", self.candidate_pool_size)

    # ========================================================
    # 3.1. RETRIEVE CANDIDATES
    # ========================================================

    def retrieve_candidates(
        self,
        query: str,
    ) -> list[dict[str, Any]]:
        """
        Lấy danh sách ứng viên từ Module 5.

        Lấy nhiều kết quả hơn top_k cuối cùng
        để Reranker có thêm lựa chọn.
        """

        return self.retrieval_engine.hybrid_search(
            query=query,
            top_k=self.candidate_pool_size,
            vector_candidates=VECTOR_CANDIDATES,
            keyword_candidates=KEYWORD_CANDIDATES,
        )

    # ========================================================
    # 3.2. RRF NORMALIZATION
    # ========================================================

    def normalize_rrf_score(
        self,
        score: float,
        max_score: float,
    ) -> float:
        """
        Chuẩn hóa điểm RRF.

        Sử dụng căn bậc bốn để giảm ảnh hưởng quá lớn
        của thứ hạng ban đầu, tạo cơ hội cho các ứng viên
        có tên kiến thức phù hợp được cải thiện thứ hạng.
        """

        if max_score <= 0 or score <= 0:
            return 0.0

        ratio = min(
            max(score / max_score, 0.0),
            1.0,
        )

        return ratio ** 0.25

    # ========================================================
    # 3.3. KEYWORD NORMALIZATION
    # ========================================================

    def normalize_keyword_score(
        self,
        score: float,
        max_score: float,
    ) -> float:
        """
        Chuẩn hóa điểm BM25 bằng logarit.
        """

        if max_score <= 0 or score <= 0:
            return 0.0

        return (
            math.log1p(score)
            / math.log1p(max_score)
        )

    # ========================================================
    # 3.4. CALCULATE FINAL SCORE
    # ========================================================

    def calculate_rerank_score(
        self,
        query_tokens: set[str],
        result: dict[str, Any],
        max_rrf_score: float,
        max_keyword_score: float,
    ) -> dict[str, Any]:
        """
        Tính điểm cuối cùng cho một kết quả.
        """

        # Điểm RRF
        rrf_score = float(
            result.get("hybrid_score", 0.0)
        )

        normalized_rrf = self.normalize_rrf_score(
            rrf_score,
            max_rrf_score,
        )

        # Điểm BM25
        raw_keyword = result.get("keyword_score")

        keyword_score = (
            float(raw_keyword)
            if raw_keyword is not None
            else 0.0
        )

        normalized_keyword = self.normalize_keyword_score(
            keyword_score,
            max_keyword_score,
        )

        # Điểm độ bao phủ từ khóa
        coverage_features = calculate_relevance_coverage(
            query_tokens,
            result,
        )

        coverage_score = coverage_features[
            "coverage_score"
        ]

        # Tổng hợp điểm
        final_score = (
            self.rrf_weight * normalized_rrf
            + self.keyword_weight * normalized_keyword
            + self.coverage_weight * coverage_score
        )

        scored_result = dict(result)

        scored_result.update({
            "normalized_rrf_score": normalized_rrf,
            "normalized_keyword_score": normalized_keyword,
            "rerank_score": final_score,
            "rerank_features": coverage_features,
        })

        return scored_result

    # ========================================================
    # 3.5. RERANK RESULTS
    # ========================================================

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Sắp xếp lại danh sách kết quả truy xuất.

        Nếu không truyền candidates,
        hệ thống tự động lấy kết quả từ Module 5.
        """

        if not isinstance(query, str) or not query.strip():
            raise RerankerError(
                "Câu hỏi không được để trống."
            )

        if top_k <= 0:
            raise RerankerError(
                "top_k phải lớn hơn 0."
            )

        # Lấy ứng viên nếu chưa được cung cấp.
        if candidates is None:
            candidates = self.retrieve_candidates(
                query.strip()
            )

        if not candidates:
            return []

        query_tokens = get_query_tokens(
            query.strip()
        )

        max_rrf_score = max(
            float(item.get("hybrid_score", 0.0))
            for item in candidates
        )

        max_keyword_score = max(
            (
                float(item.get("keyword_score") or 0.0)
                for item in candidates
            ),
            default=0.0,
        )

        # Tính điểm cho từng ứng viên.
        reranked_results = []

        for result in candidates:

            scored_result = self.calculate_rerank_score(
                query_tokens=query_tokens,
                result=result,
                max_rrf_score=max_rrf_score,
                max_keyword_score=max_keyword_score,
            )

            reranked_results.append(
                scored_result
            )

        # Sắp xếp theo điểm Reranker giảm dần.
        reranked_results.sort(
            key=lambda item: (
                -item["rerank_score"],
                -item["hybrid_score"],
            )
        )

        final_results = reranked_results[:top_k]

        # Đánh số thứ hạng mới.
        for rank, result in enumerate(
            final_results,
            start=1,
        ):
            result["rerank_rank"] = rank

        return final_results


# ============================================================
# 4. DISPLAY RERANKED RESULTS
# ============================================================

def display_results(
    results: list[dict[str, Any]],
) -> None:
    """
    Hiển thị kết quả sau khi Reranker sắp xếp.
    """

    print("\n" + "=" * 65)
    print("KẾT QUẢ RERANKING - MELody AI")
    print("=" * 65)

    if not results:
        print("Không tìm thấy kiến thức phù hợp.")
        return

    for result in results:

        print(f"\nKẾT QUẢ {result['rerank_rank']}")
        print("-" * 65)

        print("Chunk ID:", result["chunk_id"])
        print("Knowledge ID:", result["knowledge_id"])
        print("Tên kiến thức:", result["name"])
        print("Danh mục:", result["category_name"])
        print("Phần nội dung:", result["section_name"])

        print(
            "Rerank Score:",
            round(result["rerank_score"], 6),
        )

        print(
            "RRF Score:",
            round(result["normalized_rrf_score"], 6),
        )

        print(
            "Keyword Score:",
            round(result["normalized_keyword_score"], 6),
        )

        features = result["rerank_features"]

        print(
            "Title Coverage:",
            round(features["title_coverage"], 4),
        )

        print(
            "Content Coverage:",
            round(features["content_coverage"], 4),
        )

        print(
            "Category Coverage:",
            round(features["category_coverage"], 4),
        )

        print("\nNỘI DUNG:")
        print(result["text"][:1000])

    print("\n" + "=" * 65)


# ============================================================
# 5. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MODULE 6 - RERANKER MELody AI")
    print("=" * 65)

    try:
        # Chỉ khởi tạo RetrievalEngine một lần.
        retrieval_engine = RetrievalEngine()

        reranker = Reranker(
            retrieval_engine=retrieval_engine,
        )

        print("\nHệ thống đã sẵn sàng.")

        query = input(
            "\nNhập câu hỏi nhạc lý: "
        ).strip()

        if not query:
            print("Bạn chưa nhập câu hỏi.")
            return

        print("\nĐang truy xuất ứng viên từ Module 5...")

        candidates = reranker.retrieve_candidates(
            query
        )

        print(
            "Tổng số ứng viên:",
            len(candidates),
        )

        print("\nĐang đánh giá và sắp xếp lại...")

        results = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=DEFAULT_TOP_K,
        )

        display_results(results)

    except (
        RerankerError,
        RetrievalError,
    ) as error:

        print("\nLỖI MODULE 6:")
        print(error)

    except KeyboardInterrupt:

        print("\nĐã dừng chương trình.")

    except Exception as error:

        print("\nLỖI KHÔNG XÁC ĐỊNH:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    main()
