from __future__ import annotations

import re
import unicodedata
from typing import Any

from modules.config import DEFAULT_TOP_K
from modules.knowledge_loader import KnowledgeLoaderError
from modules.reranker import Reranker, RerankerError
from modules.response_generator import (
    ResponseGenerator,
    ResponseGeneratorError,
    is_music_related_query,
)
from modules.retrieval import RetrievalEngine, RetrievalError


class ChatbotError(Exception):
    """Lỗi trong quá trình vận hành MELody AI."""


# Số đoạn JSON tối đa hiển thị cho mỗi câu trả lời.
MAX_JSON_CITATIONS = 3

# Các tên nốt dùng trong cách ghi quốc tế.
_NOTE_TOKEN = r"(?<![A-Za-z])([A-G](?:#|b)?)(?![A-Za-z])"
_NOTE_SEQUENCE = re.compile(
    r"(?<![A-Za-z])([A-G](?:#|b)?)(?:\s*[-–—,;/]\s*[A-G](?:#|b)?){2,}(?![A-Za-z])",
    flags=re.IGNORECASE,
)

_STOP_WORDS = {
    "la", "gi", "nao", "the", "nhu", "sao", "tai", "vi", "trong",
    "cua", "va", "mot", "nhung", "cac", "cho", "tu", "den", "co",
    "gom", "duoc", "tao", "thanh", "hay", "giua", "phan", "biet",
    "trinh", "bay", "cho", "biet", "toi", "em", "ban", "minh",
}


class MelodyChatbot:
    """Điều phối hỏi đáp MELody AI với JSON là nguồn kiến thức duy nhất.

    Luồng xử lý:
    1. Kiểm tra câu hỏi có thuộc phạm vi nhạc lý.
    2. Hybrid Retrieval trên 11 file JSON.
    3. Reranking các đoạn JSON tìm được.
    4. Sinh câu trả lời từ ResponseGenerator.
    5. Nếu người dùng bật trích dẫn, chọn các đoạn JSON thực sự hỗ trợ câu trả lời.

    Không sử dụng CitationManager, PDF hoặc API bên ngoài.
    """

    def __init__(self) -> None:
        print("=" * 60)
        print("ĐANG KHỞI TẠO MELody AI")
        print("=" * 60)

        try:
            self.retrieval_engine = RetrievalEngine()
            self.reranker = Reranker(
                retrieval_engine=self.retrieval_engine
            )
            self.response_generator = ResponseGenerator()
        except (
            RetrievalError,
            RerankerError,
            ResponseGeneratorError,
            KnowledgeLoaderError,
        ) as error:
            raise ChatbotError(
                f"Không thể khởi tạo chatbot: {error}"
            ) from error

        print("\nMELody AI đã sẵn sàng!")
        print("Kho kiến thức chính: 11 file JSON")
        print(
            "Số đơn vị kiến thức:",
            len(self.response_generator.knowledge_map),
        )
        print("Phương pháp: Hybrid Search + Reranking")
        print("Trích dẫn: Các đoạn nội dung JSON liên quan trực tiếp")
        print("Nguồn PDF: Không sử dụng")
        print("=" * 60)

    # ========================================================
    # 1. NORMALIZATION AND CITATION SCORING
    # ========================================================

    @staticmethod
    def _normalize(value: Any) -> str:
        """Chuẩn hóa tiếng Việt để so khớp nội dung và tên mục."""
        text = str(value or "").lower().strip()
        text = text.replace("đ", "d")
        text = unicodedata.normalize("NFD", text)
        text = "".join(
            char for char in text
            if unicodedata.category(char) != "Mn"
        )
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _tokens(cls, value: Any) -> set[str]:
        normalized = cls._normalize(value)
        words = re.findall(r"[a-z0-9#]+", normalized)
        return {
            word for word in words
            if len(word) > 1 and word not in _STOP_WORDS
        }

    @staticmethod
    def _extract_answer_notes(answer: str) -> list[str]:
        """Lấy chuỗi nốt kiểu C-E-G từ câu trả lời nếu có."""
        if not answer:
            return []

        match = _NOTE_SEQUENCE.search(answer)
        if not match:
            return []

        return [
            note.upper()
            for note in re.findall(_NOTE_TOKEN, match.group(0), re.IGNORECASE)
        ]

    @staticmethod
    def _contains_note_sequence(text: str, notes: list[str]) -> bool:
        """Kiểm tra đoạn JSON có chứa đúng chuỗi nốt của câu trả lời."""
        if not text or len(notes) < 3:
            return False

        # Cho phép JSON biểu diễn chuỗi nốt bằng dấu gạch, phẩy,
        # chấm phẩy, ngoặc kép hoặc dấu ngoặc vuông.
        separator = r"[\s\W_]*"
        pattern = (
            r"(?<![A-G#b])"
            + separator.join(re.escape(note) for note in notes)
            + r"(?![A-G#b])"
        )
        return re.search(pattern, text, flags=re.IGNORECASE) is not None

    @classmethod
    def _section_group(cls, section: Any, section_name: Any) -> str:
        label = cls._normalize(f"{section or ''} {section_name or ''}")

        if any(term in label for term in ("alias", "tu khoa", "ten goi khac")):
            return "aliases"
        if any(term in label for term in ("application", "ung dung", "ap dung")):
            return "application"
        if any(term in label for term in ("related", "lien quan")):
            return "related"
        if any(term in label for term in ("example", "vi du", "minh hoa")):
            return "examples"
        if any(term in label for term in ("structure", "cau truc", "cau tao")):
            return "structure"
        if any(term in label for term in ("definition", "dinh nghia", "khai niem")):
            return "definition"
        if any(term in label for term in ("rule", "quy tac", "luu y")):
            return "rules"
        if any(term in label for term in ("function", "chuc nang", "vai tro")):
            return "function"
        if any(term in label for term in ("mistake", "sai lam", "nham lan")):
            return "common_mistakes"
        return "other"

    @classmethod
    def _citation_score(
        cls,
        query: str,
        answer: str,
        item: dict[str, Any],
        response_knowledge_id: str | None,
        answer_notes: list[str],
    ) -> tuple[float, bool]:
        text = str(item.get("text") or item.get("content") or "").strip()
        if not text:
            return float("-inf"), False

        section = cls._section_group(
            item.get("section"),
            item.get("section_name"),
        )
        normalized_query = cls._normalize(query)
        asks_application = any(
            phrase in normalized_query
            for phrase in ("ung dung", "ap dung", "su dung", "vai tro")
        )
        asks_function = any(
            phrase in normalized_query
            for phrase in ("chuc nang", "vai tro", "tac dung")
        )

        # Những mục này không phải bằng chứng cho câu hỏi lý thuyết,
        # trừ khi người dùng đang hỏi đúng về ứng dụng/chức năng.
        if section in {"aliases", "related"}:
            return float("-inf"), False
        if section == "application" and not asks_application:
            return float("-inf"), False
        if section == "function" and not asks_function:
            return float("-inf"), False

        score = 0.0
        section_bonus = {
            "examples": 18.0,
            "structure": 16.0,
            "definition": 12.0,
            "rules": 9.0,
            "common_mistakes": 5.0,
            "function": 4.0,
            "application": 3.0,
            "other": 0.0,
        }
        score += section_bonus.get(section, 0.0)

        item_knowledge_id = item.get("knowledge_id")
        if (
            response_knowledge_id
            and item_knowledge_id
            and str(item_knowledge_id) == str(response_knowledge_id)
        ):
            score += 12.0

        query_tokens = cls._tokens(query)
        text_tokens = cls._tokens(text)
        if query_tokens:
            overlap = len(query_tokens & text_tokens) / len(query_tokens)
            score += overlap * 10.0

        has_answer_notes = False
        if answer_notes:
            has_answer_notes = cls._contains_note_sequence(text, answer_notes)
            if has_answer_notes:
                # Đây là tiêu chí quan trọng nhất với câu hỏi yêu cầu
                # liệt kê nốt: đoạn trích phải chứa đúng chuỗi nốt trả lời.
                score += 100.0
            else:
                # Không cho phép một đoạn chỉ nói về ứng dụng/từ khóa
                # được dùng làm bằng chứng cho câu trả lời về nốt nhạc.
                return float("-inf"), False

        # Ưu tiên đoạn chứa thuật ngữ trọng tâm của câu hỏi.
        item_name = cls._normalize(item.get("name") or "")
        if item_name and item_name in normalized_query:
            score += 5.0

        score += float(item.get("rerank_score") or 0.0) * 2.0
        score += float(item.get("hybrid_score") or 0.0)
        return score, has_answer_notes

    def _select_json_citations(
        self,
        query: str,
        response: dict[str, Any],
        candidates: list[dict[str, Any]],
        ranked_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Chọn đoạn trích JSON có nội dung hỗ trợ trực tiếp câu trả lời.

        Dùng toàn bộ candidate của Hybrid Search, không chỉ top 5 sau
        reranking. Điểm reranking vẫn được giữ làm tín hiệu phụ.
        """
        answer = str(response.get("answer") or "")
        response_knowledge_id = response.get("knowledge_id")
        answer_notes = self._extract_answer_notes(answer)

        # Hợp nhất candidate và ranked result theo chunk_id để vừa có
        # phạm vi tìm kiếm rộng, vừa giữ điểm reranking nếu có.
        merged: dict[str, dict[str, Any]] = {}
        for item in candidates:
            if not isinstance(item, dict):
                continue
            key = str(
                item.get("chunk_id")
                or f"{item.get('knowledge_id', '')}|{item.get('section', '')}|{item.get('text', '')[:100]}"
            )
            merged[key] = dict(item)

        for item in ranked_results:
            if not isinstance(item, dict):
                continue
            key = str(
                item.get("chunk_id")
                or f"{item.get('knowledge_id', '')}|{item.get('section', '')}|{item.get('text', '')[:100]}"
            )
            merged.setdefault(key, {}).update(item)

        scored: list[tuple[float, dict[str, Any], bool]] = []
        for item in merged.values():
            score, has_answer_notes = self._citation_score(
                query=query,
                answer=answer,
                item=item,
                response_knowledge_id=response_knowledge_id,
                answer_notes=answer_notes,
            )
            if score != float("-inf"):
                scored.append((score, item, has_answer_notes))

        scored.sort(key=lambda value: value[0], reverse=True)

        citations: list[dict[str, Any]] = []
        seen_text: set[str] = set()

        for score, item, has_answer_notes in scored:
            text = str(item.get("text") or item.get("content") or "").strip()
            text_key = self._normalize(text)
            if not text_key or text_key in seen_text:
                continue

            # Khi câu trả lời có liệt kê nốt, chỉ lấy đoạn có chứa
            # chính chuỗi nốt đó. Không hạ chuẩn bằng fallback từ khóa.
            if answer_notes and not has_answer_notes:
                continue

            knowledge_id = item.get("knowledge_id")
            unit = self.response_generator.knowledge_map.get(knowledge_id, {})
            if not isinstance(unit, dict):
                unit = {}

            name = (
                item.get("name")
                or item.get("knowledge_name")
                or unit.get("name")
                or "Kiến thức nhạc lý"
            )
            category_name = (
                item.get("category_name")
                or item.get("category")
                or unit.get("category_name")
                or "Nhạc lý cơ bản"
            )
            section = item.get("section") or "content"
            section_name = (
                item.get("section_name")
                or item.get("section_label")
                or section
            )
            source_file = (
                item.get("source_file")
                or item.get("_source_file")
                or unit.get("_source_file")
                or "Không xác định"
            )

            citations.append({
                "chunk_id": item.get("chunk_id"),
                "knowledge_id": knowledge_id,
                "name": str(name),
                "category_name": str(category_name),
                "section": str(section),
                "section_name": str(section_name),
                "source_file": str(source_file),
                "text": text,
                "relevance_score": round(score, 4),
                "contains_answer_notes": has_answer_notes,
            })
            seen_text.add(text_key)

            if len(citations) >= MAX_JSON_CITATIONS:
                break

        return citations

    # ========================================================
    # 2. PROCESS USER QUESTION
    # ========================================================

    def process_question(
        self,
        query: str,
        include_citations: bool = False,
    ) -> dict[str, Any]:
        """Trả lời câu hỏi từ JSON và tùy chọn đính kèm trích dẫn JSON."""
        if not isinstance(query, str) or not query.strip():
            raise ChatbotError("Câu hỏi không được để trống.")

        query = query.strip()

        # Kiểm tra phạm vi trước khi truy xuất để không tìm kiếm câu hỏi lạc đề.
        if not is_music_related_query(
            query,
            self.response_generator.domain_phrases,
        ):
            response = self.response_generator.generate(
                query=query,
                ranked_results=[],
                citations=[],
            )
            response["retrieval_info"] = {
                "total_candidates": 0,
                "total_ranked_results": 0,
                "total_citations": 0,
                "citation_source": "JSON",
                "citations_enabled": bool(include_citations),
            }
            return response

        # Bước 1: Hybrid Retrieval trên kho JSON.
        candidates = self.reranker.retrieve_candidates(query) or []

        if not candidates:
            response = self.response_generator.generate(
                query=query,
                ranked_results=[],
                citations=[],
            )
            response["retrieval_info"] = {
                "total_candidates": 0,
                "total_ranked_results": 0,
                "total_citations": 0,
                "citation_source": "JSON",
                "citations_enabled": bool(include_citations),
            }
            return response

        # Bước 2: Reranking; giữ nguyên top_k hiện tại cho ResponseGenerator.
        ranked_results = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=DEFAULT_TOP_K,
        ) or []

        # Bước 3: Sinh câu trả lời từ các kết quả JSON đã xếp hạng.
        response = self.response_generator.generate(
            query=query,
            ranked_results=ranked_results,
            citations=[],
        )

        # Bước 4: Trích dẫn JSON được chọn SAU khi đã có câu trả lời.
        # Nhờ vậy câu hỏi liệt kê nốt có thể yêu cầu nguồn chứa đúng chuỗi nốt.
        citations: list[dict[str, Any]] = []
        if include_citations and ranked_results:
            citations = self._select_json_citations(
                query=query,
                response=response,
                candidates=candidates,
                ranked_results=ranked_results,
            )

        response["citations"] = citations
        response["retrieval_info"] = {
            "total_candidates": len(candidates),
            "total_ranked_results": len(ranked_results),
            "knowledge_ids": list(dict.fromkeys(
                str(item.get("knowledge_id"))
                for item in ranked_results
                if item.get("knowledge_id") is not None
            )),
            "total_citations": len(citations),
            "citation_source": "JSON",
            "citations_enabled": bool(include_citations),
        }

        return response

    # ========================================================
    # 3. DISPLAY HELPERS (CLI)
    # ========================================================

    @staticmethod
    def display_citations(citations: list[dict[str, Any]]) -> None:
        """In các đoạn JSON đã được chọn làm nguồn trích dẫn."""
        if not citations:
            print("\nChưa tìm thấy đoạn JSON hỗ trợ trực tiếp cho câu trả lời.")
            return

        print("\n" + "-" * 60)
        print("NGUỒN KIẾN THỨC JSON")
        print("-" * 60)

        for index, citation in enumerate(citations, start=1):
            print(f"\n[{index}] {citation.get('name', 'Kiến thức nhạc lý')}")
            print(
                "Chủ đề:", citation.get("category_name", "Nhạc lý cơ bản"),
                "| Phần:", citation.get("section_name", "Nội dung"),
            )
            print("Tệp:", citation.get("source_file", "Không xác định"))
            print("Nội dung:")
            print(citation.get("text", ""))

    def chat(
        self,
        query: str,
        include_citations: bool = False,
    ) -> dict[str, Any]:
        """Gọi chatbot và in câu trả lời ra terminal."""
        print("\nNgười dùng:", query)
        response = self.process_question(
            query=query,
            include_citations=include_citations,
        )

        print("\nMELody AI:")
        print(response.get("answer", ""))

        if response.get("knowledge_name"):
            print("\nNguồn kiến thức:", response["knowledge_name"])

        if include_citations:
            self.display_citations(response.get("citations", []))

        return response

    def run(self) -> None:
        """Chạy chatbot trên giao diện dòng lệnh."""
        print("\n" + "=" * 60)
        print("MELody AI - CHATBOT NHẠC LÝ CƠ BẢN")
        print("=" * 60)
        print("Nhập câu hỏi nhạc lý để bắt đầu.")
        print("Nhập 'exit' hoặc 'quit' để thoát.")

        while True:
            try:
                query = input("\nBạn: ").strip()

                if query.lower() in {"exit", "quit"}:
                    print("\nMELody AI: Cảm ơn bạn đã sử dụng!")
                    break

                if not query:
                    print("Vui lòng nhập câu hỏi.")
                    continue

                citation_choice = input(
                    "Trích dẫn nguồn kiến thức JSON? (y/n, mặc định n): "
                ).strip().lower()
                include_citations = citation_choice in {
                    "y", "yes", "c", "co", "có"
                }
                self.chat(query, include_citations=include_citations)

            except KeyboardInterrupt:
                print("\n\nĐã dừng MELody AI.")
                break
            except (
                ChatbotError,
                RetrievalError,
                RerankerError,
                ResponseGeneratorError,
            ) as error:
                print("\nLỗi:", error)
            except Exception as error:
                print(
                    "\nLỗi không xác định:",
                    type(error).__name__,
                    error,
                )


def main() -> None:
    try:
        chatbot = MelodyChatbot()
        chatbot.run()
    except ChatbotError as error:
        print("\nKHÔNG THỂ KHỞI ĐỘNG MELody AI:")
        print(error)
    except KeyboardInterrupt:
        print("\nĐã hủy khởi động chatbot.")


if __name__ == "__main__":
    main()
