
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from modules.config import (
    MUSIC_KNOWLEDGE_DIR,
    SUPPORTED_KNOWLEDGE_FORMATS,
    DOCUMENT_ENCODING,
)


class KnowledgeLoaderError(Exception):
    """Lỗi trong quá trình nạp hoặc kiểm tra kho kiến thức."""


# Các trường bắt buộc của mỗi file danh mục
REQUIRED_CATEGORY_FIELDS = [
    "category_id",
    "category_name",
    "knowledge_units",
]

# Các trường bắt buộc của mỗi đơn vị kiến thức
REQUIRED_UNIT_FIELDS = [
    "id",
    "name",
    "definition",
]


def get_knowledge_files() -> list[Path]:
    """
    Lấy danh sách file JSON trong thư mục kho kiến thức.
    """

    knowledge_dir = Path(MUSIC_KNOWLEDGE_DIR)

    if not knowledge_dir.exists():
        raise KnowledgeLoaderError(
            f"Không tìm thấy thư mục kiến thức: {knowledge_dir}"
        )

    if not knowledge_dir.is_dir():
        raise KnowledgeLoaderError(
            f"Đường dẫn kho kiến thức không phải thư mục: {knowledge_dir}"
        )

    extensions = {
        ext.lower()
        for ext in SUPPORTED_KNOWLEDGE_FORMATS
    }

    files = sorted(
        path
        for path in knowledge_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not files:
        raise KnowledgeLoaderError(
            f"Không tìm thấy file kiến thức trong: {knowledge_dir}"
        )

    return files


def read_json_file(file_path: Path) -> dict[str, Any]:
    """
    Đọc và giải mã một file JSON.
    """

    try:
        with file_path.open(
            "r",
            encoding=DOCUMENT_ENCODING
        ) as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise KnowledgeLoaderError(
            f"File JSON không hợp lệ: {file_path.name}\n"
            f"Dòng: {error.lineno}, cột: {error.colno}\n"
            f"Nguyên nhân: {error.msg}"
        ) from error

    except OSError as error:
        raise KnowledgeLoaderError(
            f"Không thể đọc file {file_path.name}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise KnowledgeLoaderError(
            f"Nội dung gốc của {file_path.name} phải là một JSON object."
        )

    return data


def validate_category(
    data: dict[str, Any],
    file_name: str
) -> None:
    """
    Kiểm tra cấu trúc và thông tin của một danh mục kiến thức.
    """

    for field in REQUIRED_CATEGORY_FIELDS:
        if field not in data:
            raise KnowledgeLoaderError(
                f"{file_name} thiếu trường bắt buộc: {field}"
            )

    if not isinstance(data["category_id"], str) or not data["category_id"].strip():
        raise KnowledgeLoaderError(
            f"{file_name}: category_id không hợp lệ."
        )

    if not isinstance(data["category_name"], str) or not data["category_name"].strip():
        raise KnowledgeLoaderError(
            f"{file_name}: category_name không hợp lệ."
        )

    if not isinstance(data["knowledge_units"], list):
        raise KnowledgeLoaderError(
            f"{file_name}: knowledge_units phải là một danh sách."
        )


def validate_knowledge_unit(
    unit: dict[str, Any],
    file_name: str,
    index: int
) -> None:
    """
    Kiểm tra các trường bắt buộc của một đơn vị kiến thức.
    """

    if not isinstance(unit, dict):
        raise KnowledgeLoaderError(
            f"{file_name}: đơn vị kiến thức thứ {index} không phải object."
        )

    for field in REQUIRED_UNIT_FIELDS:
        if field not in unit:
            raise KnowledgeLoaderError(
                f"{file_name}: đơn vị thứ {index} thiếu trường {field}."
            )

    for field in REQUIRED_UNIT_FIELDS:
        value = unit[field]

        if not isinstance(value, str) or not value.strip():
            raise KnowledgeLoaderError(
                f"{file_name}: đơn vị thứ {index} có trường "
                f"{field} rỗng hoặc không hợp lệ."
            )


def normalize_knowledge_unit(
    unit: dict[str, Any],
    category: dict[str, Any],
    file_name: str
) -> dict[str, Any]:
    """
    Chuẩn hóa thông tin đơn vị kiến thức.

    Giữ nguyên toàn bộ nội dung gốc và các trường lồng nhau.
    Chỉ bổ sung metadata để xác định danh mục và file nguồn.
    """

    normalized_unit = deepcopy(unit)

    normalized_unit["_category_id"] = category["category_id"]
    normalized_unit["_category_name"] = category["category_name"]
    normalized_unit["_source_file"] = file_name

    return normalized_unit


def load_knowledge() -> dict[str, Any]:
    """
    Nạp toàn bộ kho kiến thức JSON của MELody AI.

    Kết quả gồm:
    - categories: thông tin các danh mục.
    - knowledge_units: danh sách đơn vị kiến thức đã chuẩn hóa.
    - statistics: thống kê dữ liệu.
    """

    files = get_knowledge_files()

    categories = []
    knowledge_units = []

    category_ids = set()
    knowledge_ids = set()

    for file_path in files:
        data = read_json_file(file_path)

        validate_category(data, file_path.name)

        category_id = data["category_id"]

        # Kiểm tra ID danh mục trùng lặp
        if category_id in category_ids:
            raise KnowledgeLoaderError(
                f"ID danh mục bị trùng: {category_id}"
            )

        category_ids.add(category_id)

        units = data["knowledge_units"]

        category_info = {
            "category_id": category_id,
            "category_name": data["category_name"],
            "description": data.get("description", ""),
            "version": data.get("version", ""),
            "language": data.get("language", ""),
            "source_file": file_path.name,
            "knowledge_units_count": len(units),
        }

        categories.append(category_info)

        for index, unit in enumerate(units, start=1):
            validate_knowledge_unit(
                unit,
                file_path.name,
                index
            )

            knowledge_id = unit["id"]

            # Kiểm tra ID kiến thức trùng lặp trên toàn bộ kho
            if knowledge_id in knowledge_ids:
                raise KnowledgeLoaderError(
                    f"ID kiến thức bị trùng: {knowledge_id}"
                )

            knowledge_ids.add(knowledge_id)

            normalized_unit = normalize_knowledge_unit(
                unit,
                category_info,
                file_path.name
            )

            knowledge_units.append(normalized_unit)

    statistics = {
        "total_files": len(files),
        "total_categories": len(categories),
        "total_knowledge_units": len(knowledge_units),
        "total_unique_ids": len(knowledge_ids),
    }

    return {
        "categories": categories,
        "knowledge_units": knowledge_units,
        "statistics": statistics,
    }


def load_knowledge_units() -> list[dict[str, Any]]:
    """
    Trả về danh sách đơn vị kiến thức đã chuẩn hóa.
    """

    data = load_knowledge()
    return data["knowledge_units"]


def print_knowledge_summary(data: dict[str, Any]) -> None:
    """
    In thống kê kho kiến thức.
    """

    statistics = data["statistics"]

    print("\n" + "=" * 60)
    print("KẾT QUẢ NẠP KHO KIẾN THỨC MELody AI")
    print("=" * 60)

    print("Số file JSON:", statistics["total_files"])
    print("Số danh mục:", statistics["total_categories"])
    print("Số đơn vị kiến thức:", statistics["total_knowledge_units"])
    print("Số ID duy nhất:", statistics["total_unique_ids"])

    print("\nCHI TIẾT TỪNG DANH MỤC")
    print("-" * 60)

    for category in data["categories"]:
        print(
            f'{category["category_id"]:<25} '
            f'{category["knowledge_units_count"]:>3} đơn vị'
        )

    print("=" * 60)
    print("NẠP KHO KIẾN THỨC THÀNH CÔNG!")


def main() -> None:
    """
    Chạy thử Module 3 từ dòng lệnh.
    """

    print("Đang nạp kho kiến thức MELody AI...")

    try:
        data = load_knowledge()
        print_knowledge_summary(data)

    except KnowledgeLoaderError as error:
        print("\nLỖI NẠP DỮ LIỆU:")
        print(error)


if __name__ == "__main__":
    main()
