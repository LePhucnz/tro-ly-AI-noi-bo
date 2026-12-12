"""
services/revenue_dataset_store.py
Kho lưu trữ dataset doanh thu theo từng phiên hội thoại (session_id).
Đảm bảo thread-safety, giới hạn số lượng dataset/phiên để tránh phình RAM,
và tự động dọn dẹp khi người dùng xóa phiên hoặc gỡ tệp.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd

from core.analytics_schemas import DatasetProfile


@dataclass
class StoredDataset:
    """Bản ghi lưu trữ DataFrame đã làm sạch cùng hồ sơ DatasetProfile."""
    profile: DatasetProfile
    dataframe: pd.DataFrame
    created_at: float = field(default_factory=time.time)


class SessionDatasetStore:
    """
    Quản lý các tệp dữ liệu doanh thu đính kèm theo session_id trong RAM.
    - Mỗi phiên lưu tối đa `max_datasets_per_session` dataset (mặc định 3) để kiểm soát bộ nhớ.
    - Toàn bộ thao tác đều được bảo vệ bằng threading.Lock.
    """

    def __init__(self, max_datasets_per_session: int = 3) -> None:
        self._max_per_session = max(1, max_datasets_per_session)
        self._storage: Dict[str, Dict[str, StoredDataset]] = {}
        self._order: Dict[str, List[str]] = {}
        self._lock = threading.Lock()

    def save_dataset(self, session_id: str, profile: DatasetProfile, dataframe: pd.DataFrame) -> StoredDataset:
        """Lưu dataset mới vào phiên; tự động loại bỏ dataset cũ nhất nếu vượt giới hạn."""
        record = StoredDataset(profile=profile, dataframe=dataframe)
        with self._lock:
            session_map = self._storage.setdefault(session_id, {})
            order_list = self._order.setdefault(session_id, [])

            ds_id = profile.dataset_id
            if ds_id in order_list:
                order_list.remove(ds_id)
            order_list.append(ds_id)
            session_map[ds_id] = record

            while len(order_list) > self._max_per_session:
                oldest_id = order_list.pop(0)
                session_map.pop(oldest_id, None)

        return record

    def get_dataset(self, session_id: str, dataset_id: Optional[str] = None) -> Optional[StoredDataset]:
        """
        Lấy dataset theo `dataset_id`.
        Nếu `dataset_id` là None, trả về dataset mới nhất đang gắn trong phiên (nếu có).
        """
        with self._lock:
            session_map = self._storage.get(session_id)
            if not session_map:
                return None
            if dataset_id:
                return session_map.get(dataset_id)
            order_list = self._order.get(session_id, [])
            if not order_list:
                return None
            return session_map.get(order_list[-1])

    def list_session_datasets(self, session_id: str) -> List[DatasetProfile]:
        """Liệt kê danh sách DatasetProfile đang gắn trong một phiên (mới nhất đứng cuối)."""
        with self._lock:
            session_map = self._storage.get(session_id, {})
            order_list = self._order.get(session_id, [])
            return [session_map[ds_id].profile for ds_id in order_list if ds_id in session_map]

    def delete_dataset(self, session_id: str, dataset_id: str) -> bool:
        """Xóa một dataset cụ thể khỏi phiên."""
        with self._lock:
            session_map = self._storage.get(session_id)
            if not session_map or dataset_id not in session_map:
                return False
            del session_map[dataset_id]
            order_list = self._order.get(session_id, [])
            if dataset_id in order_list:
                order_list.remove(dataset_id)
            if not session_map:
                self._storage.pop(session_id, None)
                self._order.pop(session_id, None)
            return True

    def clear_session_datasets(self, session_id: str) -> int:
        """Xóa toàn bộ dataset thuộc một phiên. Trả về số dataset đã xóa."""
        with self._lock:
            session_map = self._storage.pop(session_id, None)
            self._order.pop(session_id, None)
            return len(session_map) if session_map else 0


_dataset_store_instance: Optional[SessionDatasetStore] = None


def get_dataset_store() -> SessionDatasetStore:
    """Singleton accessor cho SessionDatasetStore."""
    global _dataset_store_instance
    if _dataset_store_instance is None:
        _dataset_store_instance = SessionDatasetStore()
    return _dataset_store_instance
