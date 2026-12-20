"""
tests_rag/test_auth_and_isolation.py
Bộ kiểm thử toàn diện cho chức năng Đăng ký / Đăng nhập & Cô lập Dữ liệu theo từng Người dùng:
1. Đăng ký, trùng username/email (409), đăng nhập bằng username & email, sai mật khẩu (401).
2. `/auth/me`, đổi mật khẩu và đăng xuất vô hiệu hóa token cũ (401).
3. Cô lập lịch sử chat giữa User A và User B (kể cả trùng `session_id`), tự tạo title & lưu bền vững SQLite.
4. Cô lập cơ sở tri thức ChromaDB giữa User A và User B (nạp khác file, nạp cùng file trùng SHA-256,
   truy vấn RAG không rò rỉ chéo, reset kho B không ảnh hưởng kho A).
5. Cô lập Analytics Dataset theo người dùng.
6. Kiểm thử bật `AUTH_REQUIRED=True` chặn 401 các API khi thiếu token.
7. Kiểm thử link công khai `/api/v1/interview/rooms/{room_id}/join?token=...` không yêu cầu Bearer auth.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from core.config import get_settings
from rag.vector_store import clear_user_vector_store_cache, get_vector_store_manager
from server import app
from services.auth_service import AuthService, reset_auth_service
from services.memory import MemoryManager, reset_memory_manager


@pytest.fixture
def isolated_env(tmp_path: Path):
    """Dùng SQLite tạm cho Auth & Memory và dọn sạch Chroma user collections sau mỗi test."""
    db_file = tmp_path / "test_app_users.db"
    auth_svc = AuthService(db_path=str(db_file), secret_key="unit-test-secret-key", token_expire_hours=1)
    mem_mgr = MemoryManager(db_path=str(db_file), max_history_messages=30)

    old_auth = None
    old_mem = None
    try:
        from services import auth_service as auth_mod
        from services import memory as mem_mod

        old_auth = auth_mod._auth_service_instance
        old_mem = mem_mod._memory_manager_instance
        reset_auth_service(auth_svc)
        reset_memory_manager(mem_mgr)

        created_user_ids: list[str] = []
        yield TestClient(app), auth_svc, mem_mgr, db_file, created_user_ids
    finally:
        # Xóa sạch collection ChromaDB tạm của các user test
        for uid in created_user_ids:
            try:
                vstore = get_vector_store_manager(user_id=uid)
                if vstore._client is not None:
                    try:
                        vstore._client.delete_collection(vstore.collection_name)
                    except Exception:
                        pass
                clear_user_vector_store_cache(uid)
            except Exception:
                pass
        # Dọn cache ingestion pipeline tạm
        try:
            from api import ingest_routes

            for uid in created_user_ids:
                ingest_routes._ingestion_pipelines.pop(uid, None)
        except Exception:
            pass
        reset_auth_service(old_auth)
        reset_memory_manager(old_mem)


def _register(client: TestClient, username: str, password: str, full_name: str, email: str | None = None, department: str | None = None):
    payload = {
        "username": username,
        "password": password,
        "full_name": full_name,
    }
    if email:
        payload["email"] = email
    if department:
        payload["department"] = department
    return client.post("/api/v1/auth/register", json=payload)


class TestAuthFlows:
    """Kiểm thử luồng đăng ký, đăng nhập, đổi mật khẩu và thu hồi token."""

    def test_register_login_me_change_password_and_logout(self, isolated_env):
        client, _, _, _, created_uids = isolated_env

        # 1. Đăng ký thành công
        reg_resp = _register(
            client,
            username="alice.nguyen",
            password="Password123",
            full_name="Nguyễn Alice",
            email="Alice@Company.com",
            department="Kế toán",
        )
        assert reg_resp.status_code == 201
        data = reg_resp.json()
        token1 = data["access_token"]
        user_id = data["user"]["user_id"]
        created_uids.append(user_id)
        assert data["user"]["username"] == "alice.nguyen"
        assert data["user"]["email"] == "alice@company.com"
        assert "password_hash" not in data["user"]

        # 2. Trùng username (không phân biệt hoa/thường) -> 409
        dup_u = _register(client, "ALICE.NGUYEN", "Password123", "Dup User")
        assert dup_u.status_code == 409

        # 3. Trùng email -> 409
        dup_e = _register(client, "other_user", "Password123", "Dup Email", email="alice@company.com")
        assert dup_e.status_code == 409

        # 4. Đăng nhập bằng email
        login_email = client.post(
            "/api/v1/auth/login",
            json={"username": "ALICE@company.com", "password": "Password123"},
        )
        assert login_email.status_code == 200
        assert login_email.json()["user"]["user_id"] == user_id

        # 5. Sai mật khẩu -> 401
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"username": "alice.nguyen", "password": "WrongPassword"},
        )
        assert bad_pw.status_code == 401

        # 6. /auth/me thiếu token & token giả -> 401; token hợp lệ -> 200
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer fake.token.here"}).status_code == 401
        me_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token1}"})
        assert me_resp.status_code == 200
        assert me_resp.json()["department"] == "Kế toán"

        # 7. Đổi mật khẩu -> token1 bị thu hồi (401), token2 dùng được (200)
        chg_resp = client.post(
            "/api/v1/auth/change-password",
            headers={"Authorization": f"Bearer {token1}"},
            json={"current_password": "Password123", "new_password": "NewPassword456"},
        )
        assert chg_resp.status_code == 200
        token2 = chg_resp.json()["access_token"]
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token1}"}).status_code == 401
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 200

        # 8. Đăng xuất -> token2 bị thu hồi ngay lập tức
        logout_resp = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token2}"})
        assert logout_resp.status_code == 200
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 401


class TestMemoryAndPersistenceIsolation:
    """Kiểm thử cô lập lịch sử chat và lưu bền vững SQLite."""

    def test_sqlite_memory_persists_across_restarts_and_isolates_owners(self, tmp_path: Path):
        db_file = tmp_path / "persist_mem.db"
        m1 = MemoryManager(db_path=str(db_file), max_history_messages=10)
        m1.add_user_message("shared-sid", "Câu hỏi bí mật của Alice", owner_id="user-a")
        m1.add_assistant_message("shared-sid", "Trả lời riêng cho Alice", owner_id="user-a")
        m1.add_user_message("shared-sid", "Câu hỏi bí mật của Bob", owner_id="user-b")

        # Giả lập restart server bằng instance MemoryManager mới trỏ cùng file SQLite
        m2 = MemoryManager(db_path=str(db_file), max_history_messages=10)
        hist_a = m2.get_history("shared-sid", owner_id="user-a")
        hist_b = m2.get_history("shared-sid", owner_id="user-b")

        assert len(hist_a) == 2
        assert hist_a[0].content == "Câu hỏi bí mật của Alice"
        assert len(hist_b) == 1
        assert hist_b[0].content == "Câu hỏi bí mật của Bob"

        # Kiểm tra tự tạo title & đổi tên
        summaries_a = m2.list_sessions_summary(owner_id="user-a")
        assert len(summaries_a) == 1
        assert summaries_a[0]["title"] == "Câu hỏi bí mật của Alice"
        assert m2.rename_session("shared-sid", "Chủ đề Kế toán", owner_id="user-a") is True
        assert m2.list_sessions_summary(owner_id="user-a")[0]["title"] == "Chủ đề Kế toán"

        # Xóa phiên của Alice không ảnh hưởng Bob
        assert m2.clear_session("shared-sid", owner_id="user-a") is True
        assert m2.get_history("shared-sid", owner_id="user-a") == []
        assert len(m2.get_history("shared-sid", owner_id="user-b")) == 1


class TestPerUserKnowledgeAndDatasetIsolation:
    """Kiểm thử cô lập ChromaDB, HashRegistry, Chat RAG và Analytics Dataset giữa 2 tài khoản."""

    def test_knowledge_base_chat_and_analytics_are_strictly_isolated(self, isolated_env):
        client, _, _, _, created_uids = isolated_env

        r_a = _register(client, "user_alpha", "Pass1234", "User Alpha")
        r_b = _register(client, "user_beta", "Pass1234", "User Beta")
        assert r_a.status_code == 201 and r_b.status_code == 201

        tok_a = r_a.json()["access_token"]
        tok_b = r_b.json()["access_token"]
        created_uids.extend([r_a.json()["user"]["user_id"], r_b.json()["user"]["user_id"]])

        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # 1. User A nạp doc_alpha.txt, User B nạp doc_beta.txt
        up_a = client.post(
            "/api/v1/documents/upload",
            headers=hdr_a,
            files={"file": ("doc_alpha.txt", "Chính sách thưởng riêng của Alpha là mã ALPHA-999.".encode("utf-8"), "text/plain")},
        )
        up_b = client.post(
            "/api/v1/documents/upload",
            headers=hdr_b,
            files={"file": ("doc_beta.txt", "Quy định nội bộ riêng của Beta là mã BETA-777.".encode("utf-8"), "text/plain")},
        )
        assert up_a.status_code == 200 and up_a.json()["new_chunks_added"] >= 1
        assert up_b.status_code == 200 and up_b.json()["new_chunks_added"] >= 1

        # 2. Thống kê & danh sách file mỗi người chỉ thấy kho riêng của mình
        chunks_a = client.get("/api/v1/documents/chunks", headers=hdr_a).json()
        chunks_b = client.get("/api/v1/documents/chunks", headers=hdr_b).json()
        files_a = [f["file_name"] for f in chunks_a["files"]]
        files_b = [f["file_name"] for f in chunks_b["files"]]
        assert files_a == ["doc_alpha.txt"]
        assert files_b == ["doc_beta.txt"]

        # 3. Cả 2 cùng nạp 1 file nội dung giống hệt nhau (cùng SHA-256) -> cả 2 đều nạp thành công
        shared_content = "Tài liệu quy trình chung mã SHARED-555 được cả hai người tự tải lên.".encode("utf-8")
        dup_a = client.post(
            "/api/v1/documents/upload",
            headers=hdr_a,
            files={"file": ("shared.txt", shared_content, "text/plain")},
        )
        dup_b = client.post(
            "/api/v1/documents/upload",
            headers=hdr_b,
            files={"file": ("shared.txt", shared_content, "text/plain")},
        )
        assert dup_a.status_code == 200 and dup_a.json()["new_chunks_added"] >= 1
        assert dup_b.status_code == 200 and dup_b.json()["new_chunks_added"] >= 1

        # 4. Truy vấn chat cùng session_id="common-session": không rò rỉ dữ liệu chéo
        chat_a = client.post(
            "/api/v1/chat",
            headers=hdr_a,
            json={"session_id": "common-session", "query": "Chính sách thưởng ALPHA-999?", "strategy": "similarity", "k": 3},
        )
        assert chat_a.status_code == 200
        sources_a = {c["source"] for c in chat_a.json()["citations"]}
        assert "doc_beta.txt" not in str(sources_a)

        hist_a = client.get("/api/v1/sessions/common-session/history", headers=hdr_a).json()
        hist_b = client.get("/api/v1/sessions/common-session/history", headers=hdr_b).json()
        assert hist_a["total_messages"] == 2
        assert hist_b["total_messages"] == 0

        # 5. User B reset kho tri thức -> kho của User A vẫn còn nguyên vẹn
        reset_b = client.post("/api/v1/documents/reset", headers=hdr_b)
        assert reset_b.status_code == 200 and reset_b.json()["remaining_chunks"] == 0
        stats_a_after = client.get("/api/v1/documents/stats", headers=hdr_a).json()
        assert stats_a_after["total_chunks_count"] >= 2

        # 6. Cô lập Analytics dataset giữa User A và User B
        csv_bytes = "Ngay,San pham,Doanh thu\n2025-01-01,SP1,1000000\n".encode("utf-8")
        up_ds = client.post(
            "/api/v1/analytics/upload",
            headers=hdr_a,
            data={"session_id": "ds-session-1"},
            files={"file": ("dt.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert up_ds.status_code == 200
        assert up_ds.json()["session_id"] == "ds-session-1"
        assert len(client.get("/api/v1/analytics/datasets/ds-session-1", headers=hdr_a).json()) == 1
        assert client.get("/api/v1/analytics/datasets/ds-session-1", headers=hdr_b).json() == []

    def test_auth_required_flag_enforces_401_and_public_join_still_works(self, isolated_env):
        client, _, _, _, _ = isolated_env
        settings = get_settings()

        with patch.object(settings, "AUTH_REQUIRED", True):
            assert client.get("/api/v1/sessions").status_code == 401
            assert client.get("/api/v1/documents/stats").status_code == 401
            assert (
                client.post(
                    "/api/v1/chat",
                    json={"session_id": "s1", "query": "hello", "strategy": "similarity"},
                ).status_code
                == 401
            )

            # Link mời ứng viên (/join) không dùng Bearer auth của user (nếu sai room trả 404 chứ không phải 401)
            join_resp = client.get("/api/v1/interview/rooms/nonexistent-room/join?token=abc")
            assert join_resp.status_code == 404
