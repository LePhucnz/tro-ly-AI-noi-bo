import React, { useEffect, useState } from 'react';
import { AlertCircle, Loader2, Video } from 'lucide-react';
import { joinInterviewRoom } from '../services/api';
import type { JoinRoomTokenResponse } from '../types/api';
import { InterviewRoom } from './InterviewRoom';

interface CandidateJoinPageProps {
  roomId: string;
}

/**
 * Trang tham gia phòng họp cô lập dành riêng cho Ứng viên bên ngoài (/join/{roomId}?token=...).
 * Không hiển thị Sidebar hay bất kỳ chức năng RAG / Lương / Sàng lọc CV nội bộ nào.
 */
export const CandidateJoinPage: React.FC<CandidateJoinPageProps> = ({ roomId }) => {
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [joinInfo, setJoinInfo] = useState<JoinRoomTokenResponse | null>(null);
  const [token, setToken] = useState('');

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const urlToken = (params.get('token') || '').trim();
    setToken(urlToken);

    if (!urlToken) {
      setErrorMsg('Thiếu mã truy cập phòng họp (?token=...). Vui lòng kiểm tra lại đường dẫn được HR cung cấp.');
      setLoading(false);
      return;
    }

    let cancelled = false;
    async function loadRoom() {
      const res = await joinInterviewRoom(roomId, urlToken);
      if (cancelled) return;
      if (!res.ok || !res.data) {
        setErrorMsg(res.error || 'Liên kết phỏng vấn không hợp lệ hoặc phòng đã bị xóa.');
      } else {
        setJoinInfo(res.data);
      }
      setLoading(false);
    }

    void loadRoom();
    return () => {
      cancelled = true;
    };
  }, [roomId]);

  if (loading) {
    return (
      <div className="min-h-screen bg-[#202124] text-white flex flex-col items-center justify-center gap-3">
        <Loader2 className="w-8 h-8 animate-spin text-blue-400" />
        <p className="text-sm text-gray-300">Đang xác thực phòng phỏng vấn...</p>
      </div>
    );
  }

  if (errorMsg || !joinInfo) {
    return (
      <div className="min-h-screen bg-[#202124] text-white flex items-center justify-center p-4">
        <div className="max-w-md w-full bg-[#292A2D] border border-white/10 rounded-2xl p-6 text-center space-y-3">
          <div className="w-12 h-12 rounded-full bg-red-500/20 text-red-400 flex items-center justify-center mx-auto">
            <AlertCircle className="w-6 h-6" />
          </div>
          <h1 className="text-lg font-semibold flex items-center justify-center gap-2">
            <Video className="w-5 h-5 text-blue-300" />
            <span>Không thể tham gia phòng họp</span>
          </h1>
          <p className="text-sm text-gray-300">{errorMsg}</p>
        </div>
      </div>
    );
  }

  return <InterviewRoom roomId={roomId} token={token} joinInfo={joinInfo} />;
};
