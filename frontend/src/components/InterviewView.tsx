import React, { useCallback, useEffect, useState } from 'react';
import {
  Bot,
  Check,
  Copy,
  ExternalLink,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  UserCheck,
  Users,
  Video,
} from 'lucide-react';
import {
  createInterviewRoom,
  deleteInterviewRoom,
  fetchInterviewConfig,
  fetchInterviewRoomDetail,
  joinInterviewRoom,
  listInterviewRooms,
} from '../services/api';
import type {
  InterviewConfigResponse,
  InterviewInviteDraft,
  InterviewMode,
  InterviewRoomDetail,
  InterviewRoomSummary,
  JoinRoomTokenResponse,
  ScreeningCriteria,
} from '../types/api';
import { InterviewRoom } from './InterviewRoom';

interface InterviewViewProps {
  defaultCriteria: ScreeningCriteria;
  inviteDraft?: InterviewInviteDraft | null;
  onClearInviteDraft?: () => void;
}

export const InterviewView: React.FC<InterviewViewProps> = ({
  defaultCriteria,
  inviteDraft,
  onClearInviteDraft,
}) => {
  const [config, setConfig] = useState<InterviewConfigResponse | null>(null);
  const [rooms, setRooms] = useState<InterviewRoomSummary[]>([]);
  const [loadingRooms, setLoadingRooms] = useState(false);

  const [candidateName, setCandidateName] = useState(inviteDraft?.candidate_name || '');
  const [candidateEmail, setCandidateEmail] = useState(inviteDraft?.candidate_email || '');
  const [mode, setMode] = useState<InterviewMode>('hr_copilot');
  const [jobTitle, setJobTitle] = useState(inviteDraft?.criteria.job_title || defaultCriteria.job_title);
  const [minYears, setMinYears] = useState<number>(
    Number(inviteDraft?.criteria.min_total_experience_years ?? defaultCriteria.min_total_experience_years ?? 2)
  );
  const [requiredSkillsText, setRequiredSkillsText] = useState(
    (inviteDraft?.criteria.required_skills || defaultCriteria.required_skills || []).join(', ')
  );
  const [passingScore, setPassingScore] = useState<number>(
    Number(inviteDraft?.criteria.passing_score ?? defaultCriteria.passing_score ?? 70)
  );
  const [cvSummary, setCvSummary] = useState(inviteDraft?.cv_summary || '');
  const [initialQuestionsText, setInitialQuestionsText] = useState(
    (inviteDraft?.initial_questions || []).join('\n')
  );
  const [creating, setCreating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [createdRoom, setCreatedRoom] = useState<InterviewRoomDetail | null>(null);

  const [activeJoin, setActiveJoin] = useState<{
    roomId: string;
    token: string;
    joinInfo: JoinRoomTokenResponse;
  } | null>(null);

  useEffect(() => {
    if (!inviteDraft) return;
    setCandidateName(inviteDraft.candidate_name || '');
    setCandidateEmail(inviteDraft.candidate_email || '');
    setJobTitle(inviteDraft.criteria.job_title || defaultCriteria.job_title);
    setMinYears(Number(inviteDraft.criteria.min_total_experience_years ?? 2));
    setRequiredSkillsText((inviteDraft.criteria.required_skills || []).join(', '));
    setPassingScore(Number(inviteDraft.criteria.passing_score ?? 70));
    setCvSummary(inviteDraft.cv_summary || '');
    setInitialQuestionsText((inviteDraft.initial_questions || []).join('\n'));
  }, [inviteDraft, defaultCriteria.job_title]);

  const refreshData = useCallback(async () => {
    setLoadingRooms(true);
    const [cfg, listRes] = await Promise.all([fetchInterviewConfig(), listInterviewRooms()]);
    if (cfg) setConfig(cfg);
    if (listRes.ok && listRes.data) {
      setRooms(listRes.data);
    } else if (listRes.error) {
      setErrorMsg(listRes.error);
    }
    setLoadingRooms(false);
  }, []);

  useEffect(() => {
    void refreshData();
  }, [refreshData]);

  const buildPublicInviteUrl = (joinPath: string) => {
    const base = (config?.public_base_url || window.location.origin).replace(/\/$/, '');
    return `${base}${joinPath}`;
  };

  const handleCopyInvite = async (roomId: string, joinPath: string) => {
    const fullUrl = buildPublicInviteUrl(joinPath);
    try {
      await navigator.clipboard.writeText(fullUrl);
      setCopiedId(roomId);
      window.setTimeout(() => setCopiedId(null), 2000);
    } catch {
      window.prompt('Sao chép đường dẫn mời ứng viên:', fullUrl);
    }
  };

  const handleCreateRoom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!candidateName.trim() || !jobTitle.trim()) {
      setErrorMsg('Vui lòng nhập đầy đủ Tên ứng viên và Vị trí tuyển dụng.');
      return;
    }
    setErrorMsg(null);
    setCreating(true);

    const requiredSkills = requiredSkillsText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const initialQuestions = initialQuestionsText
      .split('\n')
      .map((q) => q.trim())
      .filter(Boolean);

    const res = await createInterviewRoom({
      candidate_name: candidateName.trim(),
      candidate_email: candidateEmail.trim() || undefined,
      mode,
      criteria: {
        job_title: jobTitle.trim(),
        min_total_experience_years: minYears,
        required_skills: requiredSkills,
        preferred_skills: defaultCriteria.preferred_skills || [],
        passing_score: passingScore,
      },
      cv_summary: cvSummary.trim() || undefined,
      initial_questions: initialQuestions,
    });

    setCreating(false);
    if (!res.ok || !res.data) {
      setErrorMsg(res.error || 'Không thể tạo phòng phỏng vấn.');
      return;
    }

    setCreatedRoom(res.data);
    onClearInviteDraft?.();
    await refreshData();
  };

  const handleEnterAsHr = async (roomId: string, explicitHrToken?: string) => {
    setErrorMsg(null);
    let hrToken = explicitHrToken;
    if (!hrToken) {
      const detailRes = await fetchInterviewRoomDetail(roomId);
      if (!detailRes.ok || !detailRes.data) {
        setErrorMsg(detailRes.error || 'Không thể lấy thông tin phòng phỏng vấn.');
        return;
      }
      hrToken = detailRes.data.hr_token;
    }
    const joinRes = await joinInterviewRoom(roomId, hrToken);
    if (!joinRes.ok || !joinRes.data) {
      setErrorMsg(joinRes.error || 'Không thể vào phòng phỏng vấn.');
      return;
    }
    setActiveJoin({ roomId, token: hrToken, joinInfo: joinRes.data });
  };

  const handleDeleteRoom = async (roomId: string) => {
    const res = await deleteInterviewRoom(roomId);
    if (res.ok) {
      if (createdRoom?.room_id === roomId) setCreatedRoom(null);
      await refreshData();
    } else if (res.error) {
      setErrorMsg(res.error);
    }
  };

  if (activeJoin) {
    return (
      <InterviewRoom
        roomId={activeJoin.roomId}
        token={activeJoin.token}
        joinInfo={activeJoin.joinInfo}
        onExit={() => {
          setActiveJoin(null);
          void refreshData();
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-[#F8FAFD] text-[#1F1F1F] p-5 md:p-8">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold text-[#1F1F1F] flex items-center gap-2.5">
              <Video className="w-6 h-6 text-[#1A73E8]" />
              <span>Phỏng vấn Trực tiếp cùng AI (LiveKit & Live Copilot)</span>
            </h1>
            <p className="text-sm text-[#5F6368] mt-1">
              Tạo phòng họp kiểu Google Meet cho 2 chế độ: AI trực tiếp hỏi ứng viên hoặc HR hỏi kèm AI chấm điểm thời gian thực.
            </p>
          </div>
          {config && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span
                className={`px-3 py-1 rounded-full border font-medium ${
                  config.livekit_configured
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    : 'bg-amber-50 text-amber-800 border-amber-200'
                }`}
              >
                LiveKit Video: {config.livekit_configured ? 'Đã kết nối' : 'Chế độ cục bộ / WebSocket'}
              </span>
              <span className="px-3 py-1 rounded-full bg-white border border-gray-200 text-gray-700">
                TTS: {config.tts_provider} • STT: {config.deepgram_configured ? 'Deepgram + Browser' : 'Browser'}
              </span>
            </div>
          )}
        </div>

        {errorMsg && (
          <div className="rounded-xl bg-red-50 border border-red-200 px-4 py-3 text-sm text-red-700">
            {errorMsg}
          </div>
        )}

        {createdRoom && (
          <div className="rounded-2xl bg-blue-50 border border-blue-200 p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="text-sm font-semibold text-blue-950">
                Đã tạo phòng phỏng vấn cho {createdRoom.candidate_name} ({createdRoom.room_id})
              </div>
              <div className="text-xs text-blue-800 break-all">
                Link gửi ứng viên: {buildPublicInviteUrl(createdRoom.candidate_join_path)}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void handleCopyInvite(createdRoom.room_id, createdRoom.candidate_join_path)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white border border-blue-300 text-blue-800 text-xs font-medium hover:bg-blue-100"
              >
                {copiedId === createdRoom.room_id ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copiedId === createdRoom.room_id ? 'Đã chép link' : 'Chép link Ứng viên'}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleEnterAsHr(createdRoom.room_id, createdRoom.hr_token)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] text-white text-xs font-medium"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>Vào phòng với vai trò HR</span>
              </button>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Form tạo phòng */}
          <form
            onSubmit={handleCreateRoom}
            className="lg:col-span-5 bg-white border border-gray-200 rounded-2xl p-5 shadow-sm space-y-4"
          >
            <div className="flex items-center gap-2 font-semibold text-base">
              <Plus className="w-4 h-4 text-[#1A73E8]" />
              <span>Tạo phòng phỏng vấn mới</span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setMode('hr_copilot')}
                className={`p-3 rounded-xl border text-left transition-colors ${
                  mode === 'hr_copilot'
                    ? 'border-[#1A73E8] bg-blue-50 text-blue-950'
                    : 'border-gray-200 hover:bg-gray-50'
                }`}
              >
                <Users className="w-4 h-4 text-[#1A73E8] mb-1" />
                <div className="text-xs font-semibold">HR Phỏng vấn + AI</div>
                <div className="text-[11px] text-gray-600 mt-0.5">AI nghe, chấm điểm & gợi ý live</div>
              </button>
              <button
                type="button"
                onClick={() => setMode('ai_interviewer')}
                className={`p-3 rounded-xl border text-left transition-colors ${
                  mode === 'ai_interviewer'
                    ? 'border-[#1A73E8] bg-blue-50 text-blue-950'
                    : 'border-gray-200 hover:bg-gray-50'
                }`}
              >
                <Bot className="w-4 h-4 text-emerald-600 mb-1" />
                <div className="text-xs font-semibold">AI Tự Phỏng vấn</div>
                <div className="text-[11px] text-gray-600 mt-0.5">AI tự hỏi bằng giọng nói & chấm</div>
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Tên ứng viên *</label>
                <input
                  type="text"
                  required
                  value={candidateName}
                  onChange={(e) => setCandidateName(e.target.value)}
                  placeholder="Nguyễn Văn An"
                  className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:border-[#1A73E8]"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Email (tùy chọn)</label>
                <input
                  type="email"
                  value={candidateEmail}
                  onChange={(e) => setCandidateEmail(e.target.value)}
                  placeholder="an@example.com"
                  className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:border-[#1A73E8]"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">Vị trí tuyển dụng *</label>
              <input
                type="text"
                required
                value={jobTitle}
                onChange={(e) => setJobTitle(e.target.value)}
                className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:border-[#1A73E8]"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Kinh nghiệm tối thiểu (năm)</label>
                <input
                  type="number"
                  min={0}
                  step={0.5}
                  value={minYears}
                  onChange={(e) => setMinYears(Number(e.target.value))}
                  className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Điểm đạt chuẩn (/100)</label>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={passingScore}
                  onChange={(e) => setPassingScore(Number(e.target.value))}
                  className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Kỹ năng bắt buộc (phân tách bởi dấu phẩy)
              </label>
              <input
                type="text"
                value={requiredSkillsText}
                onChange={(e) => setRequiredSkillsText(e.target.value)}
                placeholder="Python, FastAPI, Docker, PostgreSQL"
                className="w-full rounded-xl border border-gray-300 px-3 py-2 text-sm"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Tóm tắt CV / Điểm cần xác minh (tùy chọn)
              </label>
              <textarea
                rows={2}
                value={cvSummary}
                onChange={(e) => setCvSummary(e.target.value)}
                placeholder="VD: CV ghi 4 năm Python FastAPI, cần kiểm tra kinh nghiệm tối ưu truy vấn SQL..."
                className="w-full rounded-xl border border-gray-300 px-3 py-2 text-xs"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">
                Câu hỏi phỏng vấn ưu tiên (mỗi dòng 1 câu, tùy chọn)
              </label>
              <textarea
                rows={2}
                value={initialQuestionsText}
                onChange={(e) => setInitialQuestionsText(e.target.value)}
                placeholder="Bạn đã xử lý tình huống hệ thống quá tải như thế nào?"
                className="w-full rounded-xl border border-gray-300 px-3 py-2 text-xs"
              />
            </div>

            <button
              type="submit"
              disabled={creating}
              className="w-full py-2.5 px-4 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] disabled:opacity-50 text-white text-sm font-medium inline-flex items-center justify-center gap-2"
            >
              {creating ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
              <span>Tạo phòng & Sinh link mời</span>
            </button>
          </form>

          {/* Danh sách phòng họp */}
          <div className="lg:col-span-7 bg-white border border-gray-200 rounded-2xl p-5 shadow-sm flex flex-col">
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-gray-100">
              <div className="font-semibold text-base flex items-center gap-2">
                <UserCheck className="w-4 h-4 text-[#1A73E8]" />
                <span>Danh sách Phòng Phỏng vấn ({rooms.length})</span>
              </div>
              <button
                type="button"
                onClick={() => void refreshData()}
                className="p-2 rounded-full hover:bg-gray-100 text-gray-600"
                title="Làm mới"
              >
                <RefreshCw className={`w-4 h-4 ${loadingRooms ? 'animate-spin' : ''}`} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-gray-100 mt-2">
              {rooms.length === 0 ? (
                <div className="py-12 text-center text-sm text-gray-500">
                  Chưa có phòng phỏng vấn nào. Hãy tạo phòng mới ở khung bên trái hoặc mời trực tiếp từ kết quả Sàng lọc CV.
                </div>
              ) : (
                rooms.map((room) => (
                  <div key={room.room_id} className="py-3.5 flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-semibold text-sm">{room.candidate_name}</span>
                        <span className="px-2 py-0.5 rounded-full text-[11px] bg-gray-100 text-gray-700">
                          {room.mode === 'ai_interviewer' ? 'AI Hỏi' : 'HR + AI'}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                            room.status === 'completed'
                              ? 'bg-emerald-100 text-emerald-800'
                              : room.status === 'in_progress'
                                ? 'bg-blue-100 text-blue-800'
                                : 'bg-gray-100 text-gray-600'
                          }`}
                        >
                          {room.status === 'completed'
                            ? `Hoàn tất • ${room.overall_score?.toFixed(0) ?? 0}/100`
                            : room.status === 'in_progress'
                              ? 'Đang diễn ra'
                              : 'Chờ bắt đầu'}
                        </span>
                      </div>
                      <div className="text-xs text-gray-600 mt-0.5">
                        {room.job_title} • Mã phòng: {room.room_id}
                        {room.recommendation ? ` • ${room.recommendation}` : ''}
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => void handleCopyInvite(room.room_id, room.candidate_join_path)}
                        className="px-2.5 py-1.5 rounded-lg border border-gray-200 hover:bg-gray-50 text-xs inline-flex items-center gap-1"
                        title="Sao chép link cho ứng viên"
                      >
                        {copiedId === room.room_id ? (
                          <Check className="w-3.5 h-3.5 text-emerald-600" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                        <span>Link Ứng viên</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleEnterAsHr(room.room_id)}
                        className="px-3 py-1.5 rounded-lg bg-[#1A73E8] hover:bg-[#1557B0] text-white text-xs font-medium"
                      >
                        {room.status === 'completed' ? 'Xem Báo cáo' : 'Vào phòng HR'}
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDeleteRoom(room.room_id)}
                        className="p-1.5 rounded-lg text-gray-400 hover:text-red-600 hover:bg-red-50"
                        title="Xóa phòng"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
