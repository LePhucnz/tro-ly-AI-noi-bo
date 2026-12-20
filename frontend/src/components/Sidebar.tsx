import React, { useEffect, useState } from 'react';
import {
  Bot,
  Briefcase,
  Database,
  Flame,
  History,
  Loader2,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Settings,
  Trash2,
  Upload,
  Video,
  X,
} from 'lucide-react';
import { fetchLLMConfig, updateLLMConfig } from '../services/api';
import type {
  AppMode,
  AuthUser,
  LLMConfig,
  RAGConfig,
  RAGStrategy,
  ScreeningCriteria,
  SessionSummary,
  VectorChunksResponse,
  VectorStats,
} from '../types/api';

export type SidebarDrawerTab = 'knowledge' | 'session' | 'settings' | null;

interface SidebarProps {
  isOpen: boolean;
  onToggle: () => void;
  appMode: AppMode;
  onChangeMode: (mode: AppMode) => void;
  isOnline: boolean;
  statusMsg: string;
  onRefreshHealth: () => void;
  activeDrawer: SidebarDrawerTab;
  onChangeDrawer: (tab: SidebarDrawerTab) => void;
  // Auth props
  user?: AuthUser | null;
  onLogout?: () => void;
  // Chat props
  sessionId: string;
  sessions?: SessionSummary[];
  streamingSessionIds?: string[];
  onNewChat: () => void;
  onSelectSession?: (id: string) => void;
  onDeleteSession?: (id: string) => Promise<void>;
  onChangeSessionId: (id: string) => void;
  onClearSession: () => Promise<void>;
  ragConfig: RAGConfig;
  onChangeRagConfig: (cfg: RAGConfig) => void;
  // Vector store props
  vectorStats: VectorStats | null;
  vectorChunks: VectorChunksResponse | null;
  vectorBusy: boolean;
  onUploadDoc: (
    file: File
  ) => Promise<{
    ok: boolean;
    data?: { is_duplicate?: boolean; message?: string; new_chunks_added?: number };
    error?: string;
  }>;
  onDeleteByFile: (fileName: string) => Promise<{ ok: boolean; message: string }>;
  onDeleteByIds: (ids: string[]) => Promise<{ ok: boolean; message: string }>;
  onResetVector: () => Promise<{ ok: boolean; message: string }>;
  // CV props
  sampleCriteria: ScreeningCriteria[];
  criteria: ScreeningCriteria;
  onChangeCriteria: (c: ScreeningCriteria) => void;
}

const STRATEGY_LABELS: Record<RAGStrategy, string> = {
  similarity: 'Similarity (Tương đồng Cosine)',
  hybrid: 'Hybrid (Vector + BM25 Từ khóa)',
  mmr: 'MMR (Đa dạng hóa tài liệu)',
  similarity_score_threshold: 'Threshold (Lọc ngưỡng an toàn)',
};

export const Sidebar: React.FC<SidebarProps> = ({
  isOpen,
  onToggle,
  appMode,
  onChangeMode,
  isOnline,
  statusMsg,
  onRefreshHealth,
  activeDrawer,
  onChangeDrawer,
  user,
  onLogout,
  sessionId,
  sessions = [],
  streamingSessionIds = [],
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onChangeSessionId,
  onClearSession,
  ragConfig,
  onChangeRagConfig,
  vectorStats,
  vectorChunks,
  vectorBusy,
  onUploadDoc,
  onDeleteByFile,
  onDeleteByIds,
  onResetVector,
  sampleCriteria,
  criteria,
  onChangeCriteria,
}) => {
  const [llmCfg, setLlmCfg] = useState<LLMConfig | null>(null);
  const [selectedLlmIdx, setSelectedLlmIdx] = useState(0);
  const [saveEnv, setSaveEnv] = useState(true);
  const [llmNotice, setLlmNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [llmSaving, setLlmSaving] = useState(false);

  const [sessionDraft, setSessionDraft] = useState(sessionId);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);

  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadNotice, setUploadNotice] = useState<{
    type: 'ok' | 'info' | 'err';
    text: string;
  } | null>(null);

  const [targetDeleteFile, setTargetDeleteFile] = useState('');
  const [selectedChunkIds, setSelectedChunkIds] = useState<string[]>([]);
  const [chunkNotice, setChunkNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const [chosenSampleTitle, setChosenSampleTitle] = useState<string>('__custom__');
  const [reqSkillsText, setReqSkillsText] = useState(criteria.required_skills.join(', '));
  const [prefSkillsText, setPrefSkillsText] = useState(criteria.preferred_skills.join(', '));

  useEffect(() => {
    setSessionDraft(sessionId);
  }, [sessionId]);

  useEffect(() => {
    setReqSkillsText(criteria.required_skills.join(', '));
    setPrefSkillsText(criteria.preferred_skills.join(', '));
  }, [criteria.job_title, sampleCriteria.length]);

  useEffect(() => {
    if (!isOnline) {
      setLlmCfg(null);
      return;
    }
    let mounted = true;
    void fetchLLMConfig().then((cfg) => {
      if (!mounted || !cfg) return;
      setLlmCfg(cfg);
      const idx = cfg.options.findIndex(
        (o) =>
          o.provider.toLowerCase() === (cfg.llm_provider || '').toLowerCase() &&
          o.model === cfg.llm_model_name
      );
      setSelectedLlmIdx(idx >= 0 ? idx : 0);
    });
    return () => {
      mounted = false;
    };
  }, [isOnline]);

  useEffect(() => {
    if (vectorChunks?.files?.length) {
      setTargetDeleteFile((prev) =>
        vectorChunks.files.some((f) => f.file_name === prev)
          ? prev
          : vectorChunks.files[0].file_name
      );
    } else {
      setTargetDeleteFile('');
    }
  }, [vectorChunks]);

  useEffect(() => {
    if (sampleCriteria.length > 0 && chosenSampleTitle === '__custom__') {
      setChosenSampleTitle(sampleCriteria[0].job_title);
    }
  }, [sampleCriteria, chosenSampleTitle]);

  const handleApplyLLM = async () => {
    if (!llmCfg || !llmCfg.options[selectedLlmIdx]) return;
    const chosen = llmCfg.options[selectedLlmIdx];
    setLlmSaving(true);
    setLlmNotice(null);
    const res = await updateLLMConfig({
      llm_provider: chosen.provider,
      llm_model_name: chosen.model,
      save_to_env: saveEnv,
    });
    setLlmNotice({ type: res.ok ? 'ok' : 'err', text: res.message });
    if (res.ok) {
      const refreshed = await fetchLLMConfig();
      if (refreshed) setLlmCfg(refreshed);
    }
    setLlmSaving(false);
  };

  const handleDoUpload = async () => {
    if (!uploadFile) return;
    setUploadNotice(null);
    const res = await onUploadDoc(uploadFile);
    if (res.ok && res.data) {
      if (res.data.is_duplicate) {
        setUploadNotice({ type: 'info', text: res.data.message || 'Tài liệu đã tồn tại.' });
      } else {
        setUploadNotice({
          type: 'ok',
          text: `Đã nạp thành công! Thêm ${res.data.new_chunks_added ?? 0} chunks mới.`,
        });
      }
      setUploadFile(null);
    } else {
      setUploadNotice({ type: 'err', text: res.error || 'Không thể tải lên.' });
    }
  };

  const handleSampleChange = (val: string) => {
    setChosenSampleTitle(val);
    const matched = sampleCriteria.find((c) => c.job_title === val);
    if (matched) {
      onChangeCriteria({
        job_title: matched.job_title,
        min_total_experience_years: Number(matched.min_total_experience_years || 3),
        required_skills: matched.required_skills || [],
        preferred_skills: matched.preferred_skills || [],
        passing_score: Number(matched.passing_score || 70),
      });
      setReqSkillsText((matched.required_skills || []).join(', '));
      setPrefSkillsText((matched.preferred_skills || []).join(', '));
    }
  };

  const toggleDrawer = (tab: SidebarDrawerTab) => {
    onChangeDrawer(activeDrawer === tab ? null : tab);
  };

  return (
    <>
      <aside
        className={`${
          isOpen ? 'w-[272px]' : 'w-[68px]'
        } shrink-0 h-screen sticky top-0 bg-[#F0F4F9] flex flex-col justify-between transition-all duration-200 select-none z-30`}
      >
        {/* Top section: Hamburger + New chat */}
        <div className="p-3 flex flex-col gap-5">
          <div className="flex items-center">
            <button
              type="button"
              onClick={onToggle}
              title={isOpen ? 'Thu gọn menu' : 'Mở rộng menu'}
              className="w-10 h-10 rounded-full flex items-center justify-center text-[#444746] hover:bg-[#E1E6EE] transition-colors"
            >
              <Menu className="w-5 h-5" />
            </button>
          </div>

          {appMode === 'chat' ? (
            <button
              type="button"
              onClick={onNewChat}
              title="Cuộc trò chuyện mới"
              className={`inline-flex items-center gap-3 rounded-full bg-[#DDE3EA]/75 hover:bg-[#DDE3EA] text-[#444746] font-medium text-sm transition-colors ${
                isOpen ? 'px-4 py-2.5 self-start' : 'w-10 h-10 justify-center'
              }`}
            >
              <Plus className="w-4 h-4 shrink-0" />
              {isOpen && <span className="whitespace-nowrap">Cuộc trò chuyện mới</span>}
            </button>
          ) : null}

          {/* Mode Navigation */}
          <div className="flex flex-col gap-1">
            {isOpen && (
              <div className="px-3 pb-1 text-[11px] font-medium text-[#5F6368] uppercase tracking-wider">
                Chức năng
              </div>
            )}
            <button
              type="button"
              onClick={() => {
                onChangeMode('chat');
              }}
              title="Hỏi - Đáp Tri thức Nội bộ"
              className={`flex items-center gap-3 rounded-full text-sm transition-colors ${
                isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
              } ${
                appMode === 'chat'
                  ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                  : 'text-[#444746] hover:bg-[#E1E6EE]'
              }`}
            >
              <MessageSquare className="w-4 h-4 shrink-0" />
              {isOpen && <span className="truncate">Hỏi - Đáp Nội bộ</span>}
            </button>

            <button
              type="button"
              onClick={() => {
                onChangeMode('cv');
                onChangeDrawer(null);
              }}
              title="Sàng lọc CV Tuyển dụng (HR)"
              className={`flex items-center gap-3 rounded-full text-sm transition-colors ${
                isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
              } ${
                appMode === 'cv'
                  ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                  : 'text-[#444746] hover:bg-[#E1E6EE]'
              }`}
            >
              <Briefcase className="w-4 h-4 shrink-0" />
              {isOpen && <span className="truncate">Sàng lọc CV (HR)</span>}
            </button>

            <button
              type="button"
              onClick={() => {
                onChangeMode('interview');
                onChangeDrawer(null);
              }}
              title="Phỏng vấn Trực tiếp cùng AI"
              className={`flex items-center gap-3 rounded-full text-sm transition-colors ${
                isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
              } ${
                appMode === 'interview'
                  ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                  : 'text-[#444746] hover:bg-[#E1E6EE]'
              }`}
            >
              <Video className="w-4 h-4 shrink-0" />
              {isOpen && <span className="truncate">Phỏng vấn AI (Live)</span>}
            </button>
          </div>

          {/* Recent Chats List when in Chat Mode and expanded */}
          {appMode === 'chat' && isOpen && sessions.length > 0 && (
            <div className="border-t border-[#DDE3EA] pt-3 flex flex-col gap-1 min-h-0">
              <div className="px-3 pb-1 text-[11px] font-medium text-[#5F6368] uppercase tracking-wider">
                Gần đây
              </div>
              <div className="max-h-[calc(100vh-440px)] overflow-y-auto space-y-0.5 pr-1">
                {sessions.map((s) => {
                  const isActive = s.session_id === sessionId;
                  const isSessionStreaming = streamingSessionIds.includes(s.session_id);
                  return (
                    <div
                      key={s.session_id}
                      className={`group flex items-center justify-between gap-1 rounded-full px-3 py-1.5 text-xs transition-colors ${
                        isActive
                          ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                          : 'text-[#444746] hover:bg-[#E1E6EE]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => onSelectSession?.(s.session_id)}
                        title={isSessionStreaming ? `${s.title} (Đang trả lời...)` : s.title}
                        className="flex-1 min-w-0 flex items-center gap-1.5 text-left py-0.5"
                      >
                        {isSessionStreaming && (
                          <Loader2 className="w-3 h-3 animate-spin text-[#0B57D0] shrink-0" />
                        )}
                        <span className="truncate">{s.title}</span>
                      </button>
                      {onDeleteSession && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void onDeleteSession(s.session_id);
                          }}
                          title="Xóa cuộc trò chuyện"
                          className="opacity-0 group-hover:opacity-100 p-1 rounded-full text-[#5F6368] hover:text-red-600 hover:bg-red-50 transition-all shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* HR Criteria Form when in CV Mode and expanded */}
          {appMode === 'cv' && isOpen && (
            <div className="overflow-y-auto max-h-[calc(100vh-290px)] pr-1 space-y-2.5 border-t border-[#DDE3EA] pt-3">
              <div className="text-xs font-semibold text-[#1F1F1F]">🎯 Tiêu chí Tuyển dụng</div>

              <div>
                <label className="block text-[11px] text-[#5F6368] mb-1">Vị trí mẫu:</label>
                <select
                  value={chosenSampleTitle}
                  onChange={(e) => handleSampleChange(e.target.value)}
                  className="w-full rounded-lg border border-[#C4C7C5] bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="__custom__">Tùy chỉnh riêng...</option>
                  {sampleCriteria.map((c) => (
                    <option key={c.job_title} value={c.job_title}>
                      {c.job_title}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] text-[#5F6368] mb-1">Vị trí tuyển dụng:</label>
                <input
                  type="text"
                  value={criteria.job_title}
                  onChange={(e) => onChangeCriteria({ ...criteria, job_title: e.target.value })}
                  className="w-full rounded-lg border border-[#C4C7C5] bg-white px-2.5 py-1.5 text-xs"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#5F6368] mb-1">
                  Kinh nghiệm tối thiểu (năm):
                </label>
                <input
                  type="number"
                  min={0}
                  max={20}
                  step={0.5}
                  value={criteria.min_total_experience_years}
                  onChange={(e) =>
                    onChangeCriteria({
                      ...criteria,
                      min_total_experience_years: Number(e.target.value) || 0,
                    })
                  }
                  className="w-full rounded-lg border border-[#C4C7C5] bg-white px-2.5 py-1.5 text-xs"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#5F6368] mb-1">
                  Kỹ năng bắt buộc (cách nhau dấu phẩy):
                </label>
                <textarea
                  rows={2}
                  value={reqSkillsText}
                  onChange={(e) => {
                    setReqSkillsText(e.target.value);
                    onChangeCriteria({
                      ...criteria,
                      required_skills: e.target.value
                        .split(',')
                        .map((s) => s.trim())
                        .filter(Boolean),
                    });
                  }}
                  className="w-full rounded-lg border border-[#C4C7C5] bg-white px-2.5 py-1.5 text-xs"
                />
              </div>

              <div>
                <label className="block text-[11px] text-[#5F6368] mb-1">
                  Kỹ năng ưu tiên (cách nhau dấu phẩy):
                </label>
                <textarea
                  rows={2}
                  value={prefSkillsText}
                  onChange={(e) => {
                    setPrefSkillsText(e.target.value);
                    onChangeCriteria({
                      ...criteria,
                      preferred_skills: e.target.value
                        .split(',')
                        .map((s) => s.trim())
                        .filter(Boolean),
                    });
                  }}
                  className="w-full rounded-lg border border-[#C4C7C5] bg-white px-2.5 py-1.5 text-xs"
                />
              </div>

              <div>
                <div className="flex justify-between text-[11px] text-[#5F6368] mb-1">
                  <span>Ngưỡng điểm đạt:</span>
                  <span className="font-semibold text-[#1F1F1F]">{criteria.passing_score}/100</span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={90}
                  step={5}
                  value={criteria.passing_score}
                  onChange={(e) =>
                    onChangeCriteria({ ...criteria, passing_score: Number(e.target.value) })
                  }
                  className="w-full accent-[#0B57D0]"
                />
              </div>
            </div>
          )}
        </div>

        {/* Bottom section: Gemini-style Help / Activity / Settings + Status Footer */}
        <div className="p-3 space-y-1">
          {appMode === 'chat' && (
            <>
              <button
                type="button"
                onClick={() => toggleDrawer('knowledge')}
                title="Cơ sở Tri thức (Vector DB)"
                className={`w-full flex items-center justify-between rounded-full text-sm transition-colors ${
                  isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
                } ${
                  activeDrawer === 'knowledge'
                    ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                    : 'text-[#444746] hover:bg-[#E1E6EE]'
                }`}
              >
                <span className="flex items-center gap-3">
                  <Database className="w-4 h-4 shrink-0" />
                  {isOpen && <span>Cơ sở tri thức</span>}
                </span>
                {isOpen && (
                  <span className="w-2 h-2 rounded-full bg-[#B3261E]/80 shrink-0" />
                )}
              </button>

              <button
                type="button"
                onClick={() => toggleDrawer('session')}
                title="Phiên hội thoại"
                className={`w-full flex items-center justify-between rounded-full text-sm transition-colors ${
                  isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
                } ${
                  activeDrawer === 'session'
                    ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                    : 'text-[#444746] hover:bg-[#E1E6EE]'
                }`}
              >
                <span className="flex items-center gap-3">
                  <History className="w-4 h-4 shrink-0" />
                  {isOpen && <span>Phiên & Lịch sử</span>}
                </span>
              </button>

              <button
                type="button"
                onClick={() => toggleDrawer('settings')}
                title="Cài đặt Model & RAG"
                className={`w-full flex items-center justify-between rounded-full text-sm transition-colors ${
                  isOpen ? 'px-3.5 py-2.5' : 'w-10 h-10 justify-center'
                } ${
                  activeDrawer === 'settings'
                    ? 'bg-[#D3E3FD] text-[#041E49] font-medium'
                    : 'text-[#444746] hover:bg-[#E1E6EE]'
                }`}
              >
                <span className="flex items-center gap-3">
                  <Settings className="w-4 h-4 shrink-0" />
                  {isOpen && <span>Cài đặt</span>}
                </span>
                {isOpen && (
                  <span className="w-2 h-2 rounded-full bg-[#B3261E]/80 shrink-0" />
                )}
              </button>
            </>
          )}

          {/* User account block + Logout */}
          {user && (
            <div className="pt-2 border-t border-[#DDE3EA]">
              {isOpen ? (
                <div className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-2xl bg-white/75 border border-[#DDE3EA]">
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-[#1F1F1F] truncate">
                      {user.full_name}
                    </div>
                    <div className="text-[11px] text-[#5F6368] truncate">
                      @{user.username}
                      {user.department ? ` • ${user.department}` : ''}
                    </div>
                  </div>
                  {onLogout && (
                    <button
                      type="button"
                      onClick={onLogout}
                      title="Đăng xuất"
                      className="p-1.5 rounded-full text-[#5F6368] hover:text-red-600 hover:bg-red-50 transition-colors shrink-0"
                    >
                      <LogOut className="w-4 h-4" />
                    </button>
                  )}
                </div>
              ) : (
                onLogout && (
                  <button
                    type="button"
                    onClick={onLogout}
                    title={`Đăng xuất (${user.full_name})`}
                    className="w-10 h-10 rounded-full flex items-center justify-center text-[#444746] hover:text-red-600 hover:bg-red-50 transition-colors"
                  >
                    <LogOut className="w-4 h-4" />
                  </button>
                )
              )}
            </div>
          )}

          {/* Footer status (matching Gemini location block at bottom-left) */}
          {isOpen && (
            <div className="pt-3 px-3 pb-1 text-[11px] text-[#5F6368] leading-snug">
              <div className="flex items-center gap-1.5 font-medium text-[#444746]">
                <span
                  className={`inline-block w-2 h-2 rounded-full ${
                    isOnline ? 'bg-emerald-500' : 'bg-red-500'
                  }`}
                />
                <span>{statusMsg}</span>
              </div>
              <div className="mt-0.5 pl-3.5 text-[#5F6368]">
                {vectorStats
                  ? `Vector DB: ${vectorStats.total_chunks_count ?? 0} chunks`
                  : 'Chưa có thống kê Vector DB'}
              </div>
              <div className="mt-1 pl-3.5 flex items-center gap-1.5 text-[#0B57D0]">
                <button
                  type="button"
                  onClick={onRefreshHealth}
                  className="hover:underline font-medium"
                >
                  Kiểm tra lại kết nối
                </button>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Slide-over Panel for Knowledge Base / Session / Settings */}
      {activeDrawer && appMode === 'chat' && (
        <div className="fixed inset-0 z-40 flex">
          <div
            className="fixed inset-0 bg-black/20 backdrop-blur-[1px]"
            onClick={() => onChangeDrawer(null)}
          />
          <div
            className={`relative z-50 h-full w-[380px] max-w-[92vw] bg-white shadow-2xl border-r border-slate-200 flex flex-col ${
              isOpen ? 'ml-[272px]' : 'ml-[68px]'
            }`}
          >
            <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-base font-semibold text-[#1F1F1F] flex items-center gap-2">
                {activeDrawer === 'knowledge' && (
                  <>
                    <Database className="w-4 h-4 text-[#0B57D0]" />
                    <span>Cơ sở Tri thức (Vector DB)</span>
                  </>
                )}
                {activeDrawer === 'session' && (
                  <>
                    <History className="w-4 h-4 text-[#0B57D0]" />
                    <span>Quản lý Phiên hội thoại</span>
                  </>
                )}
                {activeDrawer === 'settings' && (
                  <>
                    <Settings className="w-4 h-4 text-[#0B57D0]" />
                    <span>Cài đặt Model AI & RAG</span>
                  </>
                )}
              </h2>
              <button
                type="button"
                onClick={() => onChangeDrawer(null)}
                className="p-1.5 rounded-full text-slate-500 hover:bg-slate-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-6">
              {activeDrawer === 'settings' && (
                <>
                  {/* LLM Model Section */}
                  <section className="space-y-3">
                    <div className="flex items-center gap-2 text-sm font-semibold text-[#1F1F1F]">
                      <Bot className="w-4 h-4 text-[#0B57D0]" />
                      <span>Chọn Model AI (.env & Ollama)</span>
                    </div>
                    {llmCfg ? (
                      <div className="space-y-3 rounded-2xl bg-[#F8FAFD] border border-[#E1E8F5] p-4">
                        <div className="text-xs text-[#444746]">
                          Đang dùng: <b>{llmCfg.llm_model_name}</b> (
                          <code className="bg-white px-1 rounded">{llmCfg.llm_provider}</code>) •{' '}
                          {llmCfg.ollama_online
                            ? `🟢 Ollama (${llmCfg.ollama_models.length} models)`
                            : '⚪ Ollama Offline'}
                        </div>
                        {llmCfg.options.length > 0 && (
                          <>
                            <select
                              value={selectedLlmIdx}
                              onChange={(e) => setSelectedLlmIdx(Number(e.target.value))}
                              className="w-full rounded-xl border border-[#C4C7C5] bg-white px-3 py-2 text-xs text-[#1F1F1F]"
                            >
                              {llmCfg.options.map((opt, idx) => (
                                <option key={`${opt.provider}-${opt.model}-${idx}`} value={idx}>
                                  {opt.label}
                                </option>
                              ))}
                            </select>
                            <label className="flex items-center gap-2 text-xs text-[#444746] cursor-pointer">
                              <input
                                type="checkbox"
                                checked={saveEnv}
                                onChange={(e) => setSaveEnv(e.target.checked)}
                                className="rounded border-slate-300 text-[#0B57D0]"
                              />
                              <span>Lưu cấu hình vào tệp .env</span>
                            </label>
                            <button
                              type="button"
                              disabled={llmSaving}
                              onClick={() => void handleApplyLLM()}
                              className="w-full rounded-full bg-[#0B57D0] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0842A0] disabled:opacity-50"
                            >
                              {llmSaving ? 'Đang cập nhật...' : 'Áp dụng Model AI'}
                            </button>
                          </>
                        )}
                        {llmNotice && (
                          <div
                            className={`text-xs px-3 py-2 rounded-xl ${
                              llmNotice.type === 'ok'
                                ? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                                : 'bg-red-50 text-red-800 border border-red-200'
                            }`}
                          >
                            {llmNotice.text}
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="text-xs text-slate-500">
                        Không lấy được cấu hình LLM từ Backend.
                      </div>
                    )}
                  </section>

                  {/* RAG Retriever Section */}
                  <section className="space-y-3">
                    <div className="text-sm font-semibold text-[#1F1F1F]">
                      ⚙️ Cấu hình RAG Retriever
                    </div>
                    <div className="space-y-3.5 rounded-2xl bg-[#F8FAFD] border border-[#E1E8F5] p-4">
                      <div>
                        <label className="block text-xs text-[#444746] mb-1.5">
                          Chiến lược tìm kiếm:
                        </label>
                        <select
                          value={ragConfig.strategy}
                          onChange={(e) =>
                            onChangeRagConfig({
                              ...ragConfig,
                              strategy: e.target.value as RAGStrategy,
                            })
                          }
                          className="w-full rounded-xl border border-[#C4C7C5] bg-white px-3 py-2 text-xs"
                        >
                          {(Object.keys(STRATEGY_LABELS) as RAGStrategy[]).map((key) => (
                            <option key={key} value={key}>
                              {STRATEGY_LABELS[key]}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div>
                        <div className="flex justify-between text-xs text-[#444746] mb-1">
                          <span>Số tài liệu trích xuất (Top-K):</span>
                          <span className="font-semibold text-[#1F1F1F]">{ragConfig.topK}</span>
                        </div>
                        <input
                          type="range"
                          min={1}
                          max={10}
                          value={ragConfig.topK}
                          onChange={(e) =>
                            onChangeRagConfig({ ...ragConfig, topK: Number(e.target.value) })
                          }
                          className="w-full accent-[#0B57D0]"
                        />
                      </div>

                      {ragConfig.strategy === 'similarity_score_threshold' && (
                        <div>
                          <div className="flex justify-between text-xs text-[#444746] mb-1">
                            <span>Ngưỡng tin cậy (Threshold):</span>
                            <span className="font-semibold text-[#1F1F1F]">
                              {ragConfig.threshold.toFixed(2)}
                            </span>
                          </div>
                          <input
                            type="range"
                            min={0.1}
                            max={0.8}
                            step={0.05}
                            value={ragConfig.threshold}
                            onChange={(e) =>
                              onChangeRagConfig({
                                ...ragConfig,
                                threshold: Number(e.target.value),
                              })
                            }
                            className="w-full accent-[#0B57D0]"
                          />
                        </div>
                      )}
                    </div>
                  </section>
                </>
              )}

              {activeDrawer === 'session' && (
                <section className="space-y-4">
                  <div className="rounded-2xl bg-[#F8FAFD] border border-[#E1E8F5] p-4 space-y-3">
                    <label className="block text-xs font-medium text-[#444746]">
                      Session ID hiện tại:
                    </label>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={sessionDraft}
                        onChange={(e) => setSessionDraft(e.target.value)}
                        className="flex-1 min-w-0 rounded-xl border border-[#C4C7C5] bg-white px-3 py-2 text-xs"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          if (sessionDraft.trim() && sessionDraft !== sessionId) {
                            onChangeSessionId(sessionDraft.trim());
                            setSessionNotice('Đã chuyển sang Session mới.');
                          }
                        }}
                        className="rounded-full bg-[#0B57D0] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0842A0]"
                      >
                        Đổi
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={async () => {
                        await onClearSession();
                        setSessionNotice('Đã xóa bộ nhớ ngữ cảnh phiên hiện tại!');
                      }}
                      className="w-full rounded-full border border-red-200 bg-red-50 px-4 py-2 text-xs font-semibold text-red-700 hover:bg-red-100"
                    >
                      🗑️ Xóa ngữ cảnh phiên này
                    </button>
                    {sessionNotice && (
                      <div className="text-xs text-emerald-700">{sessionNotice}</div>
                    )}
                  </div>

                  {sessions.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-xs font-semibold text-[#1F1F1F]">
                        Lịch sử cuộc trò chuyện ({sessions.length})
                      </div>
                      <div className="space-y-1.5">
                        {sessions.map((s) => (
                          <div
                            key={s.session_id}
                            className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs ${
                              s.session_id === sessionId
                                ? 'border-[#0B57D0] bg-[#E8F0FE]'
                                : 'border-slate-200 bg-white hover:bg-slate-50'
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => {
                                onSelectSession?.(s.session_id);
                                onChangeDrawer(null);
                              }}
                              className="flex-1 min-w-0 text-left"
                            >
                              <div className="font-medium text-[#1F1F1F] flex items-center gap-1.5 min-w-0">
                                {streamingSessionIds.includes(s.session_id) && (
                                  <Loader2 className="w-3 h-3 animate-spin text-[#0B57D0] shrink-0" />
                                )}
                                <span className="truncate">{s.title}</span>
                              </div>
                              <div className="text-[11px] text-[#5F6368]">
                                {s.message_count} tin nhắn
                              </div>
                            </button>
                            {onDeleteSession && (
                              <button
                                type="button"
                                onClick={() => void onDeleteSession(s.session_id)}
                                title="Xóa phiên"
                                className="p-1.5 rounded-full text-slate-400 hover:text-red-600 hover:bg-red-50 shrink-0"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              )}

              {activeDrawer === 'knowledge' && (
                <>
                  {/* Upload Document */}
                  <section className="space-y-3">
                    <div className="flex items-center gap-2 text-sm font-semibold text-[#1F1F1F]">
                      <Upload className="w-4 h-4 text-[#0B57D0]" />
                      <span>Nạp thêm Tài liệu vào Vector DB</span>
                    </div>
                    <div className="rounded-2xl bg-[#F8FAFD] border border-[#E1E8F5] p-4 space-y-3">
                      <input
                        type="file"
                        accept=".pdf,.docx,.txt,.csv,.md"
                        onChange={(e) => {
                          setUploadFile(e.target.files?.[0] || null);
                          setUploadNotice(null);
                        }}
                        className="block w-full text-xs text-slate-600 file:mr-2 file:rounded-full file:border-0 file:bg-[#D3E3FD] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-[#041E49] hover:file:bg-[#B8D4FC]"
                      />
                      {uploadFile && (
                        <button
                          type="button"
                          disabled={vectorBusy}
                          onClick={() => void handleDoUpload()}
                          className="w-full rounded-full bg-[#0B57D0] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0842A0] disabled:opacity-50"
                        >
                          {vectorBusy ? 'Đang nạp tài liệu...' : '🚀 Nạp vào Cơ sở Tri thức'}
                        </button>
                      )}
                      {uploadNotice && (
                        <div
                          className={`text-xs px-3 py-2 rounded-xl border ${
                            uploadNotice.type === 'ok'
                              ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                              : uploadNotice.type === 'info'
                              ? 'bg-blue-50 text-blue-800 border-blue-200'
                              : 'bg-red-50 text-red-800 border-red-200'
                          }`}
                        >
                          {uploadNotice.text}
                        </div>
                      )}
                    </div>
                  </section>

                  {/* Manage & Delete Chunks */}
                  <section className="space-y-3">
                    <div className="text-sm font-semibold text-[#1F1F1F]">
                      🗑️ Quản lý & Xóa Chunks Vector DB
                    </div>
                    <div className="rounded-2xl bg-[#F8FAFD] border border-[#E1E8F5] p-4 space-y-3">
                      {vectorChunks && vectorChunks.total_chunks > 0 ? (
                        <>
                          <div className="text-xs text-[#444746]">
                            Hiện có <b>{vectorChunks.total_chunks} chunks</b> từ{' '}
                            <b>{vectorChunks.files.length} tệp</b>.
                          </div>

                          {vectorChunks.files.length > 0 && (
                            <div className="space-y-2">
                              <label className="block text-xs text-[#444746]">
                                Xóa theo tệp nguồn:
                              </label>
                              <select
                                value={targetDeleteFile}
                                onChange={(e) => setTargetDeleteFile(e.target.value)}
                                className="w-full rounded-xl border border-[#C4C7C5] bg-white px-3 py-2 text-xs"
                              >
                                {vectorChunks.files.map((f) => (
                                  <option key={f.file_name} value={f.file_name}>
                                    {f.file_name} ({f.chunk_count} chunks)
                                  </option>
                                ))}
                              </select>
                              <button
                                type="button"
                                disabled={vectorBusy || !targetDeleteFile}
                                onClick={async () => {
                                  const res = await onDeleteByFile(targetDeleteFile);
                                  setChunkNotice({ type: res.ok ? 'ok' : 'err', text: res.message });
                                }}
                                className="w-full inline-flex items-center justify-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-50"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                <span>Xóa chunks của tệp này</span>
                              </button>
                            </div>
                          )}

                          {vectorChunks.chunks.length > 0 && (
                            <div className="space-y-2">
                              <div className="text-xs text-[#444746]">
                                Hoặc chọn từng chunk cụ thể:
                              </div>
                              <div className="max-h-40 overflow-y-auto rounded-xl border border-slate-200 p-2 space-y-1 bg-white">
                                {vectorChunks.chunks.slice(0, 50).map((c) => {
                                  const checked = selectedChunkIds.includes(c.chunk_id);
                                  return (
                                    <label
                                      key={c.chunk_id}
                                      className="flex items-start gap-2 text-[11px] text-slate-700 cursor-pointer hover:bg-slate-50 p-1 rounded"
                                    >
                                      <input
                                        type="checkbox"
                                        checked={checked}
                                        onChange={(e) => {
                                          if (e.target.checked) {
                                            setSelectedChunkIds((prev) => [...prev, c.chunk_id]);
                                          } else {
                                            setSelectedChunkIds((prev) =>
                                              prev.filter((id) => id !== c.chunk_id)
                                            );
                                          }
                                        }}
                                        className="mt-0.5 rounded border-slate-300"
                                      />
                                      <span className="line-clamp-2">
                                        <b>
                                          [{c.file_name} #{c.chunk_index}]
                                        </b>{' '}
                                        {c.snippet}
                                      </span>
                                    </label>
                                  );
                                })}
                              </div>
                              {selectedChunkIds.length > 0 && (
                                <button
                                  type="button"
                                  disabled={vectorBusy}
                                  onClick={async () => {
                                    const res = await onDeleteByIds(selectedChunkIds);
                                    setChunkNotice({
                                      type: res.ok ? 'ok' : 'err',
                                      text: res.message,
                                    });
                                    if (res.ok) setSelectedChunkIds([]);
                                  }}
                                  className="w-full rounded-full bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                                >
                                  Xóa {selectedChunkIds.length} chunks đã chọn
                                </button>
                              )}
                            </div>
                          )}

                          <hr className="border-slate-200" />
                          <button
                            type="button"
                            disabled={vectorBusy}
                            onClick={async () => {
                              if (
                                !window.confirm(
                                  'Bạn có chắc muốn xóa toàn bộ Vector Chunks (Reset DB)?'
                                )
                              ) {
                                return;
                              }
                              const res = await onResetVector();
                              setChunkNotice({ type: res.ok ? 'ok' : 'err', text: res.message });
                            }}
                            className="w-full inline-flex items-center justify-center gap-1.5 rounded-full bg-red-600 px-4 py-2 text-xs font-semibold text-white hover:bg-red-700 disabled:opacity-50"
                          >
                            <Flame className="w-3.5 h-3.5" />
                            <span>Xóa toàn bộ Vector Chunks (Reset DB)</span>
                          </button>

                          {chunkNotice && (
                            <div
                              className={`text-xs px-3 py-2 rounded-xl border ${
                                chunkNotice.type === 'ok'
                                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                  : 'bg-red-50 text-red-800 border-red-200'
                              }`}
                            >
                              {chunkNotice.text}
                            </div>
                          )}
                        </>
                      ) : (
                        <div className="text-xs text-slate-500">
                          Vector DB hiện đang trống (0 chunks).
                        </div>
                      )}
                    </div>
                  </section>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
};
