import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  ChevronDown,
  ChevronRight,
  Compass,
  FileSpreadsheet,
  FileText,
  ImagePlus,
  Lightbulb,
  Loader2,
  PenLine,
  SendHorizontal,
  ShieldCheck,
  ShieldAlert,
  Square,
  User,
  X,
} from 'lucide-react';
import type {
  AuthUser,
  ChatMessage,
  Citation,
  DatasetProfile,
  RAGConfig,
  VectorStats,
} from '../types/api';
import { RevenueChartPanel } from './RevenueChartPanel';

const SUGGESTION_CARDS = [
  {
    text: 'Quy định làm việc từ xa (WFH) của công ty và số ngày tối đa?',
    prompt: 'Quy định làm việc từ xa (WFH) của công ty như thế nào? Được WFH tối đa mấy ngày?',
    icon: Lightbulb,
  },
  {
    text: 'Chính sách bảo mật thông tin, VPN và tiêu chuẩn mật khẩu',
    prompt: 'Chính sách bảo mật thông tin và tiêu chuẩn mật khẩu của công ty là gì?',
    icon: PenLine,
  },
  {
    text: 'So sánh chế độ nghỉ phép năm và phúc lợi bảo hiểm cho nhân viên',
    prompt: 'Chế độ nghỉ phép năm và phúc lợi bảo hiểm cho nhân viên như thế nào?',
    icon: Lightbulb,
  },
  {
    text: 'Quy trình commit, review Pull Request và triển khai kỹ thuật',
    prompt: 'Quy trình triển khai kỹ thuật và review Pull Request quy định thế nào?',
    icon: Compass,
  },
];

function getBaseName(raw?: string): string {
  if (!raw) return 'Tài liệu nội bộ';
  const parts = raw.split(/[\\/]/);
  return parts[parts.length - 1] || raw;
}

function CitationsBlock({ citations }: { citations: Citation[] }) {
  const [expanded, setExpanded] = useState(false);
  if (!citations.length) return null;

  return (
    <div className="mt-3 space-y-2">
      <div className="flex flex-wrap gap-1.5">
        {citations.slice(0, 4).map((c, idx) => {
          const name = getBaseName(c.source);
          const scoreStr = c.score != null ? ` • ${Math.round(c.score * 100)}%` : '';
          return (
            <span
              key={idx}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#F0F4F9] border border-[#D3E3FD] text-[#0B57D0] px-3 py-1 text-xs font-medium"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>
                {name}
                {scoreStr}
              </span>
            </span>
          );
        })}
      </div>

      <div className="rounded-2xl border border-[#E1E3E1] bg-[#F8FAFD] overflow-hidden">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="w-full flex items-center justify-between px-4 py-2.5 text-xs font-medium text-[#444746] hover:bg-[#F0F4F9] transition-colors"
        >
          <span>Xem {citations.length} trích dẫn nguồn chi tiết</span>
          {expanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        </button>
        {expanded && (
          <div className="px-4 pb-3.5 space-y-2 border-t border-[#E1E3E1] pt-2.5">
            {citations.map((cit, i) => (
              <div
                key={i}
                className="rounded-xl bg-white border-l-4 border-[#4285F4] p-3 shadow-sm"
              >
                <div className="text-xs font-semibold text-[#0B57D0]">
                  [{i + 1}] {getBaseName(cit.source)}
                  {cit.page ? ` • Trang/Dòng: ${cit.page}` : ''}
                  {cit.score != null ? ` • Điểm khớp: ${cit.score.toFixed(2)}` : ''}
                </div>
                {cit.snippet && (
                  <p className="mt-1 text-xs text-[#444746] leading-relaxed">{cit.snippet}</p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function getUserInitials(user?: AuthUser | null): string {
  const source = (user?.full_name || user?.username || 'AI').trim();
  const parts = source.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }
  return source.slice(0, 2).toUpperCase();
}

interface ChatViewProps {
  user?: AuthUser | null;
  sessionId?: string;
  messages: ChatMessage[];
  loadingHistory?: boolean;
  isStreaming: boolean;
  ragConfig: RAGConfig;
  vectorStats: VectorStats | null;
  attachedDataset: DatasetProfile | null;
  uploadingDataset: boolean;
  datasetError: string | null;
  onAttachDataset: (file: File) => Promise<void>;
  onRemoveDataset: () => Promise<void>;
  onSendMessage: (query: string, ragConfig: RAGConfig) => Promise<void>;
  onStopStreaming: () => void;
  onOpenKnowledgeDrawer: () => void;
  onOpenSettingsDrawer: () => void;
}

export const ChatView: React.FC<ChatViewProps> = ({
  user,
  sessionId,
  messages,
  loadingHistory = false,
  isStreaming,
  ragConfig,
  vectorStats,
  attachedDataset,
  uploadingDataset,
  datasetError,
  onAttachDataset,
  onRemoveDataset,
  onSendMessage,
  onStopStreaming,
  onOpenKnowledgeDrawer,
  onOpenSettingsDrawer,
}) => {
  const [input, setInput] = useState('');
  const [showTopBanner, setShowTopBanner] = useState(true);
  const [showNoticeCard, setShowNoticeCard] = useState(true);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const datasetInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isStreaming]);

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!input.trim() || isStreaming) return;
    const text = input;
    setInput('');
    await onSendMessage(text, ragConfig);
  };

  const handleDatasetFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    await onAttachDataset(file);
  };

  return (
    <div className="flex flex-col h-screen bg-white">
      {/* Top Bar (exact Gemini minimal header) */}
      <header className="h-14 shrink-0 px-5 flex items-center justify-between bg-white">
        <div className="flex items-center gap-2">
          <span className="text-[20px] font-normal text-[#5F6368] tracking-tight">
            Trợ lý AI Nội bộ
          </span>
        </div>

        <div className="flex items-center gap-3">
          {user && (
            <span className="hidden sm:inline text-xs text-[#5F6368]">
              {user.full_name}
              {user.department ? ` • ${user.department}` : ''}
            </span>
          )}
          <button
            type="button"
            onClick={onOpenSettingsDrawer}
            title={user ? `${user.full_name} (@${user.username}) — Cài đặt Model AI & RAG` : 'Cài đặt Model AI & RAG'}
            className="w-9 h-9 rounded-full bg-gradient-to-br from-[#4285F4] to-[#9B72CB] text-white flex items-center justify-center text-xs font-semibold shadow-sm hover:opacity-90 transition-opacity"
          >
            {getUserInitials(user)}
          </button>
        </div>
      </header>

      {/* Dark Navy Announcement Banner (matching Gemini top navy bar) */}
      {showTopBanner && (
        <div className="bg-[#041E49] text-white px-4 py-2.5 text-xs flex items-center justify-center relative shrink-0">
          <div className="flex items-center gap-2 pr-6 text-center">
            <ShieldCheck className="w-4 h-4 text-[#A8C7FA] shrink-0" />
            <span>
              Đang kết nối Cơ sở Tri thức Nội bộ
              {vectorStats ? ` (${vectorStats.total_chunks_count ?? 0} chunks)` : ''} —{' '}
              <button
                type="button"
                onClick={onOpenKnowledgeDrawer}
                className="underline hover:text-[#A8C7FA] font-medium"
              >
                Quản lý tài liệu & Vector DB
              </button>
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowTopBanner(false)}
            aria-label="Đóng thông báo"
            className="absolute right-3 p-1 rounded-full text-white/80 hover:text-white hover:bg-white/10 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Main Scrollable Content */}
      <div className="flex-1 overflow-y-auto px-5">
        <div className="max-w-[830px] mx-auto w-full">
          {loadingHistory ? (
            <div className="py-16 flex items-center justify-center gap-2 text-sm text-[#5F6368]">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Đang tải lịch sử cuộc trò chuyện...</span>
            </div>
          ) : messages.length === 0 ? (
            <div className="pt-10 pb-8 flex flex-col gap-10">
              {/* Hero Greeting */}
              <div className="space-y-1">
                <h1 className="gemini-gradient-text text-[46px] sm:text-[56px] font-medium leading-[1.12] tracking-tight inline-block">
                  Xin chào.
                </h1>
                <p className="text-[36px] sm:text-[50px] font-medium leading-[1.15] tracking-tight text-[#C4C7C5]">
                  Tôi có thể giúp gì cho bạn hôm nay?
                </p>
              </div>

              {/* 4 Horizontal Suggestion Cards (exact Gemini 4-col row) */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
                {SUGGESTION_CARDS.map((card, idx) => {
                  const IconComp = card.icon;
                  return (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => void onSendMessage(card.prompt, ragConfig)}
                      className="group text-left rounded-2xl bg-[#F0F4F9] hover:bg-[#DDE3EA] p-4 min-h-[190px] flex flex-col justify-between transition-colors"
                    >
                      <span className="text-[15px] text-[#1F1F1F] leading-snug font-normal">
                        {card.text}
                      </span>
                      <span className="w-10 h-10 rounded-full bg-white flex items-center justify-center self-end text-[#1F1F1F] shadow-sm group-hover:scale-105 transition-transform">
                        <IconComp className="w-5 h-5 stroke-[1.75]" />
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Privacy / Internal Grounding Notice Card (exact Gemini card below suggestions) */}
              {showNoticeCard && (
                <div className="rounded-2xl bg-[#F8FAFD] px-5 py-4 flex items-start gap-4">
                  <ShieldAlert className="w-5 h-5 text-[#1F1F1F] shrink-0 mt-0.5 stroke-[1.75]" />
                  <div className="text-[13px] text-[#444746] leading-relaxed space-y-2.5">
                    <p>
                      Các câu trả lời được tra cứu trực tiếp từ tài liệu nội bộ đã nạp vào hệ thống
                      (RAG). Không nhập thông tin mật ngoài phạm vi cho phép và luôn kiểm tra trích
                      dẫn nguồn đi kèm.
                    </p>
                    <div className="flex items-center gap-5 font-medium text-[#0B57D0]">
                      <button
                        type="button"
                        onClick={onOpenSettingsDrawer}
                        className="hover:underline"
                      >
                        Cấu hình RAG
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowNoticeCard(false)}
                        className="hover:underline"
                      >
                        Đóng
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="py-6 space-y-7">
              {messages.map((msg, idx) => {
                const isLastAssistant =
                  msg.role === 'assistant' && idx === messages.length - 1;
                const prevMsg = idx > 0 ? messages[idx - 1] : null;
                const userQuery = prevMsg?.role === 'user' ? prevMsg.content : undefined;
                return (
                  <div key={msg.id} className="flex gap-4 items-start">
                    {msg.role === 'user' ? (
                      <div className="w-8 h-8 rounded-full bg-[#E1E6EE] text-[#444746] flex items-center justify-center shrink-0 mt-0.5">
                        <User className="w-4 h-4" />
                      </div>
                    ) : (
                      <div className="w-8 h-8 rounded-full bg-gradient-to-br from-[#4285F4] via-[#9B72CB] to-[#D96570] text-white flex items-center justify-center shrink-0 mt-0.5 text-sm font-bold">
                        ✦
                      </div>
                    )}

                    <div className="flex-1 min-w-0">
                      {msg.role === 'user' ? (
                        <div className="inline-flex flex-col gap-1.5 rounded-3xl bg-[#F0F4F9] px-5 py-3 text-[15px] text-[#1F1F1F] leading-relaxed">
                          {msg.attachmentName && (
                            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#0B57D0]">
                              <FileSpreadsheet className="w-3.5 h-3.5" />
                              {msg.attachmentName}
                            </span>
                          )}
                          <span>{msg.content}</span>
                        </div>
                      ) : (
                        <div className="text-[15px] text-[#1F1F1F]">
                          {msg.analytics && (
                            <RevenueChartPanel
                              analytics={msg.analytics}
                              query={userQuery}
                              narrative={msg.content}
                              sessionId={sessionId}
                              isStreaming={isLastAssistant && isStreaming}
                              department={user?.department || undefined}
                              preparedBy={user?.full_name || undefined}
                            />
                          )}

                          {msg.error ? (
                            <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
                              ⚠️ {msg.error}
                            </div>
                          ) : !msg.content && !msg.analytics && isLastAssistant && isStreaming ? (
                            <div className="text-[#5F6368] text-sm italic">
                              Đang phân tích dữ liệu và tra cứu tri thức nội bộ...
                            </div>
                          ) : (
                            <div className="markdown-body">
                              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                {msg.content + (isLastAssistant && isStreaming ? ' ▌' : '')}
                              </ReactMarkdown>
                            </div>
                          )}

                          {msg.citations && msg.citations.length > 0 && (
                            <CitationsBlock citations={msg.citations} />
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Bottom Gemini Pill Input Bar */}
      <div className="shrink-0 bg-white px-5 pt-2 pb-3">
        <form onSubmit={(e) => void handleSubmit(e)} className="max-w-[830px] mx-auto w-full">
          {/* Input ẩn cho tệp doanh thu .xlsx/.csv */}
          <input
            ref={datasetInputRef}
            type="file"
            accept=".xlsx,.xls,.csv"
            onChange={(e) => void handleDatasetFileChange(e)}
            className="hidden"
          />

          {/* Thông báo lỗi tải tệp nếu có */}
          {datasetError && (
            <div className="mb-2 rounded-2xl border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700 flex items-center justify-between gap-2">
              <span>⚠️ {datasetError}</span>
            </div>
          )}

          {/* Thanh hiển thị tệp doanh thu đang đính kèm + gợi ý câu hỏi nhanh */}
          {attachedDataset && (
            <div className="mb-2.5 rounded-2xl border border-[#D3E3FD] bg-[#F8FAFD] px-4 py-2.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E8F0FE] text-[#0B57D0] px-2.5 py-1 font-semibold">
                    <FileSpreadsheet className="w-3.5 h-3.5" />
                    {attachedDataset.file_name}
                  </span>
                  <span className="text-[#444746]">
                    {attachedDataset.row_count.toLocaleString('vi-VN')} dòng •{' '}
                    {attachedDataset.primary_metric_label || 'Tổng'}:{' '}
                    <strong className="text-[#1F1F1F]">
                      {attachedDataset.formatted_total_revenue}
                    </strong>
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => void onRemoveDataset()}
                  title="Gỡ tệp dữ liệu khỏi phiên chat"
                  className="p-1 rounded-full text-[#5F6368] hover:bg-[#E1E3E1] hover:text-[#1F1F1F] transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {attachedDataset.suggested_questions.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {attachedDataset.suggested_questions.map((q, idx) => (
                    <button
                      key={idx}
                      type="button"
                      disabled={isStreaming}
                      onClick={() => void onSendMessage(q, ragConfig)}
                      className="text-left text-[11px] rounded-full border border-[#D3E3FD] bg-white hover:bg-[#E8F0FE] text-[#0B57D0] px-3 py-1 transition-colors disabled:opacity-50"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="flex items-center gap-2 rounded-full bg-[#F0F4F9] focus-within:bg-[#E9EEF6] px-6 py-3.5 transition-colors">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isStreaming}
              placeholder={
                attachedDataset
                  ? `Đặt câu hỏi phân tích cho "${attachedDataset.file_name}" (hoặc hỏi quy chế nội bộ)...`
                  : 'Nhập câu hỏi hoặc đính kèm tệp doanh thu (.xlsx, .csv)...'
              }
              className="flex-1 bg-transparent text-[15px] text-[#1F1F1F] placeholder:text-[#5F6368] focus:outline-none disabled:opacity-60"
            />

            <button
              type="button"
              onClick={() => datasetInputRef.current?.click()}
              disabled={uploadingDataset || isStreaming}
              title="Đính kèm tệp dữ liệu doanh thu (.xlsx, .csv) để phân tích & vẽ biểu đồ"
              className={`p-2 rounded-full transition-colors ${
                attachedDataset
                  ? 'bg-[#D3E3FD] text-[#0B57D0] hover:bg-[#C2D7FC]'
                  : 'text-[#444746] hover:bg-[#DDE3EA]'
              } disabled:opacity-50`}
            >
              {uploadingDataset ? (
                <Loader2 className="w-5 h-5 animate-spin" />
              ) : (
                <FileSpreadsheet className="w-5 h-5 stroke-[1.75]" />
              )}
            </button>

            <button
              type="button"
              onClick={onOpenKnowledgeDrawer}
              title="Nạp thêm tài liệu vào Cơ sở Tri thức"
              className="p-2 rounded-full text-[#444746] hover:bg-[#DDE3EA] transition-colors"
            >
              <ImagePlus className="w-5 h-5 stroke-[1.75]" />
            </button>

            {isStreaming ? (
              <button
                type="button"
                onClick={onStopStreaming}
                title="Dừng trả lời"
                className="p-2 rounded-full bg-[#1F1F1F] text-white hover:bg-black transition-colors"
              >
                <Square className="w-4 h-4 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                title="Gửi câu hỏi"
                className={`p-2 rounded-full transition-colors ${
                  input.trim()
                    ? 'text-[#0B57D0] hover:bg-[#D3E3FD]'
                    : 'text-[#8E918F] cursor-default'
                }`}
              >
                <SendHorizontal className="w-5 h-5 stroke-[1.75]" />
              </button>
            )}
          </div>

          <p className="text-center text-[11px] text-[#5F6368] mt-2.5">
            Trợ lý AI Nội bộ có thể hiển thị thông tin chưa chính xác, vui lòng kiểm tra lại trích
            dẫn nguồn tài liệu.
          </p>
        </form>
      </div>
    </div>
  );
};
