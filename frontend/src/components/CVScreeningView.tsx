import React, { useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileText,
  FileUp,
  Loader2,
  Trash2,
  Video,
  X,
  XCircle,
} from 'lucide-react';
import type { BatchCVScreeningResponse, CVScreeningResult, ScreeningCriteria } from '../types/api';

interface CVScreeningViewProps {
  criteria: ScreeningCriteria;
  batchResults: BatchCVScreeningResponse | null;
  loading: boolean;
  onScreenBatch: (files: File[]) => Promise<{ ok: boolean; error?: string }>;
  onScreenText: (cvText: string, fileName: string) => Promise<{ ok: boolean; error?: string }>;
  onInviteToInterview?: (result: CVScreeningResult) => void;
}

function ensureHttps(url: string): string {
  return url.startsWith('http://') || url.startsWith('https://') ? url : `https://${url}`;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getRatingBadgeClass(rating: string): string {
  switch (rating) {
    case 'STRONG_FIT':
      return 'bg-emerald-100 text-emerald-800 border border-emerald-200';
    case 'POTENTIAL_FIT':
      return 'bg-blue-100 text-blue-800 border border-blue-200';
    case 'BORDERLINE':
      return 'bg-amber-100 text-amber-800 border border-amber-200';
    default:
      return 'bg-red-100 text-red-800 border border-red-200';
  }
}

/**
 * Tách bản tóm tắt HR thành các đoạn/ý rõ ràng để không bị dính liền thành 1 khối chữ khó đọc.
 */
function parseSummaryParagraphs(raw?: string): string[] {
  if (!raw || !raw.trim()) return [];
  const cleaned = raw.replace(/\r\n/g, '\n').trim();

  // Nếu đã có xuống dòng rõ ràng, tách theo dòng/đoạn
  const byLines = cleaned
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (byLines.length > 1) {
    return byLines;
  }

  // Nếu chỉ là 1 khối văn bản dài dính liền, tách thông minh theo dấu kết thúc câu
  const sentences = cleaned
    .split(/(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9•\-–])/)
    .map((s) => s.trim())
    .filter(Boolean);

  return sentences.length > 1 ? sentences : [cleaned];
}

function CandidateCard({
  result,
  rank,
  defaultOpen,
  onInviteToInterview,
}: {
  result: CVScreeningResult;
  rank: number;
  defaultOpen: boolean;
  onInviteToInterview?: (result: CVScreeningResult) => void;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const info = result.candidate_info || {};
  const name = info.full_name || `Ứng viên #${rank}`;
  const fileName = result.metadata?.file_name || '';
  const summaryItems = parseSummaryParagraphs(result.executive_summary);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white overflow-hidden shadow-sm">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-left hover:bg-slate-50 transition-colors"
      >
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="font-bold text-slate-900 text-sm">
            #{rank}. {name}
          </span>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700">
            {result.overall_score}/100
          </span>
          <span
            className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${getRatingBadgeClass(result.match_rating)}`}
          >
            {result.match_rating}
          </span>
          <span
            className={`inline-flex items-center gap-1 text-xs font-semibold ${
              result.is_passed ? 'text-emerald-700' : 'text-red-700'
            }`}
          >
            {result.is_passed ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5" /> ĐẠT
              </>
            ) : (
              <>
                <XCircle className="w-3.5 h-3.5" /> CHƯA ĐẠT
              </>
            )}
          </span>
          {fileName && <span className="text-xs text-slate-400">({fileName})</span>}
        </div>
        {open ? (
          <ChevronDown className="w-4 h-4 text-slate-500" />
        ) : (
          <ChevronRight className="w-4 h-4 text-slate-500" />
        )}
      </button>

      {open && (
        <div className="px-5 pb-5 pt-3.5 border-t border-slate-100 space-y-4">
          {/* Contact info */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
              <span className="text-slate-500">Email: </span>
              <code className="font-semibold text-slate-800">{info.email || 'Không có'}</code>
            </div>
            <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
              <span className="text-slate-500">Điện thoại: </span>
              <code className="font-semibold text-slate-800">{info.phone || 'Không có'}</code>
            </div>
            <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
              <span className="text-slate-500">Địa điểm: </span>
              <code className="font-semibold text-slate-800">{info.location || 'Không có'}</code>
            </div>
          </div>

          {info.links && info.links.length > 0 && (
            <div className="text-xs text-slate-600 flex flex-wrap items-center gap-2">
              <span>🔗 Liên kết:</span>
              {info.links.map((link, i) => (
                <a
                  key={i}
                  href={ensureHttps(link)}
                  target="_blank"
                  rel="noreferrer"
                  className="text-blue-600 hover:underline"
                >
                  {link}
                </a>
              ))}
            </div>
          )}

          {/* Executive Summary - formatted clearly with separated paragraphs/bullets */}
          <div className="rounded-xl bg-emerald-50/40 border border-emerald-200/80 border-l-4 border-l-emerald-500 p-4">
            <div className="font-bold text-emerald-900 text-sm mb-2.5">
              📋 Bản tóm tắt dành cho HR Tuyển dụng
            </div>
            {summaryItems.length > 1 ? (
              <ul className="space-y-2 text-sm text-slate-800 leading-relaxed">
                {summaryItems.map((item, i) => (
                  <li key={i} className="flex items-start gap-2.5">
                    <span className="mt-2 w-1.5 h-1.5 rounded-full bg-emerald-600 shrink-0" />
                    <div className="markdown-body flex-1">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {item.replace(/^[-•*]\s+/, '')}
                      </ReactMarkdown>
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="markdown-body text-sm text-slate-800 leading-relaxed">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {summaryItems[0] || 'Chưa có bản tóm tắt.'}
                </ReactMarkdown>
              </div>
            )}
          </div>

          {/* Strengths vs Missing */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            <div className="rounded-xl border border-blue-100 bg-blue-50/20 p-3.5">
              <h4 className="font-semibold text-slate-800 text-sm mb-2">
                🌟 Điểm mạnh & Khớp tiêu chí
              </h4>
              {result.key_strengths?.length ? (
                <div className="space-y-1.5">
                  {result.key_strengths.map((s, i) => (
                    <div
                      key={i}
                      className="rounded-lg bg-blue-50 border-l-4 border-blue-500 px-3 py-2 text-xs text-blue-950 leading-relaxed"
                    >
                      ✓ {s}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-400">Chưa có điểm mạnh nổi bật.</p>
              )}
            </div>

            <div className="rounded-xl border border-red-100 bg-red-50/20 p-3.5">
              <h4 className="font-semibold text-slate-800 text-sm mb-2">
                ⚠️ Điểm còn thiếu / Chưa rõ
              </h4>
              {result.missing_or_unclear_points?.length ? (
                <div className="space-y-1.5">
                  {result.missing_or_unclear_points.map((m, i) => (
                    <div
                      key={i}
                      className="rounded-lg bg-red-50 border-l-4 border-red-500 px-3 py-2 text-xs text-red-950 leading-relaxed"
                    >
                      ✗ {m}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-400">Không có thiếu sót lớn.</p>
              )}
            </div>
          </div>

          {/* Criteria Evaluation Table */}
          <div>
            <h4 className="font-semibold text-slate-800 text-sm mb-2">
              ⚖️ Bảng điểm chi tiết từng tiêu chí
            </h4>
            <div className="overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2.5">Tiêu chí</th>
                    <th className="px-3 py-2.5">Loại</th>
                    <th className="px-3 py-2.5">Điểm</th>
                    <th className="px-3 py-2.5">Kết quả</th>
                    <th className="px-3 py-2.5">Bằng chứng từ CV</th>
                    <th className="px-3 py-2.5">Lý giải</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(result.criteria_evaluations || []).map((ev, i) => (
                    <tr key={i} className="hover:bg-slate-50/70">
                      <td className="px-3 py-2 font-medium text-slate-900">{ev.criterion_name}</td>
                      <td className="px-3 py-2 text-slate-600">{ev.criterion_type}</td>
                      <td className="px-3 py-2 font-semibold">{ev.score}/100</td>
                      <td className="px-3 py-2 whitespace-nowrap">
                        {ev.matched ? '✅ Đạt' : '❌ Không'}
                      </td>
                      <td className="px-3 py-2 text-slate-700 leading-relaxed">{ev.evidence}</td>
                      <td className="px-3 py-2 text-slate-600 leading-relaxed">{ev.reasoning}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Interview Questions */}
          <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <h4 className="font-semibold text-slate-800 text-sm">
                🎙️ Gợi ý Câu hỏi Phỏng vấn
              </h4>
              {onInviteToInterview && (
                <button
                  type="button"
                  onClick={() => onInviteToInterview(result)}
                  className="inline-flex items-center gap-1.5 rounded-full bg-[#0B57D0] hover:bg-[#0842A0] text-white px-3 py-1.5 text-xs font-semibold transition-colors"
                >
                  <Video className="w-3.5 h-3.5" />
                  <span>Mời phỏng vấn AI</span>
                </button>
              )}
            </div>
            {result.interview_questions?.length ? (
              <ol className="list-decimal list-inside space-y-1.5 text-sm text-slate-700">
                {result.interview_questions.map((q, i) => (
                  <li key={i} className="leading-relaxed">
                    {q}
                  </li>
                ))}
              </ol>
            ) : (
              <p className="text-xs text-slate-400">Không có câu hỏi gợi ý bổ sung.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export const CVScreeningView: React.FC<CVScreeningViewProps> = ({
  criteria,
  batchResults,
  loading,
  onScreenBatch,
  onScreenText,
  onInviteToInterview,
}) => {
  const [activeTab, setActiveTab] = useState<'batch' | 'text'>('batch');
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [rawCvText, setRawCvText] = useState('');
  const [candidateLabel, setCandidateLabel] = useState('CV_Ung_Vien.txt');
  const [feedback, setFeedback] = useState<{ type: 'ok' | 'err' | 'warn'; text: string } | null>(
    null
  );
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const addFiles = (incoming: File[]) => {
    if (!incoming.length) return;
    setSelectedFiles((prev) => {
      const existingKeys = new Set(prev.map((f) => `${f.name}-${f.size}`));
      const uniqueNew = incoming.filter((f) => !existingKeys.has(`${f.name}-${f.size}`));
      return [...prev, ...uniqueNew];
    });
    setFeedback(null);
  };

  const removeFileAt = (index: number) => {
    setSelectedFiles((prev) => prev.filter((_, idx) => idx !== index));
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const clearAllFiles = () => {
    setSelectedFiles([]);
    setFeedback(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleBatchSubmit = async () => {
    if (!selectedFiles.length) return;
    setFeedback(null);
    const res = await onScreenBatch(selectedFiles);
    if (res.ok) {
      setFeedback({
        type: 'ok',
        text: `✅ Đã sàng lọc hoàn tất ${selectedFiles.length} hồ sơ CV!`,
      });
    } else {
      setFeedback({ type: 'err', text: res.error || 'Lỗi khi sàng lọc hàng loạt.' });
    }
  };

  const handleTextSubmit = async () => {
    if (!rawCvText.trim()) {
      setFeedback({
        type: 'warn',
        text: 'Vui lòng nhập nội dung văn bản CV trước khi sàng lọc.',
      });
      return;
    }
    setFeedback(null);
    const res = await onScreenText(rawCvText, candidateLabel.trim() || 'CV_Ung_Vien.txt');
    if (res.ok) {
      setFeedback({ type: 'ok', text: '✅ Đã sàng lọc hoàn tất hồ sơ!' });
    } else {
      setFeedback({ type: 'err', text: res.error || 'Lỗi khi sàng lọc CV.' });
    }
  };

  return (
    <div className="min-h-screen bg-[#F8FAFD] px-5 py-5">
      <div className="max-w-[1360px] mx-auto space-y-4">
        {/* Compact Header + Criteria Bar */}
        <div className="rounded-2xl border border-slate-200 bg-white px-5 py-4 shadow-sm flex flex-col gap-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h1 className="text-2xl font-bold text-[#1E3A8A]">
                📋 Sàng lọc Hồ sơ CV Tuyển dụng
              </h1>
              <p className="text-slate-500 text-sm mt-0.5">
                Trích xuất hồ sơ, đối chiếu tiêu chí có trọng số, kiểm soát <b>chống ảo giác</b> và
                sinh câu hỏi phỏng vấn cho HR.
              </p>
            </div>
            <div className="inline-flex items-center gap-2 rounded-full bg-blue-50 border border-blue-200 px-3.5 py-1.5 text-xs font-semibold text-blue-900">
              <span>🎯 {criteria.job_title}</span>
              <span className="text-blue-400">•</span>
              <span>≥ {criteria.min_total_experience_years} năm KN</span>
              <span className="text-blue-400">•</span>
              <span>Đạt ≥ {criteria.passing_score}/100</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="font-semibold text-slate-600 mr-1">Kỹ năng bắt buộc:</span>
            {criteria.required_skills.length > 0 ? (
              criteria.required_skills.map((skill) => (
                <span
                  key={skill}
                  className="rounded-full bg-[#F0F4F9] border border-[#D3E3FD] px-2.5 py-0.5 font-medium text-[#0B57D0]"
                >
                  {skill}
                </span>
              ))
            ) : (
              <span className="text-slate-400">Chưa thiết lập</span>
            )}
          </div>
        </div>

        {/* Upload / Paste Card */}
        <div className="rounded-2xl border border-slate-200 bg-white overflow-hidden shadow-sm">
          <div className="flex border-b border-slate-200 bg-slate-50/80">
            <button
              type="button"
              onClick={() => {
                setActiveTab('batch');
                setFeedback(null);
              }}
              className={`flex-1 px-4 py-2.5 text-sm font-semibold transition-colors ${
                activeTab === 'batch'
                  ? 'bg-white text-[#0B57D0] border-b-2 border-[#0B57D0]'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              📁 Tải lên nhiều tệp CV (Batch)
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveTab('text');
                setFeedback(null);
              }}
              className={`flex-1 px-4 py-2.5 text-sm font-semibold transition-colors ${
                activeTab === 'text'
                  ? 'bg-white text-[#0B57D0] border-b-2 border-[#0B57D0]'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              ✍️ Dán nội dung văn bản CV
            </button>
          </div>

          <div className="p-4 space-y-3.5">
            {activeTab === 'batch' ? (
              <>
                <label
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    addFiles(Array.from(e.dataTransfer.files || []));
                  }}
                  className={`flex flex-col sm:flex-row items-center justify-center gap-3 rounded-xl border-2 border-dashed px-5 py-6 cursor-pointer transition-colors ${
                    isDragging
                      ? 'border-[#0B57D0] bg-blue-50/70'
                      : 'border-slate-300 bg-slate-50/60 hover:border-blue-400 hover:bg-blue-50/30'
                  }`}
                >
                  <FileUp className="w-7 h-7 text-[#0B57D0] shrink-0" />
                  <div className="text-center sm:text-left">
                    <div className="text-sm font-semibold text-slate-800">
                      Kéo thả hoặc bấm để chọn tệp CV ứng viên (.pdf, .docx, .txt, .md)
                    </div>
                    <div className="text-xs text-slate-500 mt-0.5">
                      Hỗ trợ chọn nhiều file cùng lúc hoặc thêm nhiều đợt, tự động chấm điểm & xếp
                      hạng.
                    </div>
                  </div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept=".pdf,.docx,.txt,.md"
                    onChange={(e) => {
                      addFiles(Array.from(e.target.files || []));
                      e.target.value = '';
                    }}
                    className="hidden"
                  />
                </label>

                {selectedFiles.length > 0 && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-slate-600">
                        Đã chọn <b>{selectedFiles.length} tệp CV</b> sẵn sàng phân tích
                      </span>
                      <button
                        type="button"
                        onClick={clearAllFiles}
                        disabled={loading}
                        className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold text-red-600 hover:bg-red-50 disabled:opacity-50 transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>Xóa tất cả</span>
                      </button>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                      {selectedFiles.map((f, idx) => (
                        <div
                          key={`${f.name}-${f.size}-${idx}`}
                          className="flex items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <FileText className="w-4 h-4 text-[#0B57D0] shrink-0" />
                            <div className="min-w-0">
                              <div className="font-medium text-slate-800 truncate" title={f.name}>
                                {f.name}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                {formatFileSize(f.size)}
                              </div>
                            </div>
                          </div>
                          <button
                            type="button"
                            disabled={loading}
                            onClick={() => removeFileAt(idx)}
                            title={`Xóa tệp ${f.name}`}
                            aria-label={`Xóa tệp ${f.name}`}
                            className="p-1 rounded-full text-slate-400 hover:text-red-600 hover:bg-red-50 disabled:opacity-50 transition-colors shrink-0"
                          >
                            <X className="w-4 h-4" />
                          </button>
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void handleBatchSubmit()}
                      className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0B57D0] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#0842A0] disabled:opacity-50 transition-colors"
                    >
                      {loading ? (
                        <>
                          <Loader2 className="w-4 h-4 animate-spin" />
                          <span>Đang phân tích, trích xuất và đối chiếu tiêu chí...</span>
                        </>
                      ) : (
                        <span>🚀 Bắt đầu Sàng lọc Hàng loạt ({selectedFiles.length} CV)</span>
                      )}
                    </button>
                  </div>
                )}
              </>
            ) : (
              <div className="space-y-3">
                <div className="grid grid-cols-1 lg:grid-cols-4 gap-3">
                  <div className="lg:col-span-3">
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Dán nội dung văn bản CV vào đây:
                    </label>
                    <textarea
                      rows={7}
                      value={rawCvText}
                      onChange={(e) => setRawCvText(e.target.value)}
                      placeholder="Dán toàn bộ nội dung CV ứng viên bao gồm kỹ năng, kinh nghiệm, học vấn..."
                      className="w-full rounded-xl border border-slate-300 p-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
                    />
                  </div>
                  <div className="flex flex-col justify-between gap-3">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">
                        Tên tệp/Nhãn ứng viên:
                      </label>
                      <input
                        type="text"
                        value={candidateLabel}
                        onChange={(e) => setCandidateLabel(e.target.value)}
                        className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
                      />
                    </div>
                    <div className="space-y-2">
                      {rawCvText && (
                        <button
                          type="button"
                          onClick={() => setRawCvText('')}
                          className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-100"
                        >
                          Xóa nội dung đã dán
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={loading}
                        onClick={() => void handleTextSubmit()}
                        className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0B57D0] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#0842A0] disabled:opacity-50 transition-colors"
                      >
                        {loading ? (
                          <>
                            <Loader2 className="w-4 h-4 animate-spin" />
                            <span>Đang đánh giá...</span>
                          </>
                        ) : (
                          <span>🚀 Sàng lọc CV này</span>
                        )}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {feedback && (
              <div
                className={`rounded-xl px-4 py-2.5 text-sm border ${
                  feedback.type === 'ok'
                    ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                    : feedback.type === 'warn'
                    ? 'bg-amber-50 text-amber-800 border-amber-200'
                    : 'bg-red-50 text-red-800 border-red-200'
                }`}
              >
                {feedback.text}
              </div>
            )}
          </div>
        </div>

        {/* Results Dashboard */}
        {batchResults && batchResults.results?.length > 0 && (
          <div className="space-y-4">
            {/* 4 Metrics */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3.5 shadow-sm">
                <div className="text-xs text-slate-500">📄 Tổng số CV</div>
                <div className="text-2xl font-bold text-slate-900 mt-0.5">
                  {batchResults.total_cvs}
                </div>
              </div>
              <div className="rounded-2xl border border-emerald-200 bg-emerald-50/60 px-4 py-3.5 shadow-sm">
                <div className="text-xs text-emerald-700">✅ Đạt yêu cầu</div>
                <div className="text-2xl font-bold text-emerald-800 mt-0.5">
                  {batchResults.pass_count}
                </div>
              </div>
              <div className="rounded-2xl border border-red-200 bg-red-50/60 px-4 py-3.5 shadow-sm">
                <div className="text-xs text-red-700">❌ Chưa đạt</div>
                <div className="text-2xl font-bold text-red-800 mt-0.5">
                  {batchResults.fail_count}
                </div>
              </div>
              <div className="rounded-2xl border border-blue-200 bg-blue-50/60 px-4 py-3.5 shadow-sm">
                <div className="text-xs text-blue-700">⭐ Điểm trung bình</div>
                <div className="text-2xl font-bold text-blue-800 mt-0.5">
                  {batchResults.average_score}/100
                </div>
              </div>
            </div>

            {/* Ranking Overview Table */}
            <div className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-100 font-bold text-sm text-slate-900">
                📊 Bảng Xếp hạng Ứng viên
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                    <tr>
                      <th className="px-4 py-2.5">Thứ hạng</th>
                      <th className="px-4 py-2.5">Ứng viên</th>
                      <th className="px-4 py-2.5">Điểm số</th>
                      <th className="px-4 py-2.5">Xếp loại</th>
                      <th className="px-4 py-2.5">Xét tuyển</th>
                      <th className="px-4 py-2.5">Email</th>
                      <th className="px-4 py-2.5">SĐT</th>
                      <th className="px-4 py-2.5">Tên file</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {batchResults.results.map((r, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        <td className="px-4 py-2.5 font-bold text-slate-900">#{idx + 1}</td>
                        <td className="px-4 py-2.5 font-medium text-slate-900">
                          {r.candidate_info?.full_name || 'Chưa rõ họ tên'}
                        </td>
                        <td className="px-4 py-2.5 font-semibold">{r.overall_score}/100</td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`px-2 py-0.5 rounded-full font-bold ${getRatingBadgeClass(r.match_rating)}`}
                          >
                            {r.match_rating}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 whitespace-nowrap">
                          {r.is_passed ? '✅ ĐẠT' : '❌ CHƯA ĐẠT'}
                        </td>
                        <td className="px-4 py-2.5 text-slate-600">
                          {r.candidate_info?.email || '—'}
                        </td>
                        <td className="px-4 py-2.5 text-slate-600">
                          {r.candidate_info?.phone || '—'}
                        </td>
                        <td className="px-4 py-2.5 text-slate-500">
                          {r.metadata?.file_name || '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Detailed Candidate Cards */}
            <div className="space-y-3">
              <h3 className="text-base font-bold text-slate-900">📑 Chi tiết Từng Ứng viên</h3>
              {batchResults.results.map((r, idx) => (
                <CandidateCard
                  key={idx}
                  result={r}
                  rank={idx + 1}
                  defaultOpen={idx === 0}
                  onInviteToInterview={onInviteToInterview}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
