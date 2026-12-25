import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  GridLayout,
  LiveKitRoom,
  ParticipantTile,
  RoomAudioRenderer,
  useTracks,
} from '@livekit/components-react';
import '@livekit/components-styles';
import { Track } from 'livekit-client';
import {
  AlertTriangle,
  Bot,
  Captions,
  CheckCircle2,
  Download,
  FileCheck2,
  Loader2,
  MessageSquareText,
  Mic,
  MicOff,
  PhoneOff,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  User,
  Video,
  VideoOff,
  Volume2,
} from 'lucide-react';
import { useProctoringMonitor } from '../hooks/useProctoringMonitor';
import { useSpeechInterview } from '../hooks/useSpeechInterview';
import {
  buildInterviewWsUrl,
  endInterviewRoom,
  leaveInterviewRoom,
  startInterviewRoom,
  submitProctoringEvent,
} from '../services/api';
import type {
  InterviewReport,
  JoinRoomTokenResponse,
  LiveEvaluationState,
  ProctoringEvent,
  TranscriptEntry,
} from '../types/api';

interface InterviewRoomProps {
  roomId: string;
  token: string;
  joinInfo: JoinRoomTokenResponse;
  onExit?: () => void;
}

function LiveKitStageInner({
  mode,
  isAiSpeaking,
}: {
  mode: JoinRoomTokenResponse['mode'];
  isAiSpeaking: boolean;
}) {
  const tracks = useTracks(
    [
      { source: Track.Source.Camera, withPlaceholder: true },
      { source: Track.Source.ScreenShare, withPlaceholder: false },
    ],
    { onlySubscribed: false }
  );

  return (
    <div className="relative w-full h-full flex flex-col">
      <div className="flex-1 min-h-0">
        <GridLayout tracks={tracks} style={{ height: '100%' }}>
          <ParticipantTile />
        </GridLayout>
      </div>
      {mode === 'ai_interviewer' && (
        <div className="absolute top-3 right-3 flex items-center gap-2 rounded-full bg-[#1F242D]/90 border border-white/15 px-3 py-1.5 text-xs text-white shadow-lg">
          <Bot className={`w-4 h-4 ${isAiSpeaking ? 'text-emerald-400 animate-pulse' : 'text-blue-300'}`} />
          <span>{isAiSpeaking ? 'AI đang đặt câu hỏi...' : 'AI Interviewer đang lắng nghe'}</span>
        </div>
      )}
      <RoomAudioRenderer />
    </div>
  );
}

function getRatingMeta(rating: string): { label: string; cls: string } {
  switch (rating) {
    case 'STRONG_FIT':
      return { label: 'RẤT PHÙ HỢP (STRONG FIT)', cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-400/40' };
    case 'POTENTIAL_FIT':
      return { label: 'PHÙ HỢP (POTENTIAL FIT)', cls: 'bg-blue-500/20 text-blue-300 border-blue-400/40' };
    case 'BORDERLINE':
      return { label: 'CÂN NHẮC (BORDERLINE)', cls: 'bg-amber-500/20 text-amber-300 border-amber-400/40' };
    default:
      return { label: 'CHƯA ĐẠT (NOT FIT)', cls: 'bg-red-500/20 text-red-300 border-red-400/40' };
  }
}

function getRecMeta(rec: string): { label: string; cls: string } {
  switch (rec) {
    case 'HIRE':
      return { label: 'ĐỀ XUẤT TUYỂN (HIRE)', cls: 'bg-emerald-100 text-emerald-800 border-emerald-300' };
    case 'CONSIDER':
      return { label: 'CÂN NHẮC THÊM (CONSIDER)', cls: 'bg-amber-100 text-amber-800 border-amber-300' };
    default:
      return { label: 'CHƯA PHÙ HỢP (NO HIRE)', cls: 'bg-red-100 text-red-800 border-red-300' };
  }
}

export const InterviewRoom: React.FC<InterviewRoomProps> = ({
  roomId,
  token,
  joinInfo,
  onExit,
}) => {
  const isHr = joinInfo.role === 'hr';
  const [hasJoined, setHasJoined] = useState(false);
  const [consentAccepted, setConsentAccepted] = useState(true);
  const [camEnabled, setCamEnabled] = useState(true);
  const [micEnabled, setMicEnabled] = useState(true);
  const [captionsEnabled, setCaptionsEnabled] = useState(true);

  const [roomStatus, setRoomStatus] = useState(joinInfo.status);
  const [transcripts, setTranscripts] = useState<TranscriptEntry[]>(joinInfo.transcripts || []);
  const [liveEval, setLiveEval] = useState<LiveEvaluationState | null>(joinInfo.live_evaluation || null);
  const [finalReport, setFinalReport] = useState<InterviewReport | null>(joinInfo.final_report || null);
  const [currentQuestion, setCurrentQuestion] = useState<string | null>(joinInfo.current_question || null);
  const [interimCaption, setInterimCaption] = useState<{ speaker: string; text: string } | null>(null);
  const [hrTab, setHrTab] = useState<'score' | 'guide' | 'transcript' | 'integrity'>('score');
  const [proctoringEvents, setProctoringEvents] = useState<ProctoringEvent[]>([]);
  const [latestAlertBanner, setLatestAlertBanner] = useState<ProctoringEvent | null>(null);
  const [textDraft, setTextDraft] = useState('');
  const [wsConnected, setWsConnected] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [endingBusy, setEndingBusy] = useState(false);
  const [hasLeftRoom, setHasLeftRoom] = useState(false);
  const [tabWarningModal, setTabWarningModal] = useState<{ count: number; max: number } | null>(null);
  const [terminatedReason, setTerminatedReason] = useState<string | null>(null);
  const [participantLeftBanner, setParticipantLeftBanner] = useState<string | null>(null);
  const [completionBanner, setCompletionBanner] = useState<string | null>(null);
  const [mediaNotice, setMediaNotice] = useState<string | null>(null);

  const videoStageRef = useRef<HTMLDivElement | null>(null);
  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const lastSpokenAiIdRef = useRef<string | null>(null);
  const transcriptBottomRef = useRef<HTMLDivElement | null>(null);

  const sendWsPayload = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  const terminateDueToTabSwitchRef = useRef<(maxWarnings: number) => void>(() => undefined);

  const proctoring = useProctoringMonitor({
    active: hasJoined && roomStatus !== 'completed' && !hasLeftRoom && !terminatedReason,
    role: joinInfo.role,
    camEnabled,
    videoStageRef,
    localVideoRef,
    maxTabWarnings: 2,
    onEmitEvent: (ev) => {
      sendWsPayload({
        type: 'proctoring_event',
        ...ev,
      });
    },
    onTabSwitchViolation: (count, max) => {
      if (count <= max) {
        setTabWarningModal({ count, max });
      } else {
        setTabWarningModal(null);
        terminateDueToTabSwitchRef.current(max);
      }
    },
  });

  const speech = useSpeechInterview({
    enabled: hasJoined && micEnabled && roomStatus !== 'completed',
    serverSttAvailable: Boolean(joinInfo.server_stt_available),
    onInterimText: (text) => {
      if (!text) {
        setInterimCaption(null);
        return;
      }
      setInterimCaption({ speaker: isHr ? 'hr' : 'candidate', text });
      sendWsPayload({ type: 'transcript_interim', text });
    },
    onFinalText: (text) => {
      setInterimCaption(null);
      sendWsPayload({
        type: 'transcript_final',
        text,
        speaker: isHr ? 'hr' : 'candidate',
      });
    },
  });

  // Preview & local fallback camera stream (tắt khi dùng LiveKit room để không tranh thiết bị)
  const useLiveKit = Boolean(
    hasJoined && joinInfo.livekit_configured && joinInfo.livekit_url && joinInfo.livekit_token
  );

  useEffect(() => {
    if (useLiveKit) {
      if (localStreamRef.current) {
        localStreamRef.current.getTracks().forEach((t) => t.stop());
        localStreamRef.current = null;
      }
      return;
    }

    let cancelled = false;
    async function initLocalPreview() {
      if (!camEnabled) {
        if (localStreamRef.current) {
          localStreamRef.current.getTracks().forEach((t) => t.stop());
          localStreamRef.current = null;
        }
        return;
      }
      if (!navigator.mediaDevices?.getUserMedia) {
        setMediaNotice('Trình duyệt không hỗ trợ camera trực tiếp; bạn vẫn có thể chat & dùng transcript.');
        return;
      }
      try {
        // Chỉ mở video cho khung xem trước (thẻ <video muted>), không mở trùng luồng micro với STT
        const stream = await navigator.mediaDevices.getUserMedia({
          video: camEnabled,
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        if (localStreamRef.current) {
          localStreamRef.current.getTracks().forEach((t) => t.stop());
        }
        localStreamRef.current = stream;
        if (localVideoRef.current) {
          localVideoRef.current.srcObject = stream;
        }
        setMediaNotice(null);
      } catch {
        setMediaNotice('Chưa cấp quyền Camera (hoặc thiết bị đang bận). Bạn vẫn có thể phỏng vấn qua micro/văn bản.');
      }
    }

    void initLocalPreview();
    return () => {
      cancelled = true;
    };
  }, [camEnabled, useLiveKit]);

  useEffect(() => {
    return () => {
      if (localStreamRef.current) {
        localStreamRef.current.getTracks().forEach((t) => t.stop());
        localStreamRef.current = null;
      }
    };
  }, []);

  // Đồng hồ đếm thời gian cuộc phỏng vấn
  useEffect(() => {
    if (!hasJoined || roomStatus === 'completed') return;
    const timer = window.setInterval(() => {
      setElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [hasJoined, roomStatus]);

  // Cuộn transcript xuống cuối
  useEffect(() => {
    transcriptBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [transcripts.length]);

  // Kết nối WebSocket phòng phỏng vấn
  useEffect(() => {
    if (!hasJoined) return;
    const wsUrl = buildInterviewWsUrl(roomId, token);
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = async () => {
      setWsConnected(true);
      if (joinInfo.mode === 'ai_interviewer') {
        ws.send(JSON.stringify({ type: 'ai_start' }));
      } else if (roomStatus === 'waiting') {
        await startInterviewRoom(roomId, token);
      }
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data as string) as Record<string, unknown>;
        const msgType = String(msg.type || '');
        if (msgType === 'room_state') {
          if (typeof msg.status === 'string') setRoomStatus(msg.status as JoinRoomTokenResponse['status']);
          if (Array.isArray(msg.transcripts)) setTranscripts(msg.transcripts as TranscriptEntry[]);
          if (typeof msg.current_question === 'string') setCurrentQuestion(msg.current_question);
          if (isHr && msg.live_evaluation) setLiveEval(msg.live_evaluation as LiveEvaluationState);
          if (isHr && Array.isArray(msg.proctoring_events)) {
            setProctoringEvents(msg.proctoring_events as ProctoringEvent[]);
          }
          if (isHr && msg.final_report) setFinalReport(msg.final_report as InterviewReport);
        } else if (msgType === 'transcript' && msg.entry) {
          const entry = msg.entry as TranscriptEntry;
          setInterimCaption(null);
          setTranscripts((prev) => (prev.some((x) => x.id === entry.id) ? prev : [...prev, entry]));
          if (roomStatus === 'waiting') setRoomStatus('in_progress');
        } else if (msgType === 'transcript_interim') {
          setInterimCaption({
            speaker: String(msg.speaker || 'candidate'),
            text: String(msg.text || ''),
          });
        } else if (msgType === 'evaluation_update' && isHr && msg.live_evaluation) {
          setLiveEval(msg.live_evaluation as LiveEvaluationState);
        } else if (msgType === 'proctoring_alert' && isHr) {
          const ev = msg.event as ProctoringEvent | undefined;
          if (ev) {
            setProctoringEvents((prev) => (prev.some((x) => x.id === ev.id) ? prev : [...prev, ev]));
            setLatestAlertBanner(ev);
          }
          if (msg.live_evaluation) {
            setLiveEval(msg.live_evaluation as LiveEvaluationState);
          }
        } else if (msgType === 'ai_question') {
          const qText = String(msg.text || '');
          const qEntry = msg.entry as TranscriptEntry | undefined;
          setCurrentQuestion(qText);
          const aiKey = qEntry?.id || qText;
          if (qText && lastSpokenAiIdRef.current !== aiKey) {
            lastSpokenAiIdRef.current = aiKey;
            void speech.speakAiText(qText);
          }
        } else if (msgType === 'participant_left' && isHr) {
          setParticipantLeftBanner(
            typeof msg.message === 'string' ? msg.message : 'Ứng viên đã rời phòng phỏng vấn.'
          );
        } else if (msgType === 'interview_completed') {
          setRoomStatus('completed');
          speech.stopRecognition();
          if (!isHr) {
            void proctoring.exitFullscreenSafe();
          }
          if (isHr && msg.report) {
            setFinalReport(msg.report as InterviewReport);
          } else if (typeof msg.message === 'string') {
            setCompletionBanner(msg.message);
          }
        }
      } catch {
        // Bỏ qua frame lỗi
      }
    };

    ws.onclose = () => {
      setWsConnected(false);
    };

    const pingId = window.setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'ping' }));
      }
    }, 25000);

    return () => {
      window.clearInterval(pingId);
      ws.close();
      wsRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasJoined, roomId, token]);

  const handleJoinMeeting = () => {
    if (!isHr) {
      // Gọi trực tiếp trong click handler để trình duyệt cho phép phóng to toàn màn hình (F11)
      void proctoring.enterFullscreen();
    }
    setHasJoined(true);
    if (speech.speechSupported && micEnabled) {
      speech.startRecognition();
    }
  };

  terminateDueToTabSwitchRef.current = (maxWarnings: number) => {
    const reason = `Buổi phỏng vấn đã tự động kết thúc do bạn chuyển tab vượt quá giới hạn ${maxWarnings} lần cảnh báo.`;
    setTerminatedReason(reason);
    speech.stopAiSpeaking();
    speech.stopRecognition();
    if (localStreamRef.current) {
      localStreamRef.current.getTracks().forEach((t) => t.stop());
      localStreamRef.current = null;
    }
    void proctoring.exitFullscreenSafe();
    void (async () => {
      await submitProctoringEvent(roomId, token, {
        event_type: 'tab_switch',
        severity: 'high',
        title: `Tự động kết thúc: Chuyển tab vượt quá ${maxWarnings} lần cảnh báo`,
        detail: `Hệ thống đã chấm dứt phiên phỏng vấn của ứng viên ${joinInfo.candidate_name} do chuyển tab lần thứ ${maxWarnings + 1}.`,
      });
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
      await leaveInterviewRoom(roomId, token);
    })();
  };

  const handleSendText = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = textDraft.trim();
    if (!clean || roomStatus === 'completed') return;
    sendWsPayload({
      type: isHr ? 'hr_ask_question' : 'transcript_final',
      text: clean,
      speaker: isHr ? 'hr' : 'candidate',
    });
    setTextDraft('');
  };

  const handleInjectQuestion = (question: string) => {
    if (!isHr || roomStatus === 'completed') return;
    sendWsPayload({
      type: 'hr_ask_question',
      text: question,
      speaker: 'hr',
    });
  };

  const handleEndInterview = async () => {
    if (!isHr) {
      setEndingBusy(true);
      speech.stopAiSpeaking();
      speech.stopRecognition();
      if (localStreamRef.current) {
        localStreamRef.current.getTracks().forEach((t) => t.stop());
        localStreamRef.current = null;
      }
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
      await leaveInterviewRoom(roomId, token);
      await proctoring.exitFullscreenSafe();
      setEndingBusy(false);
      if (onExit) {
        onExit();
      } else {
        setHasLeftRoom(true);
      }
      return;
    }
    setEndingBusy(true);
    sendWsPayload({ type: 'end_interview' });
    const res = await endInterviewRoom(roomId, token);
    if (res.ok && res.data) {
      setFinalReport(res.data);
      setRoomStatus('completed');
    }
    setEndingBusy(false);
  };

  const handleDownloadReport = () => {
    if (!finalReport) return;
    const lines = [
      `# Báo cáo Phỏng vấn AI — ${finalReport.candidate_name}`,
      `- Vị trí: **${finalReport.job_title}**`,
      `- Chế độ: ${finalReport.mode}`,
      `- Điểm tổng hợp: **${finalReport.overall_score}/100** (${finalReport.match_rating})`,
      `- Khuyến nghị: **${finalReport.recommendation}**`,
      '',
      `## Tóm tắt Điều hành`,
      finalReport.executive_summary,
      '',
      `## Phù hợp Văn hóa & Quy định Công ty`,
      finalReport.company_culture_fit,
      '',
      ...(finalReport.integrity
        ? [
            `## Đánh giá Trung thực & Giám sát (Anti-Cheat)`,
            `- Chỉ số trung thực: **${finalReport.integrity.integrity_score.toFixed(0)}/100** (Mức rủi ro: **${finalReport.integrity.risk_level}**)`,
            `- Tổng số cảnh báo ghi nhận: ${finalReport.integrity.total_events}`,
            ...finalReport.integrity.recent_events.map(
              (ev) => `  - [${ev.formatted_time}] (${ev.severity.toUpperCase()}) ${ev.title}: ${ev.detail}`
            ),
            '',
          ]
        : []),
      `## Điểm mạnh`,
      ...(finalReport.strengths.length ? finalReport.strengths.map((s) => `- ${s}`) : ['- Chưa ghi nhận thêm']),
      '',
      `## Điểm cần lưu ý`,
      ...(finalReport.concerns.length ? finalReport.concerns.map((c) => `- ${c}`) : ['- Không có cảnh báo đáng kể']),
      '',
      `## Chi tiết từng tiêu chí`,
      ...finalReport.criteria_scores.map(
        (c) => `- **${c.criterion_name}**: ${c.score}/100 (${c.status}) — ${c.reasoning}`
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Bao_cao_phong_van_${finalReport.room_id}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formattedClock = useMemo(() => {
    const mins = Math.floor(elapsedSec / 60);
    const secs = elapsedSec % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }, [elapsedSec]);

  // -1. Màn hình kết thúc tự động do vi phạm quy chế chuyển tab
  if (!isHr && terminatedReason) {
    return (
      <div className="min-h-screen bg-[#202124] text-white flex items-center justify-center p-4">
        <div className="max-w-md w-full bg-[#292A2D] border border-red-400/40 rounded-3xl p-8 text-center space-y-4 shadow-2xl">
          <div className="w-14 h-14 rounded-full bg-red-500/20 text-red-300 flex items-center justify-center mx-auto">
            <ShieldAlert className="w-7 h-7" />
          </div>
          <h1 className="text-xl font-semibold text-red-200">Phiên phỏng vấn đã kết thúc</h1>
          <p className="text-sm text-gray-300 leading-relaxed">{terminatedReason}</p>
          <p className="text-xs text-gray-400">
            Camera và Micro đã được ngắt hoàn toàn. Hệ thống đã gửi nhật ký sự kiện tới bộ phận Nhân sự.
          </p>
        </div>
      </div>
    );
  }

  // 0. Màn hình xác nhận đã rời phòng cho Ứng viên (/join/...)
  if (!isHr && hasLeftRoom) {
    return (
      <div className="min-h-screen bg-[#202124] text-white flex items-center justify-center p-4">
        <div className="max-w-md w-full bg-[#292A2D] border border-white/10 rounded-3xl p-8 text-center space-y-4 shadow-2xl">
          <div className="w-14 h-14 rounded-full bg-emerald-500/20 text-emerald-300 flex items-center justify-center mx-auto">
            <CheckCircle2 className="w-7 h-7" />
          </div>
          <h1 className="text-xl font-semibold">Bạn đã rời phòng phỏng vấn</h1>
          <p className="text-sm text-gray-300 leading-relaxed">
            Cảm ơn <strong>{joinInfo.candidate_name}</strong> đã tham gia buổi phỏng vấn cho vị trí{' '}
            <strong>{joinInfo.job_title}</strong>. Camera và Micro đã được ngắt hoàn toàn. Bạn có thể đóng tab trình duyệt này.
          </p>
        </div>
      </div>
    );
  }

  // 1. Màn hình Pre-Join (Kiểm tra Camera/Mic + Thông báo AI Consent)
  if (!hasJoined) {
    return (
      <div className="min-h-screen bg-[#202124] text-white flex items-center justify-center p-4">
        <div className="max-w-3xl w-full bg-[#292A2D] border border-white/10 rounded-3xl p-6 md:p-8 shadow-2xl grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
          <div className="space-y-3">
            <div className="relative aspect-video rounded-2xl overflow-hidden bg-[#17181B] border border-white/10 flex items-center justify-center">
              {camEnabled ? (
                <video
                  ref={localVideoRef}
                  autoPlay
                  muted
                  playsInline
                  className="w-full h-full object-cover scale-x-[-1]"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-gray-400">
                  <User className="w-12 h-12" />
                  <span className="text-xs">Camera đang tắt</span>
                </div>
              )}
              <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setMicEnabled((v) => !v)}
                  className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors ${
                    micEnabled ? 'bg-[#3C4043] hover:bg-[#4A4E52]' : 'bg-red-600 hover:bg-red-700'
                  }`}
                  title={micEnabled ? 'Tắt Micro' : 'Bật Micro'}
                >
                  {micEnabled ? <Mic className="w-4 h-4" /> : <MicOff className="w-4 h-4" />}
                </button>
                <button
                  type="button"
                  onClick={() => setCamEnabled((v) => !v)}
                  className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors ${
                    camEnabled ? 'bg-[#3C4043] hover:bg-[#4A4E52]' : 'bg-red-600 hover:bg-red-700'
                  }`}
                  title={camEnabled ? 'Tắt Camera' : 'Bật Camera'}
                >
                  {camEnabled ? <Video className="w-4 h-4" /> : <VideoOff className="w-4 h-4" />}
                </button>
              </div>
            </div>
            {mediaNotice && <p className="text-xs text-amber-300">{mediaNotice}</p>}
          </div>

          <div className="space-y-4">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/15 border border-blue-400/30 text-blue-300 text-xs">
              <Video className="w-3.5 h-3.5" />
              <span>
                {joinInfo.mode === 'ai_interviewer'
                  ? 'Phỏng vấn Trực tiếp cùng AI'
                  : 'Phỏng vấn cùng HR (AI Live Copilot)'}
              </span>
            </div>

            <div>
              <h1 className="text-xl font-semibold text-white">{joinInfo.job_title}</h1>
              <p className="text-sm text-gray-300 mt-1">
                {isHr ? `Ứng viên: ${joinInfo.candidate_name}` : `Xin chào ${joinInfo.candidate_name}`}
              </p>
            </div>

            <div className="rounded-xl bg-[#202124] border border-white/10 p-3.5 text-xs text-gray-300 space-y-2">
              <div className="flex items-center gap-2 text-emerald-300 font-medium">
                <ShieldCheck className="w-4 h-4 shrink-0" />
                <span>Thông báo minh bạch AI</span>
              </div>
              <p>
                Cuộc họp này sử dụng AI chuyển đổi giọng nói thành văn bản (transcript) theo thời gian thực để
                hỗ trợ đánh giá chuyên môn. Khi tham gia, trình duyệt sẽ tự động bật <strong>toàn màn hình</strong>;
                hệ thống ghi nhận chuyển tab (tối đa <strong>2 lần cảnh báo</strong>, lần thứ 3 sẽ tự kết thúc phiên),
                dán văn bản và khung hình camera để đảm bảo công bằng.
              </p>
              <label className="flex items-start gap-2 pt-1 cursor-pointer select-none text-white">
                <input
                  type="checkbox"
                  checked={consentAccepted}
                  onChange={(e) => setConsentAccepted(e.target.checked)}
                  className="mt-0.5 rounded border-gray-500"
                />
                <span>Tôi đồng ý tham gia phỏng vấn với sự hỗ trợ của AI.</span>
              </label>
            </div>

            <div className="flex items-center gap-3 pt-1">
              <button
                type="button"
                disabled={!consentAccepted}
                onClick={handleJoinMeeting}
                className="flex-1 py-2.5 px-4 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] disabled:opacity-40 text-sm font-medium text-white transition-colors"
              >
                Tham gia phòng họp
              </button>
              {onExit && (
                <button
                  type="button"
                  onClick={onExit}
                  className="py-2.5 px-4 rounded-full border border-white/15 hover:bg-white/10 text-sm text-gray-200"
                >
                  Quay lại
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  // 2. Màn hình Báo cáo Cuối buổi dành riêng cho HR sau khi kết thúc
  if (isHr && finalReport) {
    const recMeta = getRecMeta(finalReport.recommendation);
    return (
      <div className="min-h-screen bg-[#F8FAFD] text-[#1F1F1F] p-4 md:p-8 overflow-y-auto">
        <div className="max-w-4xl mx-auto space-y-6">
          <div className="bg-white border border-gray-200 rounded-2xl p-6 shadow-sm flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="flex items-center gap-2 text-xs text-blue-700 font-medium mb-1">
                <FileCheck2 className="w-4 h-4" />
                <span>BÁO CÁO ĐÁNH GIÁ PHỎNG VẤN AI • PHÒNG {finalReport.room_id}</span>
              </div>
              <h1 className="text-2xl font-bold">{finalReport.candidate_name}</h1>
              <p className="text-sm text-gray-600">
                Vị trí: {finalReport.job_title} • Thời lượng: {Math.round(finalReport.duration_sec)}s •{' '}
                {finalReport.transcript_count} lượt phát biểu
              </p>
            </div>
            <div className="flex items-center gap-3">
              <div className="text-right">
                <div className="text-3xl font-bold text-[#1A73E8]">{finalReport.overall_score.toFixed(1)}/100</div>
                <span className={`inline-block mt-1 px-2.5 py-0.5 text-xs font-semibold rounded-full border ${recMeta.cls}`}>
                  {recMeta.label}
                </span>
              </div>
            </div>
          </div>

          <div className="bg-white border border-gray-200 rounded-2xl p-6 shadow-sm space-y-4">
            <h2 className="font-semibold text-base">Tóm tắt Điều hành</h2>
            <p className="text-sm text-gray-700 leading-relaxed">{finalReport.executive_summary}</p>
            <div className="rounded-xl bg-blue-50/70 border border-blue-100 p-3.5 text-sm text-blue-950">
              <span className="font-semibold">Đánh giá phù hợp Văn hóa & Quy định công ty: </span>
              {finalReport.company_culture_fit}
            </div>
            {finalReport.integrity && (
              <div
                className={`rounded-xl border p-3.5 text-sm space-y-2 ${
                  finalReport.integrity.risk_level === 'HIGH'
                    ? 'bg-red-50 border-red-200 text-red-950'
                    : finalReport.integrity.risk_level === 'MEDIUM'
                      ? 'bg-amber-50 border-amber-200 text-amber-950'
                      : 'bg-emerald-50 border-emerald-200 text-emerald-950'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold flex items-center gap-1.5">
                    <ShieldAlert className="w-4 h-4" />
                    Giám sát Trung thực (Anti-Cheat): {finalReport.integrity.integrity_score.toFixed(0)}/100
                  </span>
                  <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-white/80 border">
                    Rủi ro: {finalReport.integrity.risk_level} • {finalReport.integrity.total_events} cảnh báo
                  </span>
                </div>
                {finalReport.integrity.recent_events.length > 0 ? (
                  <ul className="text-xs space-y-1 list-disc pl-5">
                    {finalReport.integrity.recent_events.map((ev) => (
                      <li key={ev.id}>
                        <strong>[{ev.formatted_time}]</strong> {ev.title} — {ev.detail}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs">Không phát hiện hành vi chuyển tab, paste hay bất thường khung hình.</p>
                )}
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-white border border-gray-200 rounded-2xl p-5 shadow-sm space-y-2.5">
              <h3 className="font-semibold text-emerald-700 flex items-center gap-2 text-sm">
                <CheckCircle2 className="w-4 h-4" /> Điểm mạnh nổi bật
              </h3>
              <ul className="space-y-1.5 text-sm text-gray-700 list-disc pl-5">
                {finalReport.strengths.length > 0 ? (
                  finalReport.strengths.map((item, idx) => <li key={idx}>{item}</li>)
                ) : (
                  <li>Chưa ghi nhận điểm nổi bật rõ rệt trong buổi phỏng vấn.</li>
                )}
              </ul>
            </div>
            <div className="bg-white border border-gray-200 rounded-2xl p-5 shadow-sm space-y-2.5">
              <h3 className="font-semibold text-amber-700 flex items-center gap-2 text-sm">
                <AlertTriangle className="w-4 h-4" /> Điểm cần lưu ý / Rủi ro
              </h3>
              <ul className="space-y-1.5 text-sm text-gray-700 list-disc pl-5">
                {finalReport.concerns.length > 0 ? (
                  finalReport.concerns.map((item, idx) => <li key={idx}>{item}</li>)
                ) : (
                  <li>Không có cảnh báo rủi ro đáng kể.</li>
                )}
              </ul>
            </div>
          </div>

          <div className="bg-white border border-gray-200 rounded-2xl p-6 shadow-sm space-y-3">
            <h2 className="font-semibold text-base">Chi tiết Chấm điểm theo Tiêu chí JD</h2>
            <div className="space-y-3">
              {finalReport.criteria_scores.map((cs, idx) => (
                <div key={idx} className="border border-gray-100 rounded-xl p-3.5 bg-gray-50/70">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-sm">{cs.criterion_name}</span>
                    <span className="text-sm font-semibold text-[#1A73E8]">{cs.score.toFixed(0)}/100</span>
                  </div>
                  <p className="text-xs text-gray-600 mt-1">{cs.reasoning}</p>
                  {cs.evidence.length > 0 && (
                    <div className="mt-2 space-y-1">
                      {cs.evidence.map((ev, eIdx) => (
                        <div key={eIdx} className="text-xs bg-white border border-gray-200 rounded-lg px-2.5 py-1.5 text-gray-700">
                          {ev}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-end gap-3">
            <button
              type="button"
              onClick={handleDownloadReport}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] text-white text-sm font-medium"
            >
              <Download className="w-4 h-4" /> Tải báo cáo (.md)
            </button>
            {onExit && (
              <button
                type="button"
                onClick={onExit}
                className="px-4 py-2 rounded-full border border-gray-300 hover:bg-gray-100 text-sm font-medium"
              >
                Quay lại Danh sách Phòng
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  const ratingMeta = getRatingMeta(liveEval?.match_rating || 'BORDERLINE');

  // 3. Giao diện Phòng họp chính kiểu Google Meet + Live Copilot Sidebar
  return (
    <div className="h-screen bg-[#202124] text-white flex flex-col overflow-hidden">
      {/* Header Meet */}
      <header className="h-14 shrink-0 px-4 border-b border-white/10 flex items-center justify-between gap-4 bg-[#1B1C1F]">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 rounded-full bg-[#1A73E8]/20 text-blue-300 flex items-center justify-center shrink-0">
            <Video className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-medium truncate">
              {joinInfo.job_title} — {joinInfo.candidate_name}
            </div>
            <div className="text-[11px] text-gray-400 flex items-center gap-2">
              <span className={`inline-block w-2 h-2 rounded-full ${wsConnected ? 'bg-emerald-400' : 'bg-amber-400'}`} />
              <span>{wsConnected ? 'Kết nối thời gian thực' : 'Đang kết nối...'}</span>
              <span>•</span>
              <span>{formattedClock}</span>
              <span>•</span>
              <span>{isHr ? 'Vai trò: HR Copilot' : 'Vai trò: Ứng viên'}</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {!isHr && (
            <span
              className={`px-2.5 py-1 rounded-full text-xs border font-medium ${
                proctoring.tabSwitchCount === 0
                  ? 'bg-emerald-500/15 border-emerald-400/30 text-emerald-300'
                  : proctoring.tabSwitchCount === 1
                    ? 'bg-amber-500/20 border-amber-400/40 text-amber-300'
                    : 'bg-red-500/20 border-red-400/40 text-red-300'
              }`}
            >
              Cảnh báo tab: {Math.min(proctoring.tabSwitchCount, 2)}/2
            </span>
          )}
          {speech.isAiSpeaking && (
            <div className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/20 border border-emerald-400/30 text-emerald-300 text-xs">
              <Volume2 className="w-3.5 h-3.5 animate-pulse" />
              <span>AI đang nói</span>
            </div>
          )}
          <span className="px-2.5 py-1 rounded-full bg-white/10 text-xs text-gray-200">
            {joinInfo.mode === 'ai_interviewer' ? 'Chế độ: AI Chủ trì' : 'Chế độ: HR + AI'}
          </span>
        </div>
      </header>

      {/* Main Content: Video Stage + Role-Isolated Right Panel */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row">
        {/* Video Area */}
        <div className="flex-1 min-w-0 min-h-0 relative p-3 flex flex-col gap-3">
          {participantLeftBanner && isHr && (
            <div className="rounded-xl bg-amber-500/20 border border-amber-400/40 px-4 py-2.5 text-sm text-amber-200 flex items-center justify-between gap-2">
              <span>{participantLeftBanner}</span>
              <button
                type="button"
                onClick={() => setParticipantLeftBanner(null)}
                className="px-2.5 py-0.5 rounded bg-white/10 hover:bg-white/20 text-xs shrink-0"
              >
                Ẩn
              </button>
            </div>
          )}

          {completionBanner && (
            <div className="rounded-xl bg-emerald-600/25 border border-emerald-400/40 px-4 py-2.5 text-sm text-emerald-200 flex items-center justify-between">
              <span>{completionBanner}</span>
              {onExit && (
                <button
                  type="button"
                  onClick={onExit}
                  className="px-3 py-1 rounded-full bg-white/15 hover:bg-white/25 text-xs"
                >
                  Đóng
                </button>
              )}
            </div>
          )}

          <div ref={videoStageRef} className="flex-1 min-h-0 rounded-2xl overflow-hidden bg-[#17181B] border border-white/10 relative">
            {useLiveKit ? (
              <LiveKitRoom
                serverUrl={joinInfo.livekit_url || ''}
                token={joinInfo.livekit_token || ''}
                connect
                video={camEnabled}
                audio={micEnabled}
                data-lk-theme="default"
                className="h-full w-full"
              >
                <LiveKitStageInner mode={joinInfo.mode} isAiSpeaking={speech.isAiSpeaking} />
              </LiveKitRoom>
            ) : (
              <div className="h-full w-full grid grid-cols-1 md:grid-cols-2 gap-3 p-3">
                {/* Local tile */}
                <div className="relative rounded-2xl overflow-hidden bg-[#292A2D] border border-white/10 flex items-center justify-center">
                  {camEnabled ? (
                    <video
                      ref={localVideoRef}
                      autoPlay
                      muted
                      playsInline
                      className="w-full h-full object-cover scale-x-[-1]"
                    />
                  ) : (
                    <div className="flex flex-col items-center gap-2 text-gray-400">
                      <div className="w-16 h-16 rounded-full bg-[#3C4043] flex items-center justify-center text-xl font-semibold text-white">
                        {joinInfo.participant_name.slice(0, 1).toUpperCase()}
                      </div>
                      <span className="text-xs">Camera đang tắt</span>
                    </div>
                  )}
                  <div className="absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-black/60 text-xs">
                    {joinInfo.participant_name} (Bạn)
                  </div>
                </div>

                {/* AI / Remote tile */}
                <div className="relative rounded-2xl overflow-hidden bg-gradient-to-br from-[#232733] to-[#1A1D26] border border-white/10 flex flex-col items-center justify-center p-6 text-center gap-3">
                  <div
                    className={`w-20 h-20 rounded-full flex items-center justify-center transition-all ${
                      speech.isAiSpeaking
                        ? 'bg-emerald-500/25 ring-4 ring-emerald-400/50 text-emerald-300'
                        : 'bg-[#1A73E8]/20 text-blue-300'
                    }`}
                  >
                    <Bot className="w-10 h-10" />
                  </div>
                  <div>
                    <div className="font-medium text-sm">
                      {joinInfo.mode === 'ai_interviewer'
                        ? 'Trợ lý Phỏng vấn AI'
                        : isHr
                          ? `Ứng viên: ${joinInfo.candidate_name}`
                          : 'HR & Trợ lý AI'}
                    </div>
                    <p className="text-xs text-gray-400 mt-1 max-w-xs">
                      {joinInfo.livekit_configured
                        ? 'Đang đồng bộ phòng LiveKit...'
                        : 'Chế độ phỏng vấn trực tiếp qua WebSocket (thêm LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET vào .env để truyền video đa điểm từ xa qua Internet).'}
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* Live Captions Overlay */}
            {captionsEnabled && (interimCaption?.text || currentQuestion) && (
              <div className="absolute bottom-3 left-1/2 -translate-x-1/2 max-w-[90%] rounded-xl bg-black/75 backdrop-blur px-4 py-2 text-xs md:text-sm text-center border border-white/10">
                {interimCaption?.text ? (
                  <span>
                    <strong className="text-blue-300 mr-1.5">
                      {interimCaption.speaker === 'hr' ? 'HR:' : 'Ứng viên:'}
                    </strong>
                    {interimCaption.text}
                  </span>
                ) : (
                  <span className="text-emerald-200">
                    <strong className="mr-1.5">Câu hỏi hiện tại:</strong>
                    {currentQuestion}
                  </span>
                )}
              </div>
            )}
          </div>

          {speech.speechError && (
            <div className="text-xs text-amber-300 px-1">{speech.speechError}</div>
          )}

          {/* Voice Turn Banner: giúp AI/ứng viên biết rõ trạng thái lắng nghe & nút Kết thúc lượt trả lời */}
          {roomStatus !== 'completed' && (speech.isAiSpeaking || speech.isTranscribing || speech.isListening) && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#252830] border border-white/10 px-3.5 py-2 text-xs">
              <div className="flex items-center gap-2.5 min-w-0 flex-1">
                {speech.isAiSpeaking ? (
                  <>
                    <Volume2 className="w-4 h-4 text-emerald-400 animate-pulse shrink-0" />
                    <span className="text-emerald-200 font-medium">
                      AI đang đặt câu hỏi... (Micro sẽ tự mở lại sau khi AI nói xong)
                    </span>
                  </>
                ) : speech.isTranscribing ? (
                  <>
                    <Loader2 className="w-4 h-4 text-blue-300 animate-spin shrink-0" />
                    <span className="text-blue-200">
                      Đang nhận diện giọng nói và gửi câu trả lời cho AI...
                    </span>
                  </>
                ) : (
                  <>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span
                        className={`w-2.5 h-2.5 rounded-full ${
                          speech.isSpeakingDetected ? 'bg-emerald-400 animate-ping' : 'bg-blue-400'
                        }`}
                      />
                      <div className="w-14 h-2 rounded-full bg-white/10 overflow-hidden" title="Mức âm lượng Micro">
                        <div
                          className="h-full bg-emerald-400 transition-all duration-100"
                          style={{ width: `${Math.max(8, speech.micLevel)}%` }}
                        />
                      </div>
                    </div>
                    <span className="text-gray-200 truncate">
                      {speech.pendingSpeechText
                        ? `"${speech.pendingSpeechText}"`
                        : 'Đang ghi nhận câu trả lời (không giới hạn thời gian im lặng) — nói xong hãy bấm "Nộp câu trả lời (Gửi AI)"'}
                    </span>
                  </>
                )}
              </div>

              {speech.isAiSpeaking ? (
                <button
                  type="button"
                  onClick={speech.stopAiSpeaking}
                  className="px-3 py-1.5 rounded-full bg-white/10 hover:bg-white/20 text-white font-medium shrink-0"
                >
                  Bỏ qua & Trả lời ngay
                </button>
              ) : !speech.isTranscribing && speech.isListening ? (
                <button
                  type="button"
                  onClick={() => void speech.finishTurnNow()}
                  className="px-3.5 py-1.5 rounded-full bg-emerald-600 hover:bg-emerald-500 text-white font-semibold inline-flex items-center gap-1.5 shrink-0 shadow"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>Nộp câu trả lời (Gửi AI)</span>
                </button>
              ) : null}
            </div>
          )}

          {/* Control Bar + Text Answer Input */}
          <div className="flex flex-col sm:flex-row items-center gap-2.5 bg-[#1B1C1F] border border-white/10 rounded-2xl p-2.5">
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setMicEnabled((v) => !v)}
                className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors ${
                  micEnabled ? 'bg-[#3C4043] hover:bg-[#4A4E52]' : 'bg-red-600 hover:bg-red-700'
                }`}
                title={micEnabled ? 'Tắt Micro' : 'Bật Micro'}
              >
                {micEnabled ? <Mic className="w-4 h-4" /> : <MicOff className="w-4 h-4" />}
              </button>
              <button
                type="button"
                onClick={() => setCamEnabled((v) => !v)}
                className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors ${
                  camEnabled ? 'bg-[#3C4043] hover:bg-[#4A4E52]' : 'bg-red-600 hover:bg-red-700'
                }`}
                title={camEnabled ? 'Tắt Camera' : 'Bật Camera'}
              >
                {camEnabled ? <Video className="w-4 h-4" /> : <VideoOff className="w-4 h-4" />}
              </button>
              <button
                type="button"
                onClick={() => (speech.isListening ? speech.stopRecognition() : speech.startRecognition())}
                className={`px-3 h-10 rounded-full text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                  speech.isListening
                    ? 'bg-emerald-600/30 text-emerald-300 border border-emerald-400/40'
                    : 'bg-[#3C4043] hover:bg-[#4A4E52] text-gray-200'
                }`}
                title="Bật/tắt nhận diện giọng nói tự động"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{speech.isListening ? 'Đang nghe STT' : 'Bật STT'}</span>
              </button>
              <button
                type="button"
                onClick={() => setCaptionsEnabled((v) => !v)}
                className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors ${
                  captionsEnabled ? 'bg-blue-600/30 text-blue-300' : 'bg-[#3C4043] text-gray-300'
                }`}
                title="Bật/tắt phụ đề trực tiếp"
              >
                <Captions className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleSendText} className="flex-1 w-full flex items-center gap-2">
              <input
                type="text"
                value={textDraft}
                onChange={(e) => setTextDraft(e.target.value)}
                onPaste={(e) => {
                  if (!isHr) {
                    const pasted = e.clipboardData?.getData('text') || '';
                    proctoring.reportPasteEvent(pasted);
                  }
                }}
                disabled={roomStatus === 'completed'}
                placeholder={
                  isHr
                    ? 'Nhập câu hỏi hoặc ghi chú phát biểu của HR (Enter để gửi)...'
                    : 'Nhập câu trả lời bằng văn bản nếu không tiện nói (Enter để gửi)...'
                }
                className="flex-1 bg-[#292A2D] border border-white/10 rounded-full px-4 py-2 text-sm text-white placeholder-gray-400 focus:outline-none focus:border-blue-400"
              />
              <button
                type="submit"
                disabled={!textDraft.trim() || roomStatus === 'completed'}
                className="w-9 h-9 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] disabled:opacity-40 flex items-center justify-center shrink-0"
                title="Gửi"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>

            <button
              type="button"
              onClick={() => void handleEndInterview()}
              disabled={endingBusy}
              className="h-10 px-4 rounded-full bg-red-600 hover:bg-red-700 text-xs font-medium inline-flex items-center gap-1.5 shrink-0"
            >
              {endingBusy ? <Loader2 className="w-4 h-4 animate-spin" /> : <PhoneOff className="w-4 h-4" />}
              <span>{isHr ? 'Kết thúc & Báo cáo' : 'Rời phòng'}</span>
            </button>
          </div>
        </div>

        {/* Right Side Panel: Strict Role Isolation */}
        <aside className="w-full lg:w-[390px] xl:w-[420px] shrink-0 border-t lg:border-t-0 lg:border-l border-white/10 bg-[#1B1C1F] flex flex-col min-h-0 max-h-[42vh] lg:max-h-none">
          {!isHr ? (
            <>
              <div className="p-3.5 border-b border-white/10 flex items-center justify-between gap-2 text-sm font-medium">
                <div className="flex items-center gap-2">
                  <MessageSquareText className="w-4 h-4 text-blue-300" />
                  <span>Hội thoại & Câu hỏi phỏng vấn</span>
                </div>
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-white/10 text-gray-300">
                  {proctoring.cameraAiStatus === 'active'
                    ? `Camera AI • ${proctoring.faceCount ?? 1} mặt`
                    : 'Giám sát công bằng'}
                </span>
              </div>
              {currentQuestion && (
                <div className="m-3 p-3 rounded-xl bg-blue-500/15 border border-blue-400/30 text-xs text-blue-100 space-y-1">
                  <div className="font-semibold text-blue-300">Câu hỏi hiện tại</div>
                  <p className="leading-relaxed">{currentQuestion}</p>
                </div>
              )}
              <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-2.5">
                {transcripts.length === 0 ? (
                  <p className="text-xs text-gray-400 text-center py-8">
                    Chưa có lượt hội thoại nào. Hãy bật Micro hoặc nhập câu trả lời bên dưới.
                  </p>
                ) : (
                  transcripts.map((t) => (
                    <div
                      key={t.id}
                      className={`rounded-xl p-2.5 text-xs ${
                        t.speaker === 'ai'
                          ? 'bg-emerald-500/15 border border-emerald-400/25'
                          : t.speaker === 'hr'
                            ? 'bg-blue-500/15 border border-blue-400/25'
                            : 'bg-[#292A2D] border border-white/10'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] text-gray-400 mb-1">
                        <span className="font-semibold text-gray-200">{t.speaker_name}</span>
                        <span>{t.formatted_time}</span>
                      </div>
                      <p className="text-gray-100 leading-relaxed">{t.text}</p>
                    </div>
                  ))
                )}
                <div ref={transcriptBottomRef} />
              </div>
            </>
          ) : (
            <>
              {/* HR Copilot Tabs */}
              <div className="p-2 border-b border-white/10 grid grid-cols-4 gap-1 bg-[#16171A]">
                <button
                  type="button"
                  onClick={() => setHrTab('score')}
                  className={`py-2 rounded-lg text-[11px] font-medium transition-colors ${
                    hrTab === 'score' ? 'bg-[#1A73E8] text-white' : 'text-gray-300 hover:bg-white/5'
                  }`}
                >
                  Điểm ({liveEval ? liveEval.overall_score.toFixed(0) : 0})
                </button>
                <button
                  type="button"
                  onClick={() => setHrTab('guide')}
                  className={`py-2 rounded-lg text-[11px] font-medium transition-colors ${
                    hrTab === 'guide' ? 'bg-[#1A73E8] text-white' : 'text-gray-300 hover:bg-white/5'
                  }`}
                >
                  Gợi ý
                </button>
                <button
                  type="button"
                  onClick={() => setHrTab('integrity')}
                  className={`py-2 rounded-lg text-[11px] font-medium transition-colors ${
                    hrTab === 'integrity'
                      ? 'bg-[#1A73E8] text-white'
                      : proctoringEvents.length > 0
                        ? 'text-amber-300 bg-amber-500/10 hover:bg-amber-500/20'
                        : 'text-gray-300 hover:bg-white/5'
                  }`}
                >
                  Giám sát ({proctoringEvents.length})
                </button>
                <button
                  type="button"
                  onClick={() => setHrTab('transcript')}
                  className={`py-2 rounded-lg text-[11px] font-medium transition-colors ${
                    hrTab === 'transcript' ? 'bg-[#1A73E8] text-white' : 'text-gray-300 hover:bg-white/5'
                  }`}
                >
                  Lời ({transcripts.length})
                </button>
              </div>

              {latestAlertBanner && (
                <div className="mx-3 mt-2.5 rounded-xl bg-red-500/15 border border-red-400/40 px-3 py-2 text-xs text-red-200 flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold">
                      [{latestAlertBanner.formatted_time}] {latestAlertBanner.title}
                    </div>
                    <div className="text-[11px] opacity-90">{latestAlertBanner.detail}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setLatestAlertBanner(null)}
                    className="text-[11px] px-1.5 py-0.5 rounded bg-white/10 hover:bg-white/20 shrink-0"
                  >
                    Ẩn
                  </button>
                </div>
              )}

              <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
                {hrTab === 'score' && liveEval && (
                  <>
                    <div className="rounded-2xl bg-[#25272C] border border-white/10 p-3.5 flex items-center justify-between gap-3">
                      <div>
                        <div className="text-[11px] text-gray-400 uppercase tracking-wider">Đánh giá tức thì</div>
                        <span className={`inline-block mt-1 px-2.5 py-0.5 text-[11px] font-semibold rounded-full border ${ratingMeta.cls}`}>
                          {ratingMeta.label}
                        </span>
                      </div>
                      <div className="text-3xl font-bold text-blue-300">
                        {liveEval.overall_score.toFixed(1)}
                        <span className="text-xs text-gray-400 font-normal">/100</span>
                      </div>
                    </div>

                    <div className="rounded-xl bg-blue-500/10 border border-blue-400/20 p-3 text-xs text-blue-100">
                      <div className="font-semibold text-blue-300 mb-1">Phù hợp văn hóa & quy định công ty</div>
                      <p className="leading-relaxed">{liveEval.company_fit_notes}</p>
                    </div>

                    {liveEval.flags.length > 0 && (
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-gray-300">Cảnh báo & Điểm sáng</div>
                        {liveEval.flags.map((fl, idx) => (
                          <div
                            key={idx}
                            className={`rounded-xl p-2.5 text-xs border ${
                              fl.flag_type === 'green'
                                ? 'bg-emerald-500/10 border-emerald-400/30 text-emerald-200'
                                : fl.flag_type === 'cv_mismatch'
                                  ? 'bg-amber-500/10 border-amber-400/30 text-amber-200'
                                  : 'bg-red-500/10 border-red-400/30 text-red-200'
                            }`}
                          >
                            <div className="font-semibold">{fl.title}</div>
                            <p className="mt-0.5 opacity-90">{fl.detail}</p>
                            {fl.evidence && <p className="mt-1 text-[11px] italic opacity-80">{fl.evidence}</p>}
                          </div>
                        ))}
                      </div>
                    )}

                    <div className="space-y-2">
                      <div className="text-xs font-semibold text-gray-300">Tiêu chí JD ({liveEval.criteria_scores.length})</div>
                      {liveEval.criteria_scores.map((cs, idx) => (
                        <div key={idx} className="rounded-xl bg-[#25272C] border border-white/10 p-3 space-y-1.5">
                          <div className="flex items-center justify-between gap-2 text-xs">
                            <span className="font-medium text-white">{cs.criterion_name}</span>
                            <span className="font-semibold text-blue-300">{cs.score.toFixed(0)}/100</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                cs.status === 'strong'
                                  ? 'bg-emerald-400'
                                  : cs.status === 'partial'
                                    ? 'bg-blue-400'
                                    : cs.status === 'weak'
                                      ? 'bg-red-400'
                                      : 'bg-gray-500'
                              }`}
                              style={{ width: `${Math.min(100, Math.max(4, cs.score))}%` }}
                            />
                          </div>
                          <p className="text-[11px] text-gray-300">{cs.reasoning}</p>
                          {cs.evidence.length > 0 && (
                            <p className="text-[11px] text-emerald-300/90 bg-black/25 rounded-lg p-1.5">
                              {cs.evidence[cs.evidence.length - 1]}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </>
                )}

                {hrTab === 'guide' && (
                  <div className="space-y-3">
                    <div className="text-xs font-semibold text-blue-300">Câu hỏi AI gợi ý hỏi tiếp (bấm để gửi)</div>
                    {(liveEval?.suggested_followups || []).map((q, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => handleInjectQuestion(q)}
                        className="w-full text-left rounded-xl bg-[#25272C] hover:bg-[#31343B] border border-white/10 p-3 text-xs text-gray-100 transition-colors"
                      >
                        <div className="text-[11px] text-blue-300 font-medium mb-1">Gợi ý #{idx + 1} • Bấm để hỏi</div>
                        <p className="leading-relaxed">{q}</p>
                      </button>
                    ))}

                    <div className="text-xs font-semibold text-gray-300 pt-2">Kịch bản câu hỏi của buổi</div>
                    {joinInfo.question_plan.map((q, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => handleInjectQuestion(q)}
                        className="w-full text-left rounded-xl bg-black/25 hover:bg-black/40 border border-white/5 p-2.5 text-xs text-gray-300"
                      >
                        <span className="text-gray-400 mr-1.5">{idx + 1}.</span>
                        {q}
                      </button>
                    ))}
                  </div>
                )}

                {hrTab === 'integrity' && (
                  <div className="space-y-3">
                    <div className="rounded-2xl bg-[#25272C] border border-white/10 p-3.5 flex items-center justify-between gap-3">
                      <div>
                        <div className="text-[11px] text-gray-400 uppercase tracking-wider">Chỉ số Trung thực</div>
                        <span
                          className={`inline-block mt-1 px-2.5 py-0.5 text-[11px] font-semibold rounded-full border ${
                            liveEval?.integrity?.risk_level === 'HIGH'
                              ? 'bg-red-500/20 text-red-300 border-red-400/40'
                              : liveEval?.integrity?.risk_level === 'MEDIUM'
                                ? 'bg-amber-500/20 text-amber-300 border-amber-400/40'
                                : 'bg-emerald-500/20 text-emerald-300 border-emerald-400/40'
                          }`}
                        >
                          RỦI RO: {liveEval?.integrity?.risk_level || 'LOW'}
                        </span>
                      </div>
                      <div className="text-3xl font-bold text-emerald-300">
                        {(liveEval?.integrity?.integrity_score ?? 100).toFixed(0)}
                        <span className="text-xs text-gray-400 font-normal">/100</span>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-[11px]">
                      <div className="rounded-xl bg-[#25272C] border border-white/10 p-2.5 flex justify-between">
                        <span className="text-gray-300">Chuyển tab / Blur</span>
                        <span className="font-semibold">
                          {(liveEval?.integrity?.counts_by_type?.tab_switch || 0) +
                            (liveEval?.integrity?.counts_by_type?.window_blur || 0)}
                        </span>
                      </div>
                      <div className="rounded-xl bg-[#25272C] border border-white/10 p-2.5 flex justify-between">
                        <span className="text-gray-300">Dán văn bản (Paste)</span>
                        <span className="font-semibold">{liveEval?.integrity?.counts_by_type?.paste_detected || 0}</span>
                      </div>
                      <div className="rounded-xl bg-[#25272C] border border-white/10 p-2.5 flex justify-between">
                        <span className="text-gray-300">Nhiều mặt / Rời Cam</span>
                        <span className="font-semibold">
                          {(liveEval?.integrity?.counts_by_type?.multiple_faces || 0) +
                            (liveEval?.integrity?.counts_by_type?.no_face || 0) +
                            (liveEval?.integrity?.counts_by_type?.camera_off || 0)}
                        </span>
                      </div>
                      <div className="rounded-xl bg-[#25272C] border border-white/10 p-2.5 flex justify-between">
                        <span className="text-gray-300">Lệch mắt / Nghi đọc AI</span>
                        <span className="font-semibold">
                          {(liveEval?.integrity?.counts_by_type?.gaze_away || 0) +
                            (liveEval?.integrity?.counts_by_type?.ai_reading_suspected || 0)}
                        </span>
                      </div>
                    </div>

                    <div className="text-xs font-semibold text-gray-300">
                      Nhật ký cảnh báo ({proctoringEvents.length})
                    </div>
                    {proctoringEvents.length === 0 ? (
                      <p className="text-xs text-gray-400 text-center py-6">
                        Chưa phát hiện hành vi bất thường nào.
                      </p>
                    ) : (
                      <div className="space-y-2">
                        {[...proctoringEvents].reverse().map((ev) => (
                          <div
                            key={ev.id}
                            className={`rounded-xl p-2.5 text-xs border ${
                              ev.severity === 'high'
                                ? 'bg-red-500/15 border-red-400/35 text-red-200'
                                : ev.severity === 'medium'
                                  ? 'bg-amber-500/15 border-amber-400/35 text-amber-200'
                                  : 'bg-white/5 border-white/10 text-gray-200'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 font-semibold">
                              <span>{ev.title}</span>
                              <span className="text-[11px] opacity-80">{ev.formatted_time}</span>
                            </div>
                            <p className="text-[11px] mt-1 opacity-90">{ev.detail}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {hrTab === 'transcript' && (
                  <div className="space-y-2.5">
                    {transcripts.length === 0 ? (
                      <p className="text-xs text-gray-400 text-center py-8">Chưa có phát biểu nào.</p>
                    ) : (
                      transcripts.map((t) => (
                        <div
                          key={t.id}
                          className={`rounded-xl p-2.5 text-xs ${
                            t.speaker === 'ai'
                              ? 'bg-emerald-500/15 border border-emerald-400/25'
                              : t.speaker === 'hr'
                                ? 'bg-blue-500/15 border border-blue-400/25'
                                : 'bg-[#292A2D] border border-white/10'
                          }`}
                        >
                          <div className="flex items-center justify-between text-[11px] text-gray-400 mb-1">
                            <span className="font-semibold text-gray-200">{t.speaker_name}</span>
                            <span>{t.formatted_time}</span>
                          </div>
                          <p className="text-gray-100 leading-relaxed">{t.text}</p>
                        </div>
                      ))
                    )}
                    <div ref={transcriptBottomRef} />
                  </div>
                )}
              </div>
            </>
          )}
        </aside>
      </div>

      {/* Modal cảnh báo chuyển tab (2 lần cảnh báo cho Ứng viên) */}
      {!isHr && tabWarningModal && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div
            className={`max-w-md w-full rounded-3xl p-6 md:p-7 border shadow-2xl text-center space-y-4 ${
              tabWarningModal.count >= tabWarningModal.max
                ? 'bg-[#2B1F21] border-red-400/50'
                : 'bg-[#2B261C] border-amber-400/50'
            }`}
          >
            <div
              className={`w-14 h-14 rounded-full flex items-center justify-center mx-auto ${
                tabWarningModal.count >= tabWarningModal.max
                  ? 'bg-red-500/20 text-red-300'
                  : 'bg-amber-500/20 text-amber-300'
              }`}
            >
              <AlertTriangle className="w-7 h-7" />
            </div>
            <h2 className="text-lg font-semibold text-white">
              {tabWarningModal.count >= tabWarningModal.max
                ? `Cảnh báo cuối cùng (${tabWarningModal.count}/${tabWarningModal.max})`
                : `Cảnh báo chuyển tab (${tabWarningModal.count}/${tabWarningModal.max})`}
            </h2>
            <p className="text-sm text-gray-200 leading-relaxed">
              {tabWarningModal.count >= tabWarningModal.max
                ? 'Hệ thống phát hiện bạn đã rời khỏi tab phỏng vấn lần thứ 2. Nếu tiếp tục chuyển tab thêm 1 lần nữa, buổi phỏng vấn sẽ tự động kết thúc ngay lập tức và gửi báo cáo tới HR.'
                : 'Hệ thống phát hiện bạn vừa rời khỏi tab phỏng vấn. Vui lòng giữ nguyên màn hình này trong suốt buổi phỏng vấn. Bạn còn 1 lần cảnh báo trước khi phiên tự kết thúc.'}
            </p>
            <button
              type="button"
              onClick={() => {
                setTabWarningModal(null);
                void proctoring.enterFullscreen();
              }}
              className={`w-full py-2.5 px-4 rounded-full text-sm font-semibold text-white transition-colors ${
                tabWarningModal.count >= tabWarningModal.max
                  ? 'bg-red-600 hover:bg-red-500'
                  : 'bg-amber-600 hover:bg-amber-500'
              }`}
            >
              Tôi đã hiểu & Quay lại Toàn màn hình
            </button>
          </div>
        </div>
      )}

      {/* Lớp phủ yêu cầu bật lại chế độ Toàn màn hình (Fullscreen) cho Ứng viên */}
      {!isHr &&
        hasJoined &&
        roomStatus !== 'completed' &&
        !hasLeftRoom &&
        !terminatedReason &&
        !proctoring.isFullscreen &&
        !tabWarningModal && (
          <div className="fixed inset-0 z-40 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="max-w-md w-full bg-[#292A2D] border border-blue-400/40 rounded-3xl p-6 text-center space-y-4 shadow-2xl">
              <div className="w-12 h-12 rounded-full bg-blue-500/20 text-blue-300 flex items-center justify-center mx-auto">
                <ShieldCheck className="w-6 h-6" />
              </div>
              <h2 className="text-lg font-semibold text-white">Yêu cầu chế độ Toàn màn hình</h2>
              <p className="text-sm text-gray-300 leading-relaxed">
                Để đảm bảo tính công bằng trong buổi phỏng vấn, vui lòng bật lại chế độ toàn màn hình (tương tự nhấn F11) để tiếp tục.
              </p>
              <button
                type="button"
                onClick={() => void proctoring.enterFullscreen()}
                className="w-full py-2.5 px-4 rounded-full bg-[#1A73E8] hover:bg-[#1557B0] text-sm font-semibold text-white transition-colors"
              >
                Bật lại Toàn màn hình (F11)
              </button>
            </div>
          </div>
        )}
    </div>
  );
};
