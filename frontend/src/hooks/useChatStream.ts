import { useCallback, useEffect, useRef, useState } from 'react';
import {
  clearSession,
  deleteAnalyticsDataset,
  fetchSessionDatasets,
  fetchSessionHistory,
  fetchSessions,
  stopChatStream,
  streamChat,
  uploadAnalyticsDataset,
} from '../services/api';
import type {
  AnalyticsPayload,
  ChatMessage,
  Citation,
  DatasetProfile,
  RAGConfig,
  SessionSummary,
} from '../types/api';

interface CachedSessionState {
  messages: ChatMessage[];
  isStreaming: boolean;
  controller: AbortController | null;
}

function generateSessionId(): string {
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  const rand = Math.random().toString(16).slice(2, 6);
  return `gemini-${stamp}-${rand}`;
}

function makeTitleFromQuery(query: string): string {
  const normalized = query.trim().replace(/\s+/g, ' ');
  if (!normalized) return 'Cuộc trò chuyện mới';
  return normalized.length <= 60 ? normalized : `${normalized.slice(0, 60).trimEnd()}…`;
}

export function useChatStream(userId: string | null = null) {
  const [sessionId, setSessionId] = useState<string>(() => generateSessionId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [streamingSessionIds, setStreamingSessionIds] = useState<string[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [attachedDataset, setAttachedDataset] = useState<DatasetProfile | null>(null);
  const [uploadingDataset, setUploadingDataset] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);

  const activeSessionIdRef = useRef<string>(sessionId);
  const sessionCacheRef = useRef<Map<string, CachedSessionState>>(new Map());

  useEffect(() => {
    activeSessionIdRef.current = sessionId;
  }, [sessionId]);

  const syncStreamingList = useCallback((remoteStreaming: string[] = []) => {
    const activeIds = new Set<string>(remoteStreaming);
    sessionCacheRef.current.forEach((state, sid) => {
      if (state.isStreaming) activeIds.add(sid);
    });
    setStreamingSessionIds(Array.from(activeIds));
  }, []);

  const refreshSessions = useCallback(async () => {
    if (!userId) {
      setSessions([]);
      setStreamingSessionIds([]);
      return;
    }
    const res = await fetchSessions();
    if (res && Array.isArray(res.sessions)) {
      setSessions((prev) => {
        // Giữ lại các phiên local đang stream chưa kịp xuất hiện từ server
        const serverIds = new Set(res.sessions.map((s) => s.session_id));
        const localOnly = prev.filter((s) => {
          if (serverIds.has(s.session_id)) return false;
          return Boolean(sessionCacheRef.current.get(s.session_id)?.isStreaming);
        });
        return [...localOnly, ...res.sessions];
      });
      syncStreamingList(res.streaming_sessions || []);
    }
  }, [userId, syncStreamingList]);

  useEffect(() => {
    // Chỉ hủy toàn bộ các luồng khi đăng xuất / chuyển tài khoản
    sessionCacheRef.current.forEach((state) => {
      state.controller?.abort();
    });
    sessionCacheRef.current.clear();

    const nextId = generateSessionId();
    activeSessionIdRef.current = nextId;
    setSessionId(nextId);
    setMessages([]);
    setIsStreaming(false);
    setStreamingSessionIds([]);
    setAttachedDataset(null);
    setDatasetError(null);
    if (userId) {
      void refreshSessions();
    } else {
      setSessions([]);
    }
  }, [userId, refreshSessions]);

  const createNewChat = useCallback(() => {
    // KHÔNG hủy luồng đang chạy ở phiên cũ — để AI vẫn trả lời ngầm
    const nextId = generateSessionId();
    activeSessionIdRef.current = nextId;
    setSessionId(nextId);
    setMessages([]);
    setIsStreaming(false);
    setAttachedDataset(null);
    setDatasetError(null);
  }, []);

  const selectSession = useCallback(async (targetId: string) => {
    const clean = targetId.trim();
    if (!clean) return;

    // KHÔNG hủy luồng đang chạy ở phiên cũ
    activeSessionIdRef.current = clean;
    setSessionId(clean);
    setDatasetError(null);

    const cached = sessionCacheRef.current.get(clean);
    if (cached && cached.isStreaming) {
      setMessages(cached.messages);
      setIsStreaming(true);
      setLoadingHistory(false);
      const datasetsRes = await fetchSessionDatasets(clean);
      if (activeSessionIdRef.current === clean) {
        setAttachedDataset(datasetsRes.length > 0 ? datasetsRes[datasetsRes.length - 1] : null);
      }
      return;
    }

    setIsStreaming(false);
    setLoadingHistory(true);
    try {
      const [histRes, datasetsRes] = await Promise.all([
        fetchSessionHistory(clean),
        fetchSessionDatasets(clean),
      ]);
      // Nếu người dùng đã bấm sang phiên khác trong lúc chờ fetch, không ghi đè UI
      if (activeSessionIdRef.current !== clean) return;

      // Kiểm tra lại phòng trường hợp phiên vừa bắt đầu stream trong lúc fetch
      const latestCached = sessionCacheRef.current.get(clean);
      if (latestCached && latestCached.isStreaming) {
        setMessages(latestCached.messages);
        setIsStreaming(true);
      } else if (histRes && Array.isArray(histRes.messages)) {
        const mapped: ChatMessage[] = histRes.messages.map((m, idx) => ({
          id: `h-${clean}-${idx}-${Math.round(m.timestamp * 1000)}`,
          role: m.role === 'user' ? 'user' : 'assistant',
          content: m.content,
          citations: m.citations || [],
          analytics: m.analytics || undefined,
        }));
        setMessages(mapped);
        sessionCacheRef.current.set(clean, {
          messages: mapped,
          isStreaming: false,
          controller: null,
        });
      } else {
        setMessages([]);
      }
      setAttachedDataset(datasetsRes.length > 0 ? datasetsRes[datasetsRes.length - 1] : null);
    } finally {
      if (activeSessionIdRef.current === clean) {
        setLoadingHistory(false);
      }
    }
  }, []);

  const changeSessionId = useCallback(
    (nextId: string) => {
      void selectSession(nextId);
    },
    [selectSession]
  );

  const deleteSessionById = useCallback(
    async (targetId: string) => {
      const clean = targetId.trim();
      if (!clean) return;

      const cached = sessionCacheRef.current.get(clean);
      if (cached?.controller) {
        cached.controller.abort();
      }
      sessionCacheRef.current.delete(clean);
      syncStreamingList();

      await clearSession(clean);
      setSessions((prev) => prev.filter((s) => s.session_id !== clean));
      if (activeSessionIdRef.current === clean) {
        const nextId = generateSessionId();
        activeSessionIdRef.current = nextId;
        setSessionId(nextId);
        setIsStreaming(false);
        setMessages([]);
        setAttachedDataset(null);
        setDatasetError(null);
      }
    },
    [syncStreamingList]
  );

  const clearCurrentSession = useCallback(async () => {
    await deleteSessionById(activeSessionIdRef.current);
  }, [deleteSessionById]);

  const stopStreaming = useCallback(() => {
    const targetSid = activeSessionIdRef.current;
    const cached = sessionCacheRef.current.get(targetSid);
    if (cached?.controller) {
      cached.controller.abort();
    }
    if (cached) {
      sessionCacheRef.current.set(targetSid, {
        ...cached,
        isStreaming: false,
        controller: null,
      });
    }
    setIsStreaming(false);
    syncStreamingList();
    void stopChatStream(targetSid);
  }, [syncStreamingList]);

  const attachDataset = useCallback(
    async (file: File) => {
      setUploadingDataset(true);
      setDatasetError(null);
      try {
        const res = await uploadAnalyticsDataset(activeSessionIdRef.current, file);
        if (!res.ok || !res.data) {
          setDatasetError(res.error || 'Không thể tải tệp dữ liệu doanh thu.');
          return;
        }
        setAttachedDataset(res.data);
      } finally {
        setUploadingDataset(false);
      }
    },
    []
  );

  const removeDataset = useCallback(async () => {
    if (!attachedDataset) return;
    const dsId = attachedDataset.dataset_id;
    const targetSid = activeSessionIdRef.current;
    setAttachedDataset(null);
    setDatasetError(null);
    await deleteAnalyticsDataset(targetSid, dsId);
  }, [attachedDataset]);

  const sendMessage = useCallback(
    async (query: string, ragConfig: RAGConfig) => {
      const trimmed = query.trim();
      const targetSid = activeSessionIdRef.current;
      const targetState = sessionCacheRef.current.get(targetSid);
      if (!trimmed || targetState?.isStreaming) return;

      const nowTs = Date.now() / 1000;
      const userMsgId = `u-${Date.now()}`;
      const assistantMsgId = `a-${Date.now() + 1}`;
      const activeDataset = attachedDataset;

      const prevMsgs = targetState?.messages ?? messages;
      const initialMsgs: ChatMessage[] = [
        ...prevMsgs,
        {
          id: userMsgId,
          role: 'user',
          content: trimmed,
          attachmentName: activeDataset?.file_name,
        },
        { id: assistantMsgId, role: 'assistant', content: '', citations: [] },
      ];

      const controller = new AbortController();
      sessionCacheRef.current.set(targetSid, {
        messages: initialMsgs,
        isStreaming: true,
        controller,
      });

      // Hiển thị ngay phiên mới ở đầu danh sách "Gần đây" để người dùng chuyển qua lại tức thì
      setSessions((prev) => {
        const exists = prev.find((s) => s.session_id === targetSid);
        if (exists) {
          const updated: SessionSummary = {
            ...exists,
            message_count: exists.message_count + 2,
            updated_at: nowTs,
          };
          return [updated, ...prev.filter((s) => s.session_id !== targetSid)];
        }
        return [
          {
            session_id: targetSid,
            title: makeTitleFromQuery(trimmed),
            message_count: 2,
            created_at: nowTs,
            updated_at: nowTs,
          },
          ...prev,
        ];
      });

      if (activeSessionIdRef.current === targetSid) {
        setMessages(initialMsgs);
        setIsStreaming(true);
      }
      syncStreamingList();

      const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        const current = sessionCacheRef.current.get(targetSid);
        if (!current) return;
        const nextMsgs = current.messages.map((m) =>
          m.id === assistantMsgId ? updater(m) : m
        );
        sessionCacheRef.current.set(targetSid, {
          ...current,
          messages: nextMsgs,
        });
        if (activeSessionIdRef.current === targetSid) {
          setMessages(nextMsgs);
        }
      };

      let accText = '';
      let accCitations: Citation[] = [];
      let accAnalytics: AnalyticsPayload | undefined;

      try {
        await streamChat(
          {
            session_id: targetSid,
            query: trimmed,
            strategy: ragConfig.strategy,
            k: ragConfig.topK,
            threshold: ragConfig.threshold,
            dataset_id: activeDataset?.dataset_id ?? undefined,
          },
          (evt) => {
            if (evt.event === 'analytics') {
              accAnalytics = evt.analytics;
              updateAssistant((m) => ({ ...m, analytics: accAnalytics }));
            } else if (evt.event === 'token') {
              accText += evt.content;
              updateAssistant((m) => ({ ...m, content: accText }));
            } else if (evt.event === 'citations') {
              accCitations = evt.citations;
              updateAssistant((m) => ({ ...m, citations: accCitations }));
            } else if (evt.event === 'error') {
              updateAssistant((m) => ({ ...m, error: evt.message }));
            }
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          updateAssistant((m) => ({
            ...m,
            error: `Không thể kết nối đến Backend: ${String(err)}`,
          }));
        }
      } finally {
        const current = sessionCacheRef.current.get(targetSid);
        if (current && current.controller === controller) {
          sessionCacheRef.current.set(targetSid, {
            ...current,
            isStreaming: false,
            controller: null,
          });
        }
        if (activeSessionIdRef.current === targetSid) {
          setIsStreaming(false);
        }
        syncStreamingList();
        void refreshSessions();
      }
    },
    [attachedDataset, messages, refreshSessions, syncStreamingList]
  );

  return {
    sessionId,
    messages,
    sessions,
    streamingSessionIds,
    loadingHistory,
    isStreaming,
    attachedDataset,
    uploadingDataset,
    datasetError,
    refreshSessions,
    createNewChat,
    selectSession,
    changeSessionId,
    deleteSessionById,
    clearCurrentSession,
    attachDataset,
    removeDataset,
    sendMessage,
    stopStreaming,
  };
}
