import { useCallback, useRef, useState } from 'react';
import { clearSession, streamChat } from '../services/api';
import type { ChatMessage, Citation, RAGConfig } from '../types/api';

function generateSessionId(): string {
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  const rand = Math.random().toString(16).slice(2, 6);
  return `gemini-${stamp}-${rand}`;
}

export function useChatStream() {
  const [sessionId, setSessionId] = useState<string>(() => generateSessionId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const createNewChat = useCallback(() => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setSessionId(generateSessionId());
    setMessages([]);
  }, []);

  const changeSessionId = useCallback((nextId: string) => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setSessionId(nextId);
    setMessages([]);
  }, []);

  const clearCurrentSession = useCallback(async () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    await clearSession(sessionId);
    setMessages([]);
  }, [sessionId]);

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
    setIsStreaming(false);
  }, []);

  const sendMessage = useCallback(
    async (query: string, ragConfig: RAGConfig) => {
      const trimmed = query.trim();
      if (!trimmed || isStreaming) return;

      const userMsgId = `u-${Date.now()}`;
      const assistantMsgId = `a-${Date.now() + 1}`;

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: 'user', content: trimmed },
        { id: assistantMsgId, role: 'assistant', content: '', citations: [] },
      ]);

      setIsStreaming(true);
      const controller = new AbortController();
      abortRef.current = controller;

      let accText = '';
      let accCitations: Citation[] = [];

      try {
        await streamChat(
          {
            session_id: sessionId,
            query: trimmed,
            strategy: ragConfig.strategy,
            k: ragConfig.topK,
            threshold: ragConfig.threshold,
          },
          (evt) => {
            if (evt.event === 'token') {
              accText += evt.content;
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantMsgId ? { ...m, content: accText } : m))
              );
            } else if (evt.event === 'citations') {
              accCitations = evt.citations;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, citations: accCitations } : m
                )
              );
            } else if (evt.event === 'error') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, error: evt.message } : m
                )
              );
            }
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, error: `Không thể kết nối đến Backend: ${String(err)}` }
                : m
            )
          );
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [isStreaming, sessionId]
  );

  return {
    sessionId,
    messages,
    isStreaming,
    createNewChat,
    changeSessionId,
    clearCurrentSession,
    sendMessage,
    stopStreaming,
  };
}
