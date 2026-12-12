import type {
  AnalyticsPayload,
  BatchCVScreeningResponse,
  Citation,
  CVScreeningResult,
  DatasetProfile,
  IngestResponse,
  LLMConfig,
  RAGStrategy,
  ScreeningCriteria,
  StreamEvent,
  VectorChunksResponse,
  VectorStats,
} from '../types/api';

// Khi chạy dev với Vite proxy, để rỗng sẽ gọi qua /api -> http://127.0.0.1:8000
// Có thể override bằng VITE_API_URL (ví dụ: http://127.0.0.1:8000)
const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '';

async function parseError(resp: Response): Promise<string> {
  try {
    const text = await resp.text();
    return `HTTP ${resp.status} - ${text}`;
  } catch {
    return `HTTP ${resp.status}`;
  }
}

export async function checkApiHealth(): Promise<{ online: boolean; message: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/health`, {
      method: 'GET',
      signal: AbortSignal.timeout(3000),
    });
    if (resp.ok) {
      return { online: true, message: 'Hệ thống Backend Online' };
    }
    return { online: false, message: 'Không kết nối được Backend' };
  } catch {
    return { online: false, message: 'Không kết nối được Backend' };
  }
}

export async function fetchVectorStats(): Promise<VectorStats | null> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/documents/stats`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as VectorStats;
  } catch {
    return null;
  }
}

export async function fetchVectorChunks(): Promise<VectorChunksResponse | null> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/documents/chunks`, {
      signal: AbortSignal.timeout(6000),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as VectorChunksResponse;
  } catch {
    return null;
  }
}

export async function fetchLLMConfig(): Promise<LLMConfig | null> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/llm/config`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as LLMConfig;
  } catch {
    return null;
  }
}

export async function updateLLMConfig(params: {
  llm_provider: string;
  llm_model_name: string;
  save_to_env: boolean;
}): Promise<{ ok: boolean; message: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/llm/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    if (!resp.ok) {
      return { ok: false, message: `Lỗi: ${await parseError(resp)}` };
    }
    const data = (await resp.json()) as { message?: string };
    return { ok: true, message: data.message || 'Đã cập nhật Model AI!' };
  } catch (err) {
    return { ok: false, message: `Không thể cập nhật model: ${String(err)}` };
  }
}

export async function clearSession(sessionId: string): Promise<void> {
  try {
    await fetch(`${API_BASE}/api/v1/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
  } catch {
    // ignore network errors when clearing session
  }
}

export async function uploadDocument(
  file: File
): Promise<{ ok: boolean; data?: IngestResponse; error?: string }> {
  try {
    const formData = new FormData();
    formData.append('file', file);
    const resp = await fetch(`${API_BASE}/api/v1/documents/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!resp.ok) {
      return { ok: false, error: `Lỗi: ${await parseError(resp)}` };
    }
    const data = (await resp.json()) as IngestResponse;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: `Không thể tải lên: ${String(err)}` };
  }
}

export async function deleteVectorChunks(payload: {
  file_name?: string;
  chunk_ids?: string[];
}): Promise<{ ok: boolean; message: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/documents/chunks`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      return { ok: false, message: `Lỗi: ${await parseError(resp)}` };
    }
    const data = (await resp.json()) as { message?: string };
    return { ok: true, message: data.message || 'Đã xóa chunks!' };
  } catch (err) {
    return { ok: false, message: `Không thể xóa chunks: ${String(err)}` };
  }
}

export async function resetVectorStore(): Promise<{ ok: boolean; message: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/documents/reset`, {
      method: 'POST',
    });
    if (!resp.ok) {
      return { ok: false, message: `Lỗi: ${await parseError(resp)}` };
    }
    return { ok: true, message: 'Đã xóa toàn bộ Vector Chunks!' };
  } catch (err) {
    return { ok: false, message: `Không thể reset Vector DB: ${String(err)}` };
  }
}

export async function uploadAnalyticsDataset(
  sessionId: string,
  file: File
): Promise<{ ok: boolean; data?: DatasetProfile; error?: string }> {
  try {
    const formData = new FormData();
    formData.append('session_id', sessionId);
    formData.append('file', file);
    const resp = await fetch(`${API_BASE}/api/v1/analytics/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!resp.ok) {
      let detail = await parseError(resp);
      try {
        const cloned = await resp.clone().json();
        if (cloned?.message) detail = String(cloned.message);
        else if (cloned?.detail) detail = String(cloned.detail);
      } catch {
        // fallback to parseError text
      }
      return { ok: false, error: detail };
    }
    const data = (await resp.json()) as DatasetProfile;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: `Không thể tải tệp dữ liệu: ${String(err)}` };
  }
}

export async function deleteAnalyticsDataset(
  sessionId: string,
  datasetId: string
): Promise<void> {
  try {
    await fetch(
      `${API_BASE}/api/v1/analytics/datasets/${encodeURIComponent(sessionId)}/${encodeURIComponent(datasetId)}`,
      { method: 'DELETE' }
    );
  } catch {
    // ignore network errors when detaching dataset
  }
}

export async function streamChat(
  params: {
    session_id: string;
    query: string;
    strategy: RAGStrategy;
    k: number;
    threshold: number;
    dataset_id?: string | null;
  },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(params),
    signal,
  });

  if (!resp.ok) {
    onEvent({
      event: 'error',
      message: `Lỗi phản hồi Backend: ${await parseError(resp)}`,
    });
    return;
  }

  const reader = resp.body?.getReader();
  if (!reader) {
    onEvent({ event: 'error', message: 'Trình duyệt không hỗ trợ đọc stream.' });
    return;
  }

  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let currentEvent: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;

      if (line.startsWith('event:')) {
        currentEvent = line.slice('event:'.length).trim();
        continue;
      }

      if (line.startsWith('data:')) {
        const rawJson = line.slice('data:'.length).trim();
        try {
          const dataObj = JSON.parse(rawJson) as Record<string, unknown>;
          const evtType = (dataObj.type as string | undefined) || currentEvent;

          if (evtType === 'analytics') {
            onEvent({
              event: 'analytics',
              analytics: dataObj.analytics as AnalyticsPayload,
            });
          } else if (evtType === 'token') {
            onEvent({
              event: 'token',
              content: (dataObj.content as string) || '',
            });
          } else if (evtType === 'citations') {
            onEvent({
              event: 'citations',
              citations: (dataObj.citations as Citation[]) || [],
            });
          } else if (evtType === 'done') {
            onEvent({ event: 'done' });
          } else if (evtType === 'error') {
            onEvent({
              event: 'error',
              message: (dataObj.message as string) || 'Đã có lỗi phát sinh.',
            });
            return;
          }
        } catch {
          // ignore malformed JSON lines
        }
      }
    }
  }
}

export async function fetchSampleCriteria(): Promise<ScreeningCriteria[]> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/cv/sample-criteria`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!resp.ok) return [];
    return (await resp.json()) as ScreeningCriteria[];
  } catch {
    return [];
  }
}

export async function screenCVBatch(
  files: File[],
  criteria: ScreeningCriteria
): Promise<{ ok: boolean; data?: BatchCVScreeningResponse; error?: string }> {
  try {
    const formData = new FormData();
    formData.append('criteria', JSON.stringify(criteria));
    for (const file of files) {
      formData.append('files', file);
    }
    const resp = await fetch(`${API_BASE}/api/v1/cv/screen`, {
      method: 'POST',
      body: formData,
    });
    if (!resp.ok) {
      return { ok: false, error: `Lỗi từ máy chủ: ${await parseError(resp)}` };
    }
    const data = (await resp.json()) as BatchCVScreeningResponse;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: `Lỗi kết nối khi gửi yêu cầu sàng lọc: ${String(err)}` };
  }
}

export async function screenCVText(params: {
  cv_text: string;
  criteria: ScreeningCriteria;
  file_name: string;
}): Promise<{ ok: boolean; data?: CVScreeningResult; error?: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/cv/screen-text`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    if (!resp.ok) {
      return { ok: false, error: `Lỗi: ${await parseError(resp)}` };
    }
    const data = (await resp.json()) as CVScreeningResult;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: `Lỗi kết nối: ${String(err)}` };
  }
}
