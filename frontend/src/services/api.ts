import type {
  AnalyticsPayload,
  BatchCVScreeningResponse,
  Citation,
  CVScreeningResult,
  DatasetProfile,
  IngestResponse,
  InterviewConfigResponse,
  InterviewMode,
  InterviewReport,
  InterviewRoomDetail,
  InterviewRoomSummary,
  JoinRoomTokenResponse,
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

function extractFilenameFromDisposition(disposition: string | null, fallback: string): string {
  if (!disposition) return fallback;
  const utf8Match = disposition.match(/filename\*=UTF-8''([^;\s]+)/i);
  if (utf8Match && utf8Match[1]) {
    try {
      return decodeURIComponent(utf8Match[1].replace(/^["']|["']$/g, ''));
    } catch {
      return utf8Match[1];
    }
  }
  const plainMatch = disposition.match(/filename="?([^";]+)"?/i);
  if (plainMatch && plainMatch[1]) {
    return plainMatch[1].trim();
  }
  return fallback;
}

export async function exportAnalyticsExcel(params: {
  analytics: AnalyticsPayload;
  query?: string;
  narrative?: string;
  session_id?: string;
  dataset_id?: string;
  include_raw_data?: boolean;
  report_title?: string;
}): Promise<{ ok: boolean; fileName?: string; error?: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/analytics/export/xlsx`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        include_raw_data: true,
        report_title: 'BÁO CÁO PHÂN TÍCH DỮ LIỆU NỘI BỘ',
        ...params,
      }),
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
    const blob = await resp.blob();
    const fileName = extractFilenameFromDisposition(
      resp.headers.get('Content-Disposition'),
      'Bao_cao_phan_tich_du_lieu.xlsx'
    );
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = fileName;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
    return { ok: true, fileName };
  } catch (err) {
    return { ok: false, error: `Không thể xuất tệp Excel: ${String(err)}` };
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

// --- Live AI Interview API Helpers ---

function buildHrHeaders(hrKey?: string): HeadersInit {
  const headers: Record<string, string> = {};
  const clean = (hrKey || localStorage.getItem('hr_api_key') || '').trim();
  if (clean) {
    headers['X-HR-API-Key'] = clean;
  }
  return headers;
}

export async function fetchInterviewConfig(): Promise<InterviewConfigResponse | null> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/config`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as InterviewConfigResponse;
  } catch {
    return null;
  }
}

export async function createInterviewRoom(params: {
  candidate_name: string;
  candidate_email?: string;
  mode: InterviewMode;
  criteria: ScreeningCriteria;
  cv_summary?: string;
  initial_questions?: string[];
  company_culture_query?: string;
}): Promise<{ ok: boolean; data?: InterviewRoomDetail; error?: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/rooms`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...buildHrHeaders(),
      },
      body: JSON.stringify(params),
    });
    if (!resp.ok) {
      return { ok: false, error: await parseError(resp) };
    }
    return { ok: true, data: (await resp.json()) as InterviewRoomDetail };
  } catch (err) {
    return { ok: false, error: `Lỗi tạo phòng phỏng vấn: ${String(err)}` };
  }
}

export async function listInterviewRooms(): Promise<{
  ok: boolean;
  data?: InterviewRoomSummary[];
  error?: string;
}> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/rooms`, {
      headers: buildHrHeaders(),
    });
    if (!resp.ok) {
      return { ok: false, error: await parseError(resp) };
    }
    return { ok: true, data: (await resp.json()) as InterviewRoomSummary[] };
  } catch (err) {
    return { ok: false, error: `Lỗi tải danh sách phòng: ${String(err)}` };
  }
}

export async function fetchInterviewRoomDetail(roomId: string): Promise<{
  ok: boolean;
  data?: InterviewRoomDetail;
  error?: string;
}> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/rooms/${encodeURIComponent(roomId)}`, {
      headers: buildHrHeaders(),
    });
    if (!resp.ok) {
      return { ok: false, error: await parseError(resp) };
    }
    return { ok: true, data: (await resp.json()) as InterviewRoomDetail };
  } catch (err) {
    return { ok: false, error: `Lỗi tải chi tiết phòng: ${String(err)}` };
  }
}

export async function deleteInterviewRoom(roomId: string): Promise<{ ok: boolean; error?: string }> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/rooms/${encodeURIComponent(roomId)}`, {
      method: 'DELETE',
      headers: buildHrHeaders(),
    });
    if (!resp.ok) {
      return { ok: false, error: await parseError(resp) };
    }
    return { ok: true };
  } catch (err) {
    return { ok: false, error: `Lỗi xóa phòng: ${String(err)}` };
  }
}

export async function joinInterviewRoom(
  roomId: string,
  token: string
): Promise<{ ok: boolean; data?: JoinRoomTokenResponse; error?: string }> {
  try {
    const resp = await fetch(
      `${API_BASE}/api/v1/interview/rooms/${encodeURIComponent(roomId)}/join?token=${encodeURIComponent(token)}`
    );
    if (!resp.ok) {
      return { ok: false, error: await parseError(resp) };
    }
    return { ok: true, data: (await resp.json()) as JoinRoomTokenResponse };
  } catch (err) {
    return { ok: false, error: `Không thể tham gia phòng: ${String(err)}` };
  }
}

export async function startInterviewRoom(
  roomId: string,
  token: string
): Promise<{ ok: boolean; error?: string }> {
  try {
    const resp = await fetch(
      `${API_BASE}/api/v1/interview/rooms/${encodeURIComponent(roomId)}/start?token=${encodeURIComponent(token)}`,
      { method: 'POST' }
    );
    if (!resp.ok) return { ok: false, error: await parseError(resp) };
    return { ok: true };
  } catch (err) {
    return { ok: false, error: `Lỗi bắt đầu phỏng vấn: ${String(err)}` };
  }
}

export async function endInterviewRoom(
  roomId: string,
  token: string
): Promise<{ ok: boolean; data?: InterviewReport; error?: string }> {
  try {
    const resp = await fetch(
      `${API_BASE}/api/v1/interview/rooms/${encodeURIComponent(roomId)}/end?token=${encodeURIComponent(token)}`,
      { method: 'POST' }
    );
    if (!resp.ok) return { ok: false, error: await parseError(resp) };
    return { ok: true, data: (await resp.json()) as InterviewReport };
  } catch (err) {
    return { ok: false, error: `Lỗi kết thúc phỏng vấn: ${String(err)}` };
  }
}

export async function fetchInterviewTTS(text: string): Promise<Blob | null> {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/interview/tts`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (resp.status === 200) {
      return await resp.blob();
    }
    return null;
  } catch {
    return null;
  }
}

export async function transcribeInterviewAudio(
  audioBlob: Blob
): Promise<{ ok: boolean; text: string; provider?: string; error?: string }> {
  try {
    const formData = new FormData();
    const ext = audioBlob.type.includes('ogg') ? 'ogg' : audioBlob.type.includes('mp4') ? 'mp4' : 'webm';
    formData.append('audio', audioBlob, `turn.${ext}`);
    const resp = await fetch(`${API_BASE}/api/v1/interview/stt`, {
      method: 'POST',
      body: formData,
    });
    if (!resp.ok) {
      return { ok: false, text: '', error: await parseError(resp) };
    }
    const data = (await resp.json()) as { text?: string; provider?: string; error?: string | null };
    const cleanText = (data.text || '').trim();
    if (data.error && !cleanText) {
      return {
        ok: false,
        text: '',
        provider: data.provider,
        error: data.error,
      };
    }
    return {
      ok: true,
      text: cleanText,
      provider: data.provider,
    };
  } catch (err) {
    return { ok: false, text: '', error: `Lỗi nhận diện giọng nói: ${String(err)}` };
  }
}

export function buildInterviewWsUrl(roomId: string, token: string): string {
  const path = `/api/v1/interview/ws/${encodeURIComponent(roomId)}?token=${encodeURIComponent(token)}`;
  if (API_BASE) {
    const wsBase = API_BASE.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:');
    return `${wsBase}${path}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}
