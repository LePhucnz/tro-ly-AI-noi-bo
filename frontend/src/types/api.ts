export type AppMode = 'chat' | 'cv' | 'interview';

export type RAGStrategy =
  | 'similarity'
  | 'hybrid'
  | 'mmr'
  | 'similarity_score_threshold';

export interface RAGConfig {
  strategy: RAGStrategy;
  topK: number;
  threshold: number;
}

export interface Citation {
  source?: string;
  page?: string | number | null;
  score?: number | null;
  snippet?: string;
}

export interface ColumnMapping {
  dataset_domain?: 'revenue' | 'payroll' | 'general' | string;
  date_col?: string | null;
  revenue_col: string;
  primary_metric_label?: string | null;
  category_cols: string[];
  numeric_cols?: string[];
  quantity_col?: string | null;
  profit_col?: string | null;
  net_col?: string | null;
  base_salary_col?: string | null;
  deduction_col?: string | null;
  entity_name_col?: string | null;
}

export interface DatasetProfile {
  dataset_id: string;
  session_id: string;
  file_name: string;
  sheet_name?: string | null;
  available_sheets?: string[];
  row_count: number;
  excluded_summary_rows?: number;
  columns: string[];
  column_mapping: ColumnMapping;
  date_range?: string | null;
  total_revenue: number;
  formatted_total_revenue: string;
  currency_unit: string;
  dataset_domain?: string;
  primary_metric_label?: string;
  evaluated_formula_cells?: number;
  suggested_questions: string[];
}

export interface KPIMetric {
  label: string;
  value: number;
  formatted_value: string;
  delta?: string | null;
  delta_positive?: boolean | null;
  subtext?: string | null;
}

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
}

export interface ChartSpec {
  id: string;
  chart_type: 'bar' | 'line' | 'pie';
  title: string;
  subtitle?: string | null;
  x_key: string;
  unit: string;
  series: ChartSeries[];
  data: Record<string, string | number>[];
}

export interface SummaryTableColumn {
  key: string;
  label: string;
  fmt?: string;
}

export interface AnalyticsPayload {
  dataset_id: string;
  file_name: string;
  sheet_name?: string | null;
  row_count: number;
  excluded_summary_rows?: number;
  kpis: KPIMetric[];
  charts: ChartSpec[];
  currency_unit?: string;
  dataset_domain?: string;
  primary_metric_label?: string;
  evaluated_formula_cells?: number;
  summary_table_title?: string | null;
  summary_table_columns?: SummaryTableColumn[];
  summary_table?: Record<string, string | number>[];
  data_notes?: string[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  analytics?: AnalyticsPayload;
  attachmentName?: string;
  error?: string;
}

export interface LLMOption {
  provider: string;
  model: string;
  label: string;
}

export interface LLMConfig {
  llm_provider: string;
  llm_model_name: string;
  ollama_online: boolean;
  ollama_models: string[];
  options: LLMOption[];
}

export interface VectorStats {
  total_chunks_count: number;
  embedding_provider?: string;
  [key: string]: unknown;
}

export interface VectorFileItem {
  file_name: string;
  chunk_count: number;
}

export interface VectorChunkItem {
  chunk_id: string;
  file_name: string;
  chunk_index: number;
  snippet: string;
}

export interface VectorChunksResponse {
  total_chunks: number;
  files: VectorFileItem[];
  chunks: VectorChunkItem[];
}

export interface IngestResponse {
  is_duplicate?: boolean;
  message?: string;
  new_chunks_added?: number;
}

export interface ScreeningCriteria {
  job_title: string;
  min_total_experience_years: number;
  required_skills: string[];
  preferred_skills: string[];
  passing_score: number;
}

export interface CandidateInfo {
  full_name?: string | null;
  email?: string | null;
  phone?: string | null;
  location?: string | null;
  links?: string[];
}

export interface CriteriaEvaluation {
  criterion_name: string;
  criterion_type: string;
  score: number;
  matched: boolean;
  evidence: string;
  reasoning: string;
}

export interface CVScreeningResult {
  candidate_info: CandidateInfo;
  overall_score: number;
  match_rating: 'STRONG_FIT' | 'POTENTIAL_FIT' | 'BORDERLINE' | 'NOT_FIT' | string;
  is_passed: boolean;
  executive_summary: string;
  key_strengths: string[];
  missing_or_unclear_points: string[];
  criteria_evaluations: CriteriaEvaluation[];
  interview_questions: string[];
  metadata?: {
    file_name?: string;
    [key: string]: unknown;
  };
}

export interface BatchCVScreeningResponse {
  job_title?: string;
  total_cvs: number;
  pass_count: number;
  fail_count: number;
  average_score: number;
  top_candidate?: string | null;
  results: CVScreeningResult[];
}

export type StreamEvent =
  | { event: 'analytics'; analytics: AnalyticsPayload }
  | { event: 'token'; content: string }
  | { event: 'citations'; citations: Citation[] }
  | { event: 'done' }
  | { event: 'error'; message: string };

// --- Authentication & Persistent Sessions ---

export interface AuthUser {
  user_id: string;
  username: string;
  full_name: string;
  email?: string | null;
  department?: string | null;
  created_at: string;
  last_login_at?: string | null;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: AuthUser;
}

export interface SessionSummary {
  session_id: string;
  title: string;
  message_count: number;
  created_at: number;
  updated_at: number;
}

export interface SessionListResponse {
  active_sessions: string[];
  total_sessions: number;
  sessions: SessionSummary[];
  streaming_sessions?: string[];
}

export interface SessionHistoryMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: number;
  citations?: Citation[];
  analytics?: AnalyticsPayload | null;
}

export interface SessionHistoryResponse {
  session_id: string;
  total_messages: number;
  messages: SessionHistoryMessage[];
}

// --- Live AI Interview Types ---

export type InterviewMode = 'ai_interviewer' | 'hr_copilot';
export type InterviewStatus = 'waiting' | 'in_progress' | 'completed';
export type SpeakerRole = 'hr' | 'candidate' | 'ai';
export type InterviewRecommendation = 'HIRE' | 'CONSIDER' | 'NO_HIRE';

export interface InterviewConfigResponse {
  livekit_configured: boolean;
  livekit_url?: string | null;
  stt_provider: string;
  deepgram_configured: boolean;
  server_stt_available?: boolean;
  tts_provider: string;
  tts_voice: string;
  hr_auth_enabled: boolean;
  public_base_url?: string | null;
}

export interface TranscriptEntry {
  id: string;
  speaker: SpeakerRole;
  speaker_name: string;
  text: string;
  timestamp_sec: number;
  formatted_time: string;
  created_at: string;
}

export interface LiveCriterionScore {
  criterion_name: string;
  criterion_type: string;
  weight: number;
  score: number;
  status: 'not_assessed' | 'strong' | 'partial' | 'weak';
  evidence: string[];
  reasoning: string;
}

export interface InterviewFlag {
  flag_type: 'green' | 'red' | 'cv_mismatch';
  title: string;
  detail: string;
  evidence: string;
  timestamp_sec: number;
}

export type ProctoringEventType =
  | 'tab_switch'
  | 'window_blur'
  | 'paste_detected'
  | 'camera_off'
  | 'no_face'
  | 'multiple_faces'
  | 'gaze_away'
  | 'ai_reading_suspected';

export interface ProctoringEvent {
  id: string;
  event_type: ProctoringEventType;
  severity: 'low' | 'medium' | 'high';
  title: string;
  detail: string;
  duration_sec: number;
  timestamp_sec: number;
  formatted_time: string;
  created_at: string;
}

export interface IntegritySummary {
  integrity_score: number;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH';
  total_events: number;
  counts_by_type: Record<string, number>;
  recent_events: ProctoringEvent[];
}

export interface LiveEvaluationState {
  overall_score: number;
  match_rating: 'STRONG_FIT' | 'POTENTIAL_FIT' | 'BORDERLINE' | 'NOT_FIT' | string;
  criteria_scores: LiveCriterionScore[];
  flags: InterviewFlag[];
  suggested_followups: string[];
  company_fit_notes: string;
  integrity?: IntegritySummary;
  turn_count: number;
  updated_at: string;
}

export interface InterviewReport {
  room_id: string;
  candidate_name: string;
  job_title: string;
  mode: InterviewMode;
  overall_score: number;
  match_rating: 'STRONG_FIT' | 'POTENTIAL_FIT' | 'BORDERLINE' | 'NOT_FIT' | string;
  is_passed: boolean;
  recommendation: InterviewRecommendation;
  executive_summary: string;
  strengths: string[];
  concerns: string[];
  company_culture_fit: string;
  criteria_scores: LiveCriterionScore[];
  flags: InterviewFlag[];
  integrity?: IntegritySummary;
  transcript_count: number;
  duration_sec: number;
  generated_at: string;
}

export interface InterviewRoomSummary {
  room_id: string;
  candidate_name: string;
  candidate_email?: string | null;
  job_title: string;
  mode: InterviewMode;
  status: InterviewStatus;
  overall_score?: number | null;
  recommendation?: InterviewRecommendation | null;
  candidate_join_path: string;
  created_at: string;
  started_at?: string | null;
  ended_at?: string | null;
}

export interface InterviewRoomDetail {
  room_id: string;
  candidate_name: string;
  candidate_email?: string | null;
  mode: InterviewMode;
  status: InterviewStatus;
  criteria: ScreeningCriteria;
  cv_summary?: string | null;
  question_plan: string[];
  current_question_idx: number;
  company_context: string;
  hr_token: string;
  candidate_token: string;
  candidate_join_path: string;
  transcripts: TranscriptEntry[];
  proctoring_events?: ProctoringEvent[];
  live_evaluation: LiveEvaluationState;
  final_report?: InterviewReport | null;
  created_at: string;
  started_at?: string | null;
  ended_at?: string | null;
}

export interface JoinRoomTokenResponse {
  room_id: string;
  role: 'hr' | 'candidate';
  participant_name: string;
  candidate_name: string;
  job_title: string;
  mode: InterviewMode;
  status: InterviewStatus;
  livekit_configured: boolean;
  livekit_url?: string | null;
  livekit_token?: string | null;
  stt_provider: string;
  server_stt_available?: boolean;
  tts_provider: string;
  current_question?: string | null;
  transcripts: TranscriptEntry[];
  question_plan: string[];
  live_evaluation?: LiveEvaluationState | null;
  final_report?: InterviewReport | null;
  criteria?: ScreeningCriteria | null;
}

export interface InterviewInviteDraft {
  candidate_name: string;
  candidate_email?: string;
  criteria: ScreeningCriteria;
  cv_summary?: string;
  initial_questions?: string[];
}
