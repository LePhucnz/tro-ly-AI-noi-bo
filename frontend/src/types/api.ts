export type AppMode = 'chat' | 'cv';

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
  summary_table?: Record<string, string | number>[];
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
