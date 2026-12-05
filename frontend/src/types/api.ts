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

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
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
  | { event: 'token'; content: string }
  | { event: 'citations'; citations: Citation[] }
  | { event: 'done' }
  | { event: 'error'; message: string };
