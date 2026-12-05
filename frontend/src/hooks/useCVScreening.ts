import { useCallback, useEffect, useState } from 'react';
import { fetchSampleCriteria, screenCVBatch, screenCVText } from '../services/api';
import type { BatchCVScreeningResponse, ScreeningCriteria } from '../types/api';

const DEFAULT_CRITERIA: ScreeningCriteria = {
  job_title: 'Senior Backend & AI Engineer',
  min_total_experience_years: 3,
  required_skills: ['Python', 'FastAPI', 'PostgreSQL', 'Docker'],
  preferred_skills: ['LangChain', 'RAG', 'Redis', 'Kubernetes'],
  passing_score: 70,
};

export function useCVScreening(isOnline: boolean) {
  const [sampleCriteria, setSampleCriteria] = useState<ScreeningCriteria[]>([]);
  const [criteria, setCriteria] = useState<ScreeningCriteria>(DEFAULT_CRITERIA);
  const [batchResults, setBatchResults] = useState<BatchCVScreeningResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!isOnline) return;
    let active = true;
    void fetchSampleCriteria().then((list) => {
      if (!active) return;
      setSampleCriteria(list);
      if (list.length > 0) {
        setCriteria(list[0]);
      }
    });
    return () => {
      active = false;
    };
  }, [isOnline]);

  const runBatchScreening = useCallback(
    async (files: File[]) => {
      setLoading(true);
      try {
        const res = await screenCVBatch(files, criteria);
        if (res.ok && res.data) {
          setBatchResults(res.data);
        }
        return res;
      } finally {
        setLoading(false);
      }
    },
    [criteria]
  );

  const runTextScreening = useCallback(
    async (cvText: string, fileName: string) => {
      setLoading(true);
      try {
        const res = await screenCVText({
          cv_text: cvText,
          criteria,
          file_name: fileName,
        });
        if (res.ok && res.data) {
          const single = res.data;
          setBatchResults({
            job_title: criteria.job_title,
            total_cvs: 1,
            pass_count: single.is_passed ? 1 : 0,
            fail_count: single.is_passed ? 0 : 1,
            average_score: single.overall_score,
            top_candidate: single.candidate_info?.full_name || null,
            results: [single],
          });
        }
        return res;
      } finally {
        setLoading(false);
      }
    },
    [criteria]
  );

  return {
    sampleCriteria,
    criteria,
    setCriteria,
    batchResults,
    loading,
    runBatchScreening,
    runTextScreening,
  };
}
