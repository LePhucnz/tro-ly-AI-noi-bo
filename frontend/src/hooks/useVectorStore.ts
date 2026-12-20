import { useCallback, useEffect, useState } from 'react';
import {
  deleteVectorChunks,
  fetchVectorChunks,
  fetchVectorStats,
  resetVectorStore,
  uploadDocument,
} from '../services/api';
import type { VectorChunksResponse, VectorStats } from '../types/api';

export function useVectorStore(isOnline: boolean, userId: string | null = null) {
  const [stats, setStats] = useState<VectorStats | null>(null);
  const [chunksData, setChunksData] = useState<VectorChunksResponse | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    if (!isOnline || !userId) {
      setStats(null);
      setChunksData(null);
      return;
    }
    const [s, c] = await Promise.all([fetchVectorStats(), fetchVectorChunks()]);
    setStats(s);
    setChunksData(c);
  }, [isOnline, userId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleUpload = useCallback(
    async (file: File) => {
      setBusy(true);
      try {
        const res = await uploadDocument(file);
        if (res.ok) {
          await refresh();
        }
        return res;
      } finally {
        setBusy(false);
      }
    },
    [refresh]
  );

  const handleDeleteByFile = useCallback(
    async (fileName: string) => {
      setBusy(true);
      try {
        const res = await deleteVectorChunks({ file_name: fileName });
        if (res.ok) await refresh();
        return res;
      } finally {
        setBusy(false);
      }
    },
    [refresh]
  );

  const handleDeleteByIds = useCallback(
    async (chunkIds: string[]) => {
      setBusy(true);
      try {
        const res = await deleteVectorChunks({ chunk_ids: chunkIds });
        if (res.ok) await refresh();
        return res;
      } finally {
        setBusy(false);
      }
    },
    [refresh]
  );

  const handleReset = useCallback(async () => {
    setBusy(true);
    try {
      const res = await resetVectorStore();
      if (res.ok) await refresh();
      return res;
    } finally {
      setBusy(false);
    }
  }, [refresh]);

  return {
    stats,
    chunksData,
    busy,
    refresh,
    handleUpload,
    handleDeleteByFile,
    handleDeleteByIds,
    handleReset,
  };
}
