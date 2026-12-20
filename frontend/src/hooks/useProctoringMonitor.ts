import { useCallback, useEffect, useRef, useState } from 'react';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { ProctoringEventType } from '../types/api';

export interface ProctoringEmitPayload {
  event_type: ProctoringEventType;
  severity: 'low' | 'medium' | 'high';
  title: string;
  detail: string;
  duration_sec?: number;
}

interface UseProctoringMonitorOptions {
  active: boolean;
  role: 'hr' | 'candidate';
  camEnabled: boolean;
  videoStageRef: React.RefObject<HTMLDivElement | null>;
  localVideoRef: React.RefObject<HTMLVideoElement | null>;
  onEmitEvent: (event: ProctoringEmitPayload) => void;
}

const MEDIAPIPE_WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const MEDIAPIPE_FACE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/**
 * Anti-Cheat Lớp 1 & Lớp 3 chạy phía trình duyệt Ứng viên:
 * - Lớp 1: Bắt chuyển tab (visibilitychange), rời cửa sổ (blur), tắt camera, dán đáp án (paste).
 * - Lớp 3: Phân tích khung hình Camera bằng MediaPipe FaceLandmarker (1 FPS) phát hiện:
 *   rời khung hình (no_face), >= 2 người (multiple_faces), quay mặt nhìn màn hình khác (gaze_away).
 */
export function useProctoringMonitor({
  active,
  role,
  camEnabled,
  videoStageRef,
  localVideoRef,
  onEmitEvent,
}: UseProctoringMonitorOptions) {
  const [cameraAiStatus, setCameraAiStatus] = useState<'idle' | 'loading' | 'active' | 'unavailable'>('idle');
  const [faceCount, setFaceCount] = useState<number | null>(null);

  const onEmitRef = useRef(onEmitEvent);
  onEmitRef.current = onEmitEvent;

  const camEnabledRef = useRef(camEnabled);
  camEnabledRef.current = camEnabled;

  const lastEmitAtRef = useRef<Record<string, number>>({});
  const emitWithCooldown = useCallback(
    (payload: ProctoringEmitPayload, cooldownMs: number) => {
      const now = Date.now();
      const prev = lastEmitAtRef.current[payload.event_type] || 0;
      if (now - prev < cooldownMs) return;
      lastEmitAtRef.current[payload.event_type] = now;
      onEmitRef.current(payload);
    },
    []
  );

  const shouldMonitor = active && role === 'candidate';

  // --- LỚP 1A: Theo dõi chuyển Tab & Rời cửa sổ ---
  useEffect(() => {
    if (!shouldMonitor) return;

    let hiddenSince: number | null = null;
    let hiddenTimer: number | null = null;
    let blurSince: number | null = null;

    const handleVisibility = () => {
      if (document.hidden) {
        hiddenSince = Date.now();
        if (hiddenTimer !== null) window.clearTimeout(hiddenTimer);
        hiddenTimer = window.setTimeout(() => {
          if (document.hidden && hiddenSince !== null) {
            const dur = Math.round((Date.now() - hiddenSince) / 100) / 10;
            emitWithCooldown(
              {
                event_type: 'tab_switch',
                severity: 'medium',
                title: 'Chuyển sang tab / ứng dụng khác',
                detail: `Ứng viên đã rời khỏi tab phòng phỏng vấn (${dur.toFixed(1)}s).`,
                duration_sec: dur,
              },
              8000
            );
          }
        }, 5000);
      } else if (hiddenSince !== null) {
        if (hiddenTimer !== null) {
          window.clearTimeout(hiddenTimer);
          hiddenTimer = null;
        }
        const dur = Math.round((Date.now() - hiddenSince) / 100) / 10;
        hiddenSince = null;
        if (dur >= 1.5) {
          emitWithCooldown(
            {
              event_type: 'tab_switch',
              severity: dur >= 8 ? 'high' : 'medium',
              title: 'Chuyển tab trình duyệt',
              detail: `Ứng viên rời tab phỏng vấn trong ${dur.toFixed(1)} giây rồi quay lại.`,
              duration_sec: dur,
            },
            8000
          );
        }
      }
    };

    const handleBlur = () => {
      if (!document.hidden && blurSince === null) {
        blurSince = Date.now();
      }
    };

    const handleFocus = () => {
      if (blurSince !== null) {
        const dur = Math.round((Date.now() - blurSince) / 100) / 10;
        blurSince = null;
        if (dur >= 3.0 && !document.hidden) {
          emitWithCooldown(
            {
              event_type: 'window_blur',
              severity: 'low',
              title: 'Rời tiêu điểm cửa sổ phỏng vấn',
              detail: `Cửa sổ trình duyệt bị mất tiêu điểm (blur) trong ${dur.toFixed(1)} giây.`,
              duration_sec: dur,
            },
            10000
          );
        }
      }
    };

    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener('blur', handleBlur);
    window.addEventListener('focus', handleFocus);

    return () => {
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('blur', handleBlur);
      window.removeEventListener('focus', handleFocus);
      if (hiddenTimer !== null) window.clearTimeout(hiddenTimer);
    };
  }, [shouldMonitor, emitWithCooldown]);

  // --- LỚP 1B: Theo dõi tắt Camera giữa buổi ---
  useEffect(() => {
    if (!shouldMonitor || camEnabled) return;
    const timer = window.setTimeout(() => {
      if (!camEnabledRef.current) {
        emitWithCooldown(
          {
            event_type: 'camera_off',
            severity: 'medium',
            title: 'Tắt Camera trong lúc phỏng vấn',
            detail: 'Camera của ứng viên đang tắt liên tục trên 5 giây.',
            duration_sec: 5,
          },
          20000
        );
      }
    }, 5000);
    return () => window.clearTimeout(timer);
  }, [shouldMonitor, camEnabled, emitWithCooldown]);

  // --- LỚP 1C: Phát hiện dán văn bản dài vào ô trả lời ---
  const reportPasteEvent = useCallback(
    (pastedText: string) => {
      if (!shouldMonitor) return;
      const clean = pastedText.trim();
      if (clean.length < 25) return;
      emitWithCooldown(
        {
          event_type: 'paste_detected',
          severity: 'high',
          title: 'Dán văn bản (Paste) vào ô trả lời',
          detail: `Phát hiện dán đoạn văn bản dài ${clean.length} ký tự ("${clean.slice(0, 80)}${
            clean.length > 80 ? '...' : ''
          }").`,
        },
        5000
      );
    },
    [shouldMonitor, emitWithCooldown]
  );

  // --- LỚP 3: Giám sát Camera (MediaPipe FaceLandmarker 1 FPS) ---
  useEffect(() => {
    if (!shouldMonitor || !camEnabled) {
      setFaceCount(null);
      return;
    }

    let cancelled = false;
    let landmarker: FaceLandmarker | null = null;
    let intervalId: number | null = null;

    let noFaceStreak = 0;
    let multiFaceStreak = 0;
    let gazeAwayStreak = 0;

    const findCandidateVideoElement = (): HTMLVideoElement | null => {
      if (localVideoRef.current && localVideoRef.current.readyState >= 2 && localVideoRef.current.videoWidth > 0) {
        return localVideoRef.current;
      }
      const root = videoStageRef.current;
      if (!root) return null;
      const lkLocal = root.querySelector<HTMLVideoElement>(
        '[data-lk-local-participant="true"] video'
      );
      if (lkLocal && lkLocal.readyState >= 2 && lkLocal.videoWidth > 0) {
        return lkLocal;
      }
      const firstVid = root.querySelector<HTMLVideoElement>('video');
      if (firstVid && firstVid.readyState >= 2 && firstVid.videoWidth > 0) {
        return firstVid;
      }
      return null;
    };

    async function initFaceAi() {
      setCameraAiStatus('loading');
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);
        if (cancelled) return;
        const instance = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MEDIAPIPE_FACE_MODEL,
          },
          runningMode: 'VIDEO',
          numFaces: 3,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
        });
        if (cancelled) {
          instance.close();
          return;
        }
        landmarker = instance;
        setCameraAiStatus('active');

        intervalId = window.setInterval(() => {
          if (cancelled || !landmarker || !camEnabledRef.current) return;
          const video = findCandidateVideoElement();
          if (!video) return;

          try {
            const res = landmarker.detectForVideo(video, performance.now());
            const faces = res.faceLandmarks || [];
            setFaceCount(faces.length);

            if (faces.length === 0) {
              noFaceStreak += 1;
              multiFaceStreak = 0;
              gazeAwayStreak = 0;
              if (noFaceStreak >= 5) {
                emitWithCooldown(
                  {
                    event_type: 'no_face',
                    severity: 'medium',
                    title: 'Không thấy khuôn mặt trong khung hình',
                    detail: `Camera không phát hiện khuôn mặt ứng viên liên tục ${noFaceStreak} giây.`,
                    duration_sec: noFaceStreak,
                  },
                  15000
                );
              }
              return;
            }

            noFaceStreak = 0;

            if (faces.length >= 2) {
              multiFaceStreak += 1;
              gazeAwayStreak = 0;
              if (multiFaceStreak >= 2) {
                emitWithCooldown(
                  {
                    event_type: 'multiple_faces',
                    severity: 'high',
                    title: `Phát hiện ${faces.length} người trong khung hình`,
                    detail: `Camera nhận diện có ${faces.length} khuôn mặt xuất hiện cùng lúc (nghi vấn có người hỗ trợ).`,
                    duration_sec: multiFaceStreak,
                  },
                  12000
                );
              }
              return;
            }

            multiFaceStreak = 0;

            // Đánh giá hướng mặt (Yaw & Pitch ước lượng từ mũi #1 so với biên trái #234, phải #454, trán #10, cằm #152)
            const lm = faces[0];
            const nose = lm?.[1];
            const leftCheek = lm?.[234];
            const rightCheek = lm?.[454];
            const forehead = lm?.[10];
            const chin = lm?.[152];
            if (nose && leftCheek && rightCheek && forehead && chin) {
              const spanX = Math.max(0.05, Math.abs(rightCheek.x - leftCheek.x));
              const spanY = Math.max(0.05, Math.abs(chin.y - forehead.y));
              const yawRatio = (nose.x - Math.min(leftCheek.x, rightCheek.x)) / spanX;
              const pitchRatio = (nose.y - Math.min(forehead.y, chin.y)) / spanY;
              const lookingAway = yawRatio < 0.23 || yawRatio > 0.77 || pitchRatio < 0.22 || pitchRatio > 0.78;
              if (lookingAway) {
                gazeAwayStreak += 1;
                if (gazeAwayStreak >= 5) {
                  emitWithCooldown(
                    {
                      event_type: 'gaze_away',
                      severity: 'medium',
                      title: 'Quay mặt / Nhìn lệch khỏi màn hình liên tục',
                      detail: `Ứng viên nhìn lệch khỏi màn hình chính liên tục ${gazeAwayStreak} giây (nghi đọc màn hình phụ).`,
                      duration_sec: gazeAwayStreak,
                    },
                    15000
                  );
                }
              } else {
                gazeAwayStreak = 0;
              }
            }
          } catch {
            // Bỏ qua lỗi frame đơn lẻ khi video vừa chuyển trạng thái
          }
        }, 1000);
      } catch {
        if (!cancelled) {
          setCameraAiStatus('unavailable');
        }
      }
    }

    void initFaceAi();

    return () => {
      cancelled = true;
      if (intervalId !== null) window.clearInterval(intervalId);
      if (landmarker) {
        try {
          landmarker.close();
        } catch {
          // ignore
        }
      }
    };
  }, [shouldMonitor, camEnabled, localVideoRef, videoStageRef, emitWithCooldown]);

  return {
    cameraAiStatus,
    faceCount,
    reportPasteEvent,
  };
}

