import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchInterviewTTS, transcribeInterviewAudio } from '../services/api';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionInstanceLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start: () => void;
  stop: () => void;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstanceLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

function pickRecorderMimeType(): string {
  if (typeof MediaRecorder === 'undefined') return '';
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/ogg',
    'audio/mp4',
  ];
  return candidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';
}

interface UseSpeechInterviewOptions {
  enabled: boolean;
  serverSttAvailable?: boolean;
  onInterimText: (text: string) => void;
  onFinalText: (text: string) => void;
}

const SILENCE_FLUSH_MS_SPEECH = 2400;
const SILENCE_FLUSH_MS_VAD = 2200;
const VAD_RMS_THRESHOLD = 0.014;

/**
 * Hook quản lý nhận diện giọng nói đa trình duyệt (Web Speech API có bộ đệm ngắt câu
 * HOẶC MediaRecorder + Web Audio VAD gửi Whisper/Gemini/Deepgram cho Firefox/Safari)
 * và phát giọng nói AI (Edge/OpenAI TTS hoặc fallback trình duyệt).
 */
export function useSpeechInterview({
  enabled,
  serverSttAvailable = false,
  onInterimText,
  onFinalText,
}: UseSpeechInterviewOptions) {
  const [browserSpeechSupported] = useState<boolean>(() => Boolean(getSpeechRecognitionCtor()));
  const [mediaRecordSupported] = useState<boolean>(
    () => typeof MediaRecorder !== 'undefined' && Boolean(navigator.mediaDevices?.getUserMedia)
  );
  const useBrowserSpeech = browserSpeechSupported;
  const useServerVad = !useBrowserSpeech && Boolean(serverSttAvailable) && mediaRecordSupported;
  const sttEngine: 'browser_speech' | 'server_vad' | 'manual' = useBrowserSpeech
    ? 'browser_speech'
    : useServerVad
      ? 'server_vad'
      : 'manual';

  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isSpeakingDetected, setIsSpeakingDetected] = useState(false);
  const [silenceCountdownSec, setSilenceCountdownSec] = useState<number | null>(null);
  const [micLevel, setMicLevel] = useState(0);
  const [pendingSpeechText, setPendingSpeechText] = useState('');
  const [isAiSpeaking, setIsAiSpeaking] = useState(false);
  const [speechError, setSpeechError] = useState<string | null>(null);

  const enabledRef = useRef(enabled);
  enabledRef.current = enabled;

  const wantListenRef = useRef(false);
  const aiSpeakingRef = useRef(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const onInterimRef = useRef(onInterimText);
  const onFinalRef = useRef(onFinalText);
  onInterimRef.current = onInterimText;
  onFinalRef.current = onFinalText;

  // Refs cho Web Speech API (với silence debounce)
  const recRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const finalSegmentsRef = useRef<string[]>([]);
  const lastInterimRef = useRef('');
  const speechFlushTimerRef = useRef<number | null>(null);

  // Refs cho Server VAD (MediaRecorder + AudioContext)
  const vadStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const vadTimerRef = useRef<number | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const hasSpokenInTurnRef = useRef(false);
  const lastVoiceAtRef = useRef(0);
  const isFlushingVadRef = useRef(false);

  const clearSpeechFlushTimer = useCallback(() => {
    if (speechFlushTimerRef.current !== null) {
      window.clearTimeout(speechFlushTimerRef.current);
      speechFlushTimerRef.current = null;
    }
  }, []);

  const flushBrowserSpeechBuffer = useCallback(() => {
    clearSpeechFlushTimer();
    const combined = [...finalSegmentsRef.current, lastInterimRef.current]
      .map((s) => s.trim())
      .filter(Boolean)
      .join(' ')
      .trim();
    finalSegmentsRef.current = [];
    lastInterimRef.current = '';
    setPendingSpeechText('');
    setSilenceCountdownSec(null);
    setIsSpeakingDetected(false);
    onInterimRef.current('');
    if (combined) {
      onFinalRef.current(combined);
    }
  }, [clearSpeechFlushTimer]);

  const stopVadEngine = useCallback((discardChunks: boolean) => {
    if (vadTimerRef.current !== null) {
      window.clearInterval(vadTimerRef.current);
      vadTimerRef.current = null;
    }
    const rec = recorderRef.current;
    recorderRef.current = null;
    if (rec && rec.state !== 'inactive') {
      if (discardChunks) {
        rec.ondataavailable = null;
        rec.onstop = null;
        chunksRef.current = [];
      }
      try {
        rec.stop();
      } catch {
        // ignore
      }
    }
    if (vadStreamRef.current) {
      vadStreamRef.current.getTracks().forEach((t) => t.stop());
      vadStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    hasSpokenInTurnRef.current = false;
    setIsSpeakingDetected(false);
    setSilenceCountdownSec(null);
    setMicLevel(0);
  }, []);

  const pauseListeningKeepIntent = useCallback(() => {
    clearSpeechFlushTimer();
    if (recRef.current) {
      try {
        recRef.current.onend = null;
        recRef.current.stop();
      } catch {
        // ignore
      }
      recRef.current = null;
    }
    stopVadEngine(true);
    setIsListening(false);
  }, [clearSpeechFlushTimer, stopVadEngine]);

  const stopRecognition = useCallback(() => {
    wantListenRef.current = false;
    pauseListeningKeepIntent();
    finalSegmentsRef.current = [];
    lastInterimRef.current = '';
    setPendingSpeechText('');
  }, [pauseListeningKeepIntent]);

  const startServerVad = useCallback(async () => {
    if (!mediaRecordSupported) {
      setSpeechError('Trình duyệt không hỗ trợ ghi âm micro.');
      return;
    }
    if (vadTimerRef.current !== null || aiSpeakingRef.current || !enabledRef.current) {
      return;
    }

    try {
      setSpeechError(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!wantListenRef.current || aiSpeakingRef.current || !enabledRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      vadStreamRef.current = stream;
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      const ctx = AudioCtx ? new AudioCtx() : null;
      audioCtxRef.current = ctx;

      let analyser: AnalyserNode | null = null;
      let timeData: Float32Array<ArrayBuffer> | null = null;
      if (ctx) {
        if (ctx.state === 'suspended') {
          await ctx.resume().catch(() => undefined);
        }
        const source = ctx.createMediaStreamSource(stream);
        analyser = ctx.createAnalyser();
        analyser.fftSize = 1024;
        source.connect(analyser);
        timeData = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
      }

      const startRecorder = () => {
        if (!vadStreamRef.current || !wantListenRef.current || aiSpeakingRef.current) return;
        chunksRef.current = [];
        hasSpokenInTurnRef.current = false;
        lastVoiceAtRef.current = 0;
        const mimeType = pickRecorderMimeType();
        const rec = mimeType
          ? new MediaRecorder(vadStreamRef.current, { mimeType })
          : new MediaRecorder(vadStreamRef.current);
        rec.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) {
            chunksRef.current.push(ev.data);
          }
        };
        recorderRef.current = rec;
        rec.start(250);
      };

      startRecorder();
      setIsListening(true);

      vadTimerRef.current = window.setInterval(() => {
        if (!analyser || !timeData || !wantListenRef.current || aiSpeakingRef.current || isFlushingVadRef.current) {
          return;
        }
        analyser.getFloatTimeDomainData(timeData);
        let sumSq = 0;
        for (let i = 0; i < timeData.length; i += 1) {
          const v = timeData[i];
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / timeData.length);
        const level = Math.min(100, Math.round((rms / 0.12) * 100));
        setMicLevel(level);

        const now = Date.now();
        if (rms >= VAD_RMS_THRESHOLD) {
          hasSpokenInTurnRef.current = true;
          lastVoiceAtRef.current = now;
          setIsSpeakingDetected(true);
          setSilenceCountdownSec(null);
        } else if (hasSpokenInTurnRef.current && lastVoiceAtRef.current > 0) {
          const silentMs = now - lastVoiceAtRef.current;
          const remainingSec = Math.max(0, Number(((SILENCE_FLUSH_MS_VAD - silentMs) / 1000).toFixed(1)));
          setSilenceCountdownSec(remainingSec);

          if (silentMs >= SILENCE_FLUSH_MS_VAD && !isFlushingVadRef.current) {
            isFlushingVadRef.current = true;
            setSilenceCountdownSec(null);
            setIsSpeakingDetected(false);
            const activeRec = recorderRef.current;
            if (!activeRec || activeRec.state === 'inactive') {
              isFlushingVadRef.current = false;
              return;
            }

            activeRec.onstop = async () => {
              const recordedChunks = chunksRef.current.slice();
              const recMime = activeRec.mimeType || 'audio/webm';
              chunksRef.current = [];
              hasSpokenInTurnRef.current = false;
              lastVoiceAtRef.current = 0;

              if (wantListenRef.current && !aiSpeakingRef.current && enabledRef.current) {
                startRecorder();
              }

              const blob = new Blob(recordedChunks, { type: recMime });
              if (blob.size >= 1500) {
                setIsTranscribing(true);
                const res = await transcribeInterviewAudio(blob);
                setIsTranscribing(false);
                if (res.ok && res.text) {
                  setSpeechError(null);
                  onFinalRef.current(res.text);
                } else if (!res.ok && res.error) {
                  setSpeechError(res.error);
                }
              }
              isFlushingVadRef.current = false;
            };

            try {
              activeRec.stop();
            } catch {
              isFlushingVadRef.current = false;
            }
          }
        }
      }, 100);
    } catch {
      setSpeechError('Không truy cập được Micro để thu âm (vui lòng cấp quyền Micro hoặc gõ văn bản bên dưới).');
      wantListenRef.current = false;
      setIsListening(false);
    }
  }, [mediaRecordSupported]);

  const startBrowserSpeech = useCallback(() => {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor || recRef.current || aiSpeakingRef.current || !enabledRef.current) {
      return;
    }
    try {
      setSpeechError(null);
      const rec = new Ctor();
      rec.lang = 'vi-VN';
      rec.continuous = true;
      rec.interimResults = true;

      const scheduleAutoFlush = () => {
        clearSpeechFlushTimer();
        setSilenceCountdownSec(Number((SILENCE_FLUSH_MS_SPEECH / 1000).toFixed(1)));
        speechFlushTimerRef.current = window.setTimeout(() => {
          flushBrowserSpeechBuffer();
        }, SILENCE_FLUSH_MS_SPEECH);
      };

      rec.onresult = (event) => {
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const res = event.results[i];
          const chunk = (res?.[0]?.transcript || '').trim();
          if (!chunk) continue;
          if (res.isFinal) {
            finalSegmentsRef.current.push(chunk);
          } else {
            interim = interim ? `${interim} ${chunk}` : chunk;
          }
        }
        lastInterimRef.current = interim;
        const preview = [...finalSegmentsRef.current, interim].filter(Boolean).join(' ').trim();
        setPendingSpeechText(preview);
        setIsSpeakingDetected(Boolean(preview));
        onInterimRef.current(preview);
        if (preview) {
          scheduleAutoFlush();
        }
      };

      rec.onerror = (ev) => {
        if (ev?.error === 'not-allowed' || ev?.error === 'service-not-allowed') {
          setSpeechError('Không có quyền Micro để nhận diện giọng nói.');
          wantListenRef.current = false;
          setIsListening(false);
        }
      };

      rec.onend = () => {
        recRef.current = null;
        if (wantListenRef.current && !aiSpeakingRef.current && enabledRef.current) {
          window.setTimeout(() => {
            if (wantListenRef.current && !aiSpeakingRef.current && enabledRef.current) {
              startBrowserSpeech();
            }
          }, 250);
        } else {
          setIsListening(false);
        }
      };

      recRef.current = rec;
      rec.start();
      setIsListening(true);
    } catch {
      setSpeechError('Không thể khởi động nhận diện giọng nói trên trình duyệt này.');
      setIsListening(false);
    }
  }, [clearSpeechFlushTimer, flushBrowserSpeechBuffer]);

  const startRecognition = useCallback(() => {
    wantListenRef.current = true;
    if (aiSpeakingRef.current || !enabledRef.current) {
      return;
    }
    if (useBrowserSpeech) {
      startBrowserSpeech();
    } else if (useServerVad) {
      void startServerVad();
    } else {
      setSpeechError(
        'Trình duyệt này chưa bật Web Speech API và Backend chưa có khóa STT; hãy dùng ô nhập câu trả lời hoặc Chrome/Edge.'
      );
    }
  }, [startBrowserSpeech, startServerVad, useBrowserSpeech, useServerVad]);

  const finishTurnNow = useCallback(async () => {
    if (useBrowserSpeech) {
      flushBrowserSpeechBuffer();
      return;
    }
    const activeRec = recorderRef.current;
    if (!activeRec || activeRec.state === 'inactive' || isFlushingVadRef.current) {
      return;
    }
    isFlushingVadRef.current = true;
    setSilenceCountdownSec(null);
    setIsSpeakingDetected(false);

    await new Promise<void>((resolve) => {
      activeRec.onstop = async () => {
        const recordedChunks = chunksRef.current.slice();
        const recMime = activeRec.mimeType || 'audio/webm';
        chunksRef.current = [];
        hasSpokenInTurnRef.current = false;
        lastVoiceAtRef.current = 0;

        if (wantListenRef.current && !aiSpeakingRef.current && enabledRef.current && vadStreamRef.current) {
          const nextMime = pickRecorderMimeType();
          const nextRec = nextMime
            ? new MediaRecorder(vadStreamRef.current, { mimeType: nextMime })
            : new MediaRecorder(vadStreamRef.current);
          nextRec.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
          };
          recorderRef.current = nextRec;
          nextRec.start(250);
        }

        const blob = new Blob(recordedChunks, { type: recMime });
        if (blob.size >= 800) {
          setIsTranscribing(true);
          const res = await transcribeInterviewAudio(blob);
          setIsTranscribing(false);
          if (res.ok && res.text) {
            setSpeechError(null);
            onFinalRef.current(res.text);
          } else if (!res.ok && res.error) {
            setSpeechError(res.error);
          } else {
            setSpeechError('Chưa nghe rõ lời nói trong đoạn vừa ghi âm, bạn hãy thử nói lại hoặc gõ bên dưới.');
          }
        }
        isFlushingVadRef.current = false;
        resolve();
      };
      try {
        activeRec.stop();
      } catch {
        isFlushingVadRef.current = false;
        resolve();
      }
    });
  }, [flushBrowserSpeechBuffer, useBrowserSpeech]);

  const stopAiSpeaking = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.pause();
      audioRef.current = null;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    aiSpeakingRef.current = false;
    setIsAiSpeaking(false);
    if (wantListenRef.current && enabledRef.current) {
      if (useBrowserSpeech) {
        startBrowserSpeech();
      } else if (useServerVad) {
        void startServerVad();
      }
    }
  }, [startBrowserSpeech, startServerVad, useBrowserSpeech, useServerVad]);

  const speakAiText = useCallback(
    async (text: string) => {
      const clean = text.trim();
      if (!clean) return;

      // Ngắt mic tạm thời khi AI nói nhưng luôn giữ wantListenRef để tự bật lại khi AI nói xong
      aiSpeakingRef.current = true;
      setIsAiSpeaking(true);
      pauseListeningKeepIntent();

      const resumeIfWanted = () => {
        aiSpeakingRef.current = false;
        setIsAiSpeaking(false);
        if (wantListenRef.current && enabledRef.current) {
          if (useBrowserSpeech) {
            startBrowserSpeech();
          } else if (useServerVad) {
            void startServerVad();
          }
        }
      };

      try {
        const blob = await fetchInterviewTTS(clean);
        if (blob && blob.size > 0) {
          const url = URL.createObjectURL(blob);
          const audio = new Audio(url);
          audioRef.current = audio;
          audio.onended = () => {
            URL.revokeObjectURL(url);
            audioRef.current = null;
            resumeIfWanted();
          };
          audio.onerror = () => {
            URL.revokeObjectURL(url);
            audioRef.current = null;
            resumeIfWanted();
          };
          await audio.play();
          return;
        }
      } catch {
        // Fallback xuống Web SpeechSynthesis của trình duyệt
      }

      if ('speechSynthesis' in window) {
        try {
          window.speechSynthesis.cancel();
          const utter = new SpeechSynthesisUtterance(clean);
          utter.lang = 'vi-VN';
          utter.rate = 1.0;
          utter.onend = resumeIfWanted;
          utter.onerror = resumeIfWanted;
          window.speechSynthesis.speak(utter);
          return;
        } catch {
          // ignore
        }
      }

      resumeIfWanted();
    },
    [pauseListeningKeepIntent, startBrowserSpeech, startServerVad, useBrowserSpeech, useServerVad]
  );

  // Dừng recognition nếu mic tắt hoặc cuộc họp kết thúc
  useEffect(() => {
    if (!enabled) {
      pauseListeningKeepIntent();
    } else if (wantListenRef.current && !aiSpeakingRef.current) {
      startRecognition();
    }
  }, [enabled, pauseListeningKeepIntent, startRecognition]);

  // Chỉ giải phóng Audio / Synthesis khi component unmount hẳn
  useEffect(() => {
    return () => {
      stopRecognition();
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [stopRecognition]);

  return {
    sttEngine,
    speechSupported: useBrowserSpeech || useServerVad,
    isListening,
    isTranscribing,
    isSpeakingDetected,
    silenceCountdownSec,
    micLevel,
    pendingSpeechText,
    isAiSpeaking,
    speechError,
    startRecognition,
    stopRecognition,
    finishTurnNow,
    speakAiText,
    stopAiSpeaking,
  };
}
