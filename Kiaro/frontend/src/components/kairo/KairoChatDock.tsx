import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import {
  ArrowUp,
  Microphone,
  Plus,
  SlidersHorizontal,
  Stop,
  VideoCamera,
  X,
} from "@phosphor-icons/react";
import { transcribeAudio, uploadMedia } from "../../api/client";
import type { InputMode, STTTelemetry } from "../../types/kairo";
import { KairoOrb, type OrbMode } from "./KairoOrb";
import { KairoPillFluid } from "./KairoPillFluid";
import { KairoVideoStage, type CapturedFrameInfo, type KairoVideoStageHandle } from "./KairoVideoStage";

export interface QueryImageThumb {
  previewUrl: string;
  kb?: number;
  label?: string;
}

interface AttachedImage {
  id: string;
  previewUrl: string;
  mediaId?: string;
  kb?: number;
  uploading: boolean;
  error?: string;
  name: string;
}

export interface KairoChatDockHandle {
  startVoice: () => void;
  stopVoice: (submitResult?: boolean) => void;
  expandComposer: () => void;
}

export interface KairoSubmitPayload {
  query: string;
  input_mode: InputMode;
  media_id?: string | null;
  media_ids?: string[];
  has_captured_frame?: boolean;
  explicit_image_upload?: boolean;
  images?: QueryImageThumb[];
  stt?: STTTelemetry | null;
}

interface KairoChatDockProps {
  isRunning: boolean;
  stageText: string;
  hideRestingOrb?: boolean;
  onVoiceActiveChange?: (active: boolean) => void;
  onAbort: () => void;
  onSubmit: (payload: KairoSubmitPayload) => void;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(new Error("Failed to read image"));
    reader.readAsDataURL(file);
  });
}

export const KairoChatDock = forwardRef<KairoChatDockHandle, KairoChatDockProps>(function KairoChatDock(
  {
    isRunning,
    stageText,
    hideRestingOrb = false,
    onVoiceActiveChange,
    onAbort,
    onSubmit,
  },
  ref
) {
  const [text, setText] = useState("");
  const [expanded, setExpanded] = useState(false);
  const [videoArmed, setVideoArmed] = useState(false);
  const [listeningMode, setListeningMode] = useState<"none" | "voice" | "video">("none");
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);
  const [attachments, setAttachments] = useState<AttachedImage[]>([]);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [audioBands, setAudioBands] = useState<number[]>([0.2, 0.3, 0.25, 0.2, 0.15]);
  const [mobileOrbFirst, setMobileOrbFirst] = useState(
    typeof window !== "undefined" ? window.matchMedia("(max-width: 767px)").matches : false
  );

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const recMimeRef = useRef<string>("audio/webm");
  const audioChunksRef = useRef<Blob[]>([]);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioStreamRef = useRef<MediaStream | null>(null);
  const bandRafRef = useRef<number>(0);
  const capturedFrameRef = useRef<CapturedFrameInfo | null>(null);
  const videoStageRef = useRef<KairoVideoStageHandle | null>(null);

  // Synchronous capture refs prevent Hold-Space race conditions & stale closures
  const captureActiveRef = useRef(false);
  const captureTokenRef = useRef(0);
  const captureStartMsRef = useRef(0);
  const listeningModeRef = useRef<"none" | "voice" | "video">("none");
  const isTranscribingRef = useRef(false);
  const isRunningRef = useRef(isRunning);
  const videoArmedRef = useRef(videoArmed);
  const spaceHeldRef = useRef(false);
  const noticeTimerRef = useRef<number | null>(null);
  const onSubmitRef = useRef(onSubmit);

  isRunningRef.current = isRunning;
  videoArmedRef.current = videoArmed;
  onSubmitRef.current = onSubmit;

  const isVoicePill = listeningMode !== "none" || isTranscribing;

  useEffect(() => {
    onVoiceActiveChange?.(isVoicePill);
  }, [isVoicePill, onVoiceActiveChange]);

  const showNotice = useCallback((msg: string) => {
    setVoiceNotice(msg);
    if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => setVoiceNotice(null), 3500);
  }, []);

  useEffect(() => {
    const mql = window.matchMedia("(max-width: 767px)");
    const onChange = (e: MediaQueryListEvent) => {
      if (!e.matches) setMobileOrbFirst(false);
    };
    mql.addEventListener("change", onChange);
    return () => {
      mql.removeEventListener("change", onChange);
      if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
    };
  }, []);

  const handleFrameUploaded = useCallback((frame: CapturedFrameInfo) => {
    capturedFrameRef.current = frame;
  }, []);

  const stopVoiceCapture = async (submitResult: boolean) => {
    if (!captureActiveRef.current) return;
    captureActiveRef.current = false;
    captureTokenRef.current += 1;

    cancelAnimationFrame(bandRafRef.current);
    const wasVideo = listeningModeRef.current === "video";
    const elapsedMs = performance.now() - captureStartMsRef.current;

    // Capture a fresh frame from the live video stream BEFORE deactivating KairoVideoStage
    const finalFramePromise =
      submitResult && wasVideo && videoStageRef.current
        ? videoStageRef.current.captureFrame(true)
        : Promise.resolve(null);

    if (!submitResult || !wasVideo) {
      listeningModeRef.current = "none";
      setListeningMode("none");
    }

    const rec = mediaRecRef.current;
    mediaRecRef.current = null;

    if (rec && rec.state !== "inactive") {
      await new Promise<void>((resolve) => {
        rec.onstop = () => resolve();
        try {
          rec.stop();
        } catch {
          resolve();
        }
      });
    }

    const finalFrame = await finalFramePromise;
    if (submitResult && wasVideo) {
      listeningModeRef.current = "none";
      setListeningMode("none");
    }

    audioStreamRef.current?.getTracks().forEach((t) => t.stop());
    audioStreamRef.current = null;
    await audioCtxRef.current?.close().catch(() => undefined);
    audioCtxRef.current = null;

    const chunks = audioChunksRef.current;
    audioChunksRef.current = [];
    if (!submitResult) {
      capturedFrameRef.current = null;
      return;
    }

    const blob = new Blob(chunks, { type: recMimeRef.current || "audio/webm" });
    if (elapsedMs < 260 || blob.size < 600) {
      capturedFrameRef.current = null;
      showNotice("Speak a bit longer, then release or tap Stop");
      return;
    }

    isTranscribingRef.current = true;
    setIsTranscribing(true);
    try {
      const { text: transcript, stt } = await transcribeAudio(blob);
      if (transcript.trim()) {
        const frame = finalFrame ?? capturedFrameRef.current;
        capturedFrameRef.current = null;
        onSubmitRef.current({
          query: transcript.trim(),
          input_mode: wasVideo ? "voice_video" : "voice",
          media_id: wasVideo ? (frame?.mediaId ?? null) : null,
          media_ids: wasVideo && frame?.mediaId ? [frame.mediaId] : [],
          has_captured_frame: wasVideo && Boolean(frame?.mediaId),
          images:
            wasVideo && frame
              ? [{ previewUrl: frame.previewUrl, kb: frame.kb, label: "Live camera frame" }]
              : undefined,
          stt,
        });
      } else {
        capturedFrameRef.current = null;
        showNotice("No speech detected — try again");
      }
    } catch {
      capturedFrameRef.current = null;
      showNotice("Couldn't transcribe voice — check mic and try again");
    } finally {
      isTranscribingRef.current = false;
      setIsTranscribing(false);
    }
  };

  const startVoiceCapture = async () => {
    if (isRunningRef.current || captureActiveRef.current || isTranscribingRef.current) return;
    captureActiveRef.current = true;
    captureTokenRef.current += 1;
    const token = captureTokenRef.current;
    captureStartMsRef.current = performance.now();

    const mode = videoArmedRef.current ? "video" : "voice";
    listeningModeRef.current = mode;
    setListeningMode(mode);
    setMobileOrbFirst(false);
    setVoiceNotice(null);
    capturedFrameRef.current = null;
    audioChunksRef.current = [];

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        captureActiveRef.current = false;
        listeningModeRef.current = "none";
        setListeningMode("none");
        showNotice("Microphone requires HTTPS or localhost");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!captureActiveRef.current || captureTokenRef.current !== token) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      audioStreamRef.current = stream;

      const preferredTypes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
        "audio/ogg;codecs=opus",
      ];
      const chosenMime =
        typeof MediaRecorder !== "undefined"
          ? preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || ""
          : "";
      const rec = chosenMime ? new MediaRecorder(stream, { mimeType: chosenMime }) : new MediaRecorder(stream);
      recMimeRef.current = rec.mimeType || chosenMime || "audio/webm";
      mediaRecRef.current = rec;
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      rec.start();

      const AudioCtx =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      await ctx.resume().catch(() => undefined);
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 32;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      const pump = () => {
        if (!captureActiveRef.current) return;
        analyser.getByteFrequencyData(data);
        setAudioBands([
          (data[1] || 20) / 255,
          (data[3] || 25) / 255,
          (data[5] || 25) / 255,
          (data[7] || 20) / 255,
          (data[9] || 15) / 255,
        ]);
        bandRafRef.current = requestAnimationFrame(pump);
      };
      bandRafRef.current = requestAnimationFrame(pump);
    } catch {
      captureActiveRef.current = false;
      listeningModeRef.current = "none";
      setListeningMode("none");
      showNotice("Microphone unavailable — check browser mic permissions");
    }
  };

  const startVoiceRef = useRef(startVoiceCapture);
  const stopVoiceRef = useRef(stopVoiceCapture);
  startVoiceRef.current = startVoiceCapture;
  stopVoiceRef.current = stopVoiceCapture;

  useImperativeHandle(
    ref,
    () => ({
      startVoice: () => void startVoiceRef.current(),
      stopVoice: (submit = true) => void stopVoiceRef.current(submit),
      expandComposer: () => {
        setExpanded(true);
        window.setTimeout(() => textareaRef.current?.focus(), 60);
      },
    }),
    []
  );

  // Hold Space outside text inputs to summon voice/video listening
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape" && captureActiveRef.current) {
        spaceHeldRef.current = false;
        void stopVoiceRef.current(false);
        return;
      }
      if (e.code !== "Space") return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "TEXTAREA" || tag === "INPUT" || tag === "BUTTON" || tag === "SELECT" || el?.isContentEditable) {
        return;
      }
      e.preventDefault();
      if (e.repeat || spaceHeldRef.current) return;
      spaceHeldRef.current = true;
      void startVoiceRef.current();
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== "Space" || !spaceHeldRef.current) return;
      spaceHeldRef.current = false;
      e.preventDefault();
      void stopVoiceRef.current(true);
    };
    const onBlur = () => {
      if (!spaceHeldRef.current) return;
      spaceHeldRef.current = false;
      void stopVoiceRef.current(true);
    };
    const onVisibilityChange = () => {
      // Stop active mic/cam immediately if user backgrounds app or locks phone
      if (document.hidden && captureActiveRef.current) {
        spaceHeldRef.current = false;
        void stopVoiceRef.current(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  // Dismiss attachment lightbox with Escape
  useEffect(() => {
    if (!lightboxUrl) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxUrl(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxUrl]);

  const handleAttachFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    setExpanded(true);
    for (const file of Array.from(files).slice(0, 3)) {
      const tempId = Math.random().toString(36).slice(2);
      const previewUrl = await fileToDataUrl(file).catch(() => URL.createObjectURL(file));
      setAttachments((prev) => [
        ...prev,
        { id: tempId, previewUrl, uploading: true, name: file.name || "image" },
      ]);
      try {
        const res = await uploadMedia(file, file.name || "upload.jpg");
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === tempId
              ? { ...a, mediaId: res.media_id, kb: res.raw_kb, uploading: false, error: undefined }
              : a
          )
        );
      } catch {
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === tempId ? { ...a, uploading: false, error: "Upload failed" } : a
          )
        );
        showNotice(`Could not upload ${file.name || "image"} — check backend connection`);
      }
    }
  };

  const handleSendText = () => {
    if (isRunning) return;
    if (attachments.some((a) => a.uploading)) {
      showNotice("Still uploading image — please wait a moment");
      return;
    }
    const failed = attachments.filter((a) => a.error || !a.mediaId);
    if (failed.length > 0) {
      showNotice("Remove failed image attachments before sending");
      return;
    }

    const ready = attachments.filter((a): a is AttachedImage & { mediaId: string } => Boolean(a.mediaId));
    const clean = text.trim() || (ready.length > 0 ? "Describe what you see in this image." : "");
    if (!clean) return;

    onSubmit({
      query: clean,
      input_mode: "text",
      media_id: ready[0]?.mediaId ?? null,
      media_ids: ready.map((a) => a.mediaId),
      has_captured_frame: ready.length > 0,
      explicit_image_upload: ready.length > 0,
      images:
        ready.length > 0
          ? ready.map((a) => ({ previewUrl: a.previewUrl, kb: a.kb, label: a.name }))
          : undefined,
    });
    setText("");
    setAttachments([]);
    setExpanded(false);
  };

  const orbMode: OrbMode = isRunning || isTranscribing
    ? "ducked"
    : listeningMode === "video"
    ? "listening-video"
    : listeningMode === "voice"
    ? "listening-voice"
    : mobileOrbFirst
    ? "orb-floating"
    : expanded
    ? "peek-expanded"
    : "peek-collapsed";

  const showDockOrb = !hideRestingOrb || isVoicePill || isRunning;
  const hasText = text.trim().length > 0 || attachments.length > 0;
  const isUploading = attachments.some((a) => a.uploading);

  const dockWidthClass = isRunning || isVoicePill
    ? "w-full max-w-[360px]"
    : expanded
    ? "w-full max-w-[500px]"
    : "w-full max-w-[390px]";

  return (
    <div className={`pointer-events-none relative flex w-full flex-col items-center pt-4 ${isVoicePill ? "z-[60]" : ""}`}>
      {/* Dimmed & blurred focus backdrop when Kairo voice/video mode is active */}
      {isVoicePill && (
        <div
          aria-hidden="true"
          onClick={() => {
            if (listeningMode !== "none") {
              spaceHeldRef.current = false;
              void stopVoiceCapture(false);
            }
          }}
          className="pointer-events-auto fixed inset-0 z-40 touch-none overscroll-none bg-black/55 backdrop-blur-[6px] transition-opacity duration-200 motion-reduce:transition-none"
        />
      )}

      <div
        className={`pointer-events-auto relative flex flex-col items-center transition-[width] duration-300 ease-out motion-reduce:transition-none ${
          isVoicePill ? "z-50" : ""
        } ${mobileOrbFirst && !isRunning && !isVoicePill && !hideRestingOrb ? "w-[180px]" : dockWidthClass}`}
      >
        {/* Kairo WebGL Orb anchored cleanly to the chat bar width */}
        {showDockOrb && (
          <KairoOrb
            mode={orbMode}
            typingGaze={expanded && text.length > 0}
            audioBands={audioBands}
            trayOffsetPx={!isVoicePill && expanded && attachments.length > 0 ? 64 : 0}
            onClick={() => {
              if (mobileOrbFirst) setMobileOrbFirst(false);
              else if (!expanded && !isVoicePill) {
                setExpanded(true);
                setTimeout(() => textareaRef.current?.focus(), 60);
              }
            }}
            onHoldStart={() => void startVoiceCapture()}
            onHoldEnd={() => void stopVoiceCapture(true)}
          />
        )}

        {/* Pre-Armed Live Video Card */}
        <KairoVideoStage
          ref={videoStageRef}
          active={listeningMode === "video"}
          audioBands={audioBands}
          onFrameUploaded={handleFrameUploaded}
          onClose={() => void stopVoiceCapture(false)}
        />

        {/* State 1: Liquid-Glass Processing Capsule while running */}
        {isRunning ? (
          <div className="relative z-20 flex w-full justify-center">
            <KairoPillFluid stage={stageText || "Routing..."} settling={stageText === "Done"} onStop={onAbort} />
          </div>
        ) : mobileOrbFirst && !isVoicePill && !hideRestingOrb ? (
          <div className="h-[156px]" />
        ) : (
          /* Single Persistent Morphing Bar: Collapsed <-> Expanded <-> Listening <-> Transcribing */
          <div className="relative z-20 flex w-full flex-col items-center">
            {/* Sliding Attachment Tray */}
            {!isVoicePill && expanded && attachments.length > 0 && (
              <div className="flex h-[76px] w-[calc(100%-24px)] max-w-[476px] items-center gap-3 overflow-x-auto overscroll-x-contain rounded-t-[16px] border border-b-0 border-white/10 bg-[#141518] px-3.5 pt-1">
                {attachments.map((att) => (
                  <div
                    key={att.id}
                    className={`group relative h-[48px] w-[48px] shrink-0 rounded-[8px] border ${
                      att.error ? "border-[#ff5555]" : "border-white/15"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setLightboxUrl(att.previewUrl)}
                      aria-label={`Preview ${att.name}`}
                      className="relative h-full w-full touch-manipulation select-none overflow-hidden rounded-[7px] transition-transform duration-100 active:scale-[0.96] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
                    >
                      <img
                        src={att.previewUrl}
                        alt={att.name}
                        className={`h-full w-full object-cover ${att.uploading ? "opacity-55" : ""}`}
                      />
                      {att.uploading && (
                        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/50 text-[9px] font-medium text-[#f5f6f8]">
                          ...
                        </div>
                      )}
                      {att.error && (
                        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#2e1214]/80 text-[9px] font-medium text-[#ff5555]">
                          Err
                        </div>
                      )}
                      {att.kb && !att.uploading && !att.error && (
                        <span className="font-mono-tabular pointer-events-none absolute inset-x-0 bottom-0 bg-black/65 text-center text-[8.5px] leading-tight text-[#d2d6df]">
                          {att.kb}KB
                        </span>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setAttachments((prev) => prev.filter((x) => x.id !== att.id));
                      }}
                      aria-label={`Remove ${att.name}`}
                      className="absolute -right-2 -top-2 z-10 flex h-6 w-6 touch-manipulation select-none items-center justify-center rounded-full border border-white/20 bg-[#141518] text-white opacity-100 transition-[opacity,background-color,transform] duration-100 before:absolute before:-inset-2.5 before:content-[''] active:scale-[0.92] active:bg-[#2e1214] focus-visible:opacity-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:opacity-0 [@media(hover:hover)_and_(pointer:fine)]:group-hover:opacity-100 [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#2e1214]"
                    >
                      <X size={11} weight="bold" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div
              onClick={() => {
                if (!expanded && !isVoicePill) {
                  setExpanded(true);
                  setTimeout(() => textareaRef.current?.focus(), 40);
                }
              }}
              className={`kairo-dock-bar relative flex w-full flex-col justify-between overflow-hidden ${
                isVoicePill
                  ? "h-[48px] justify-center rounded-[24px] px-4 py-0"
                  : expanded
                  ? "is-expanded min-h-[118px] rounded-[22px] px-4 py-3"
                  : "h-[54px] cursor-text rounded-[27px] px-4 py-2"
              }`}
            >
              {isTranscribing ? (
                <div className="flex h-full items-center justify-between gap-2.5">
                  <div className="flex items-center gap-2.5">
                    <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-[#638cff] motion-reduce:animate-none" />
                    <span className="text-[13px] font-medium text-[#f5f6f8]">Transcribing voice...</span>
                  </div>
                </div>
              ) : listeningMode !== "none" ? (
                <div className="flex h-full items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="h-2.5 w-2.5 shrink-0 animate-pulse rounded-full bg-[#ff5555] motion-reduce:animate-none" />
                    <span className="truncate text-[13px] font-medium text-[#f5f6f8]">
                      {listeningMode === "video" ? (
                        "Listening + Live Cam..."
                      ) : (
                        <>
                          <span className="hidden [@media(hover:hover)_and_(pointer:fine)]:inline">
                            Listening — release Space to send
                          </span>
                          <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                            Listening — tap Stop to send
                          </span>
                        </>
                      )}
                    </span>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        e.currentTarget.blur();
                        spaceHeldRef.current = false;
                        void stopVoiceCapture(false);
                      }}
                      aria-label="Cancel voice recording"
                      title="Cancel"
                      className="relative flex h-[36px] w-[36px] shrink-0 touch-manipulation select-none items-center justify-center rounded-full bg-[#21242c] text-[#a6aab4] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                    >
                      <X size={15} />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        e.currentTarget.blur();
                        spaceHeldRef.current = false;
                        void stopVoiceCapture(true);
                      }}
                      aria-label="Finish speaking and send"
                      title="Finish speaking"
                      className="relative flex h-[36px] w-[36px] shrink-0 touch-manipulation select-none items-center justify-center rounded-full bg-[#ff5555] text-[#f5f6f8] transition-transform duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
                    >
                      <Stop weight="fill" size={14} />
                    </button>
                  </div>
                </div>
              ) : !expanded ? (
                <div className="flex h-full items-center justify-between gap-2">
                  <span className="truncate pl-1 text-[13.5px] text-[#828794]">
                    {videoArmed ? (
                      <>
                        <span className="hidden [@media(hover:hover)_and_(pointer:fine)]:inline">
                          Video armed — hold Space or tap Mic
                        </span>
                        <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                          Video armed — tap Mic to talk
                        </span>
                      </>
                    ) : (
                      "Ask Kairo anything..."
                    )}
                  </span>
                  <div className="flex shrink-0 items-center gap-2" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.currentTarget.blur();
                        setVideoArmed((v) => !v);
                      }}
                      aria-label={videoArmed ? "Disarm live camera" : "Arm live camera for voice"}
                      aria-pressed={videoArmed}
                      title={videoArmed ? "Disarm camera" : "Arm live camera for voice"}
                      className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] ${
                        videoArmed
                          ? "bg-[#f5f6f8] text-[#0f0f0f]"
                          : "bg-[#21242c] text-[#a6aab4] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                      }`}
                    >
                      <VideoCamera size={16} weight={videoArmed ? "fill" : "regular"} />
                    </button>
                    <button
                      type="button"
                      onContextMenu={(e) => e.preventDefault()}
                      onClick={(e) => {
                        e.currentTarget.blur();
                        void startVoiceCapture();
                      }}
                      aria-label="Start voice input"
                      title="Voice input (or hold Space)"
                      className="relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8]"
                    >
                      <Microphone size={16} />
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <textarea
                    ref={textareaRef}
                    value={text}
                    rows={2}
                    enterKeyHint="send"
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                        e.preventDefault();
                        handleSendText();
                      } else if (e.key === "Escape" && !text.trim() && attachments.length === 0) {
                        setExpanded(false);
                      }
                    }}
                    placeholder={
                      videoArmed
                        ? "Video armed — tap Mic to talk live, or type here..."
                        : "Ask Kairo anything..."
                    }
                    className="max-h-[38dvh] w-full resize-none overflow-y-auto overscroll-contain bg-transparent text-[16px] leading-relaxed text-[#f5f6f8] placeholder-[#828794] focus:outline-none [@media(hover:hover)_and_(pointer:fine)]:text-[14px]"
                  />

                  <div className="mt-2 flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        aria-label="Attach image"
                        title="Attach image"
                        className="relative flex h-9 w-9 touch-manipulation select-none items-center justify-center rounded-full bg-[#21242c] text-[#a6aab4] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                      >
                        <Plus size={16} />
                      </button>
                      <span
                        title="Automatic adaptive routing"
                        className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-[#828794]"
                      >
                        <SlidersHorizontal size={14} />
                        <span>Auto</span>
                      </span>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.currentTarget.blur();
                          setVideoArmed((v) => !v);
                        }}
                        aria-label={videoArmed ? "Disarm live camera" : "Arm live camera for voice"}
                        aria-pressed={videoArmed}
                        title={videoArmed ? "Disarm camera" : "Arm live camera for voice"}
                        className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] ${
                          videoArmed
                            ? "bg-[#f5f6f8] text-[#0f0f0f]"
                            : "bg-[#21242c] text-[#a6aab4] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                        }`}
                      >
                        <VideoCamera size={16} weight={videoArmed ? "fill" : "regular"} />
                      </button>
                      {hasText ? (
                        <button
                          type="button"
                          onClick={handleSendText}
                          disabled={isUploading}
                          aria-label={isUploading ? "Uploading image" : "Send message"}
                          title={isUploading ? "Uploading image..." : "Send"}
                          className="relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8]"
                        >
                          <ArrowUp size={16} weight="bold" />
                        </button>
                      ) : (
                        <button
                          type="button"
                          onContextMenu={(e) => e.preventDefault()}
                          onClick={(e) => {
                            e.currentTarget.blur();
                            void startVoiceCapture();
                          }}
                          aria-label="Start voice input"
                          title="Voice input (or hold Space)"
                          className="relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8]"
                        >
                          <Microphone size={16} />
                        </button>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {voiceNotice ? (
        <p className="relative z-50 mt-2.5 text-center text-[12px] text-[#f5f6f8]" role="status" aria-live="polite">
          {voiceNotice}
        </p>
      ) : !isRunning && !isVoicePill ? (
        <p className="mt-2.5 flex items-center justify-center gap-1.5 text-[12px] text-[#a6aab4]">
          {mobileOrbFirst && !hideRestingOrb ? (
            <span>
              {videoArmed ? "Tap to type · Hold orb for voice + cam" : "Tap to type · Hold orb to speak"}
            </span>
          ) : (
            <>
              <span className="hidden items-center gap-1.5 [@media(hover:hover)_and_(pointer:fine)]:flex">
                <span>Hold</span>
                <kbd className="font-mono-tabular rounded-[5px] border border-white/22 bg-[#1a1c22] px-1.5 py-0.5 text-[11px] font-medium leading-none text-[#f5f6f8]">
                  Space
                </kbd>
                <span>{videoArmed ? "for voice + live camera search" : "to use voice search"}</span>
              </span>
              <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                {videoArmed ? "Tap Mic for voice + live camera" : "Tap Mic to speak · Hold orb for voice"}
              </span>
            </>
          )}
        </p>
      ) : null}

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          void handleAttachFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {lightboxUrl && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Attachment preview"
          onClick={() => setLightboxUrl(null)}
          className="pointer-events-auto fixed inset-0 z-[70] flex items-center justify-center overscroll-contain bg-black/85 p-[max(1.25rem,env(safe-area-inset-top))] pb-[max(1.25rem,env(safe-area-inset-bottom))]"
        >
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setLightboxUrl(null);
            }}
            aria-label="Close preview"
            className="fixed right-[max(1rem,env(safe-area-inset-right))] top-[max(1rem,env(safe-area-inset-top))] z-10 flex h-11 w-11 touch-manipulation select-none items-center justify-center rounded-full border border-white/20 bg-[#181a1f]/90 text-[#f5f6f8] transition-[background-color,transform] duration-100 active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#21242b]"
          >
            <X size={20} />
          </button>
          <img
            src={lightboxUrl}
            alt="Attachment preview"
            onClick={(e) => e.stopPropagation()}
            className="max-h-[82dvh] max-w-[92vw] rounded-xl border border-white/15 object-contain"
          />
        </div>
      )}
    </div>
  );
});
