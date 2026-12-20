import { useEffect, useRef, useState } from "react";

interface AiStreamingTextProps {
  text: string;
  mode?: "word" | "character";
  speed?: number;
  animate?: boolean;
  onComplete?: () => void;
  className?: string;
}

export function AiStreamingText({
  text,
  mode = "word",
  speed = 18,
  animate = true,
  onComplete,
  className = "",
}: AiStreamingTextProps) {
  const [displayed, setDisplayed] = useState(animate ? "" : text);
  const [isComplete, setIsComplete] = useState(!animate);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!animate || prefersReduced || !text) {
      setDisplayed(text);
      setIsComplete(true);
      onCompleteRef.current?.();
      return;
    }

    const tokens = mode === "word" ? text.split(/(\s+)/) : Array.from(text);
    let idx = 0;
    let lastTime = performance.now();
    let rafId = 0;

    setDisplayed("");
    setIsComplete(false);

    const step = (now: number) => {
      if (now - lastTime >= speed) {
        const steps = Math.max(1, Math.floor((now - lastTime) / speed));
        idx = Math.min(tokens.length, idx + steps);
        lastTime = now;
        setDisplayed(tokens.slice(0, idx).join(""));
      }
      if (idx < tokens.length) {
        rafId = requestAnimationFrame(step);
      } else {
        setIsComplete(true);
        onCompleteRef.current?.();
      }
    };

    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [text, mode, speed, animate]);

  return (
    <span
      data-slot="ai-streaming-text"
      role="status"
      aria-live="polite"
      className={`break-words [overflow-wrap:anywhere] ${className}`.trim()}
    >
      {displayed}
      {!isComplete && (
        <span
          aria-hidden="true"
          className="ml-0.5 inline-block h-[1.1em] w-[2px] animate-pulse bg-[#638cff] align-middle"
        />
      )}
    </span>
  );
}
