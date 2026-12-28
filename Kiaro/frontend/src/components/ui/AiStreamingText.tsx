import { useEffect, useMemo, useRef, useState } from "react";
import { MarkdownMessage, normalizeMarkdown } from "./MarkdownMessage";

interface AiStreamingTextProps {
  text: string;
  mode?: "word" | "character";
  speed?: number;
  animate?: boolean;
  onComplete?: () => void;
  className?: string;
}

/**
 * Splits normalized Markdown so inline bold/code/link/math spans reveal atomically
 * without flashing raw `**`, `` ` ``, or `$...\times...$` markers mid-stream.
 */
function tokenizeMarkdownStream(text: string): string[] {
  const tokens: string[] = [];
  const pattern = /(\$\$[\s\S]+?\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$|\*\*[^*\n]+\*\*|`[^`\n]+`|\[[^\]\n]+\]\([^)\n]+\)|\s+|[^\s]+)/g;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    tokens.push(match[0]);
  }
  return tokens.length > 0 ? tokens : [text];
}

export function AiStreamingText({
  text,
  mode = "word",
  speed = 16,
  animate = true,
  onComplete,
  className = "",
}: AiStreamingTextProps) {
  const normalized = useMemo(() => normalizeMarkdown(text), [text]);
  const [displayed, setDisplayed] = useState(animate ? "" : normalized);
  const [isComplete, setIsComplete] = useState(!animate);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!animate || prefersReduced || !normalized) {
      setDisplayed(normalized);
      setIsComplete(true);
      onCompleteRef.current?.();
      return;
    }

    const tokens = mode === "word" ? tokenizeMarkdownStream(normalized) : Array.from(normalized);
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
  }, [normalized, mode, speed, animate]);

  return (
    <div
      data-slot="ai-streaming-text"
      role="status"
      aria-live="polite"
      className={`min-w-0 break-words [overflow-wrap:anywhere] ${className}`.trim()}
    >
      <MarkdownMessage content={displayed} />
      {!isComplete && (
        <span
          aria-hidden="true"
          className="mt-1.5 inline-block h-[3px] w-4 animate-pulse rounded-full bg-[#638cff]"
        />
      )}
    </div>
  );
}
