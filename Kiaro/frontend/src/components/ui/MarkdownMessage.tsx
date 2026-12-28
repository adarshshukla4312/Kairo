import { useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { cn } from "@/lib/utils";

const MATH_HINT_RE = /[\\^_{}=<>±×÷∑∫√∞≤≥≠≈]/;

/**
 * Normalizes common LLM Markdown and LaTeX glitches outside fenced and inline code spans:
 * - Protects code spans/fences with placeholders (never splitting and `.trim()`-ing fragments,
 *   which previously stripped spaces after `- ` before inline code and collapsed nested lists).
 * - Converts `\(...\)` and `\[...\]` into KaTeX-parsed `$...$` / `$$...$$`.
 * - Escapes currency `$` tokens so prices never turn into math.
 * - Fixes collapsed inline bullets, inline numbered lists, and glued `**Bottom line:**` lead-ins
 *   using horizontal whitespace only so existing nested list indentation stays intact.
 */
export function normalizeMarkdown(raw: string): string {
  if (!raw) return "";
  let out = raw.replace(/\r\n/g, "\n");

  const codeSlots: string[] = [];
  const stashCode = (code: string): string => {
    const token = `\u0000CODE${codeSlots.length}\u0000`;
    codeSlots.push(code);
    return token;
  };
  out = out.replace(/(```[\s\S]*?```|`[^`\n]+`)/g, (match) => stashCode(match));

  const mathSlots: string[] = [];
  const stashMath = (expr: string, display: boolean): string => {
    const inner = expr.trim();
    const token = `\u0000MATH${mathSlots.length}\u0000`;
    mathSlots.push(display ? `\n\n$$\n${inner}\n$$\n\n` : `$${inner}$`);
    return token;
  };

  // Convert \[ ... \] display math (supports multi-line).
  out = out.replace(/\\\[([\s\S]+?)\\\]/g, (_, body: string) => stashMath(body, true));
  // Stash existing $$ ... $$ display math untouched.
  out = out.replace(/\$\$([\s\S]+?)\$\$/g, (_, body: string) => stashMath(body, true));
  // Convert \( ... \) inline math (e.g. gpt-oss-120b output).
  out = out.replace(/\\\(([\s\S]+?)\\\)/g, (_, body: string) => stashMath(body, false));

  // Protect real single-dollar math spans and escape bare currency dollars (e.g. "$10 and $20").
  out = out.replace(/(?<!\\)\$([^$\n]+?)(?<!\\)\$/g, (full, body: string) => {
    const trimmed = body.trim();
    const looksCurrency = /^\d[\d.,]*(?:\s|$)/.test(body) && !MATH_HINT_RE.test(body);
    if (
      !looksCurrency &&
      trimmed &&
      trimmed === body &&
      (MATH_HINT_RE.test(body) ||
        (/^[a-zA-Z0-9\s+\-*/(),.'^_]+$/.test(body) && /[+\-*/=^_]|^[a-zA-Z]$/.test(body)))
    ) {
      return stashMath(body, false);
    }
    return full.replace(/\$/g, "\\$");
  });
  // Escape any remaining isolated currency sign before a digit (e.g. "$500").
  out = out.replace(/(?<!\\)\$(?=\d)/g, "\\$");

  // Split inline bullets after sentence-ending punctuation on the SAME line only (preserve indented nested lists!).
  out = out.replace(/([.!?;:])[ \t]+[-•][ \t]+(?=[A-Z0-9*`"'([\u0000])/g, "$1\n- ");
  // Split inline numbered list items (e.g. "Step one. 2. Step two.") on the SAME line only.
  out = out.replace(/([.!?;:])[ \t]+(\d{1,2}\.[ \t]+)(?=[A-Z0-9*`\u0000])/g, "$1\n$2");
  // Separate common closing takeaway lead-ins onto a fresh paragraph.
  out = out.replace(
    /([.!?])[ \t]+(\*\*(?:Bottom line|Summary|Key takeaway|Takeaway|Safety note|Important|Warning|Note|Recommendation|Action):?\*\*)/gi,
    "$1\n\n$2"
  );

  // Ensure a blank line precedes the first line of a top-level bullet or ordered list after non-list prose.
  const lines = out.split("\n");
  const fixed: string[] = [];
  for (const line of lines) {
    const isListItem = /^\s*(?:[-*+]\s+|\d{1,2}\.\s+)/.test(line);
    const prev = fixed.length > 0 ? fixed[fixed.length - 1] : "";
    const prevIsBlank = prev.trim() === "";
    const prevIsList = /^\s*(?:[-*+]\s+|\d{1,2}\.\s+)/.test(prev);
    const isNested = /^[ \t]{2,}(?:[-*+]\s+|\d{1,2}\.\s+)/.test(line);
    if (isListItem && !isNested && prev !== "" && !prevIsBlank && !prevIsList) {
      fixed.push("");
    }
    fixed.push(line);
  }
  out = fixed.join("\n").replace(/\n{3,}/g, "\n\n").trim();

  // Restore math spans first, then code spans (so code stays verbatim).
  out = out.replace(/\u0000MATH(\d+)\u0000/g, (_, idx: string) => mathSlots[Number(idx)] ?? "");
  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx: string) => codeSlots[Number(idx)] ?? "");
  return out;
}

const MARKDOWN_COMPONENTS: Components = {
  p: ({ children }) => <p className="mb-3 leading-[1.68] last:mb-0">{children}</p>,
  strong: ({ children }) => <strong className="font-semibold text-[#f5f6f8]">{children}</strong>,
  em: ({ children }) => <em className="italic text-[#d6dae4]">{children}</em>,
  h1: ({ children }) => (
    <h1 className="mb-2.5 mt-4 text-[17px] font-semibold tracking-[-0.015em] text-[#f5f6f8] first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mb-2 mt-4 text-[15.5px] font-semibold tracking-[-0.01em] text-[#f5f6f8] first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mb-1.5 mt-3 text-[14.5px] font-semibold text-[#f5f6f8] first:mt-0">
      {children}
    </h3>
  ),
  ul: ({ children }) => (
    <ul className="mb-3 list-disc space-y-1.5 pl-5 marker:text-[#638cff]/80 last:mb-0">{children}</ul>
  ),
  ol: ({ children }) => (
    <ol className="mb-3 list-decimal space-y-1.5 pl-5 marker:text-[#828794] last:mb-0">{children}</ol>
  ),
  li: ({ children }) => (
    <li className="leading-[1.64] pl-0.5 [&>p]:mb-1 [&>p:last-child]:mb-0 [&_ul]:mt-1.5 [&_ul]:mb-0 [&_ol]:mt-1.5 [&_ol]:mb-0">
      {children}
    </li>
  ),
  blockquote: ({ children }) => (
    <blockquote className="mb-3 border-l-2 border-[#638cff]/60 pl-3.5 text-[#c8cdd8] last:mb-0">
      {children}
    </blockquote>
  ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-[#8cb0ff] underline decoration-[#638cff]/45 underline-offset-2 transition-colors hover:text-[#b2cbff] hover:decoration-[#8cb0ff]"
    >
      {children}
    </a>
  ),
  code: ({ className, children, ...props }) => {
    const isBlock = Boolean(className && /language-/.test(className));
    if (isBlock) {
      return (
        <code className={cn("font-mono-tabular text-[12.5px] text-[#e5e9f2]", className)} {...props}>
          {children}
        </code>
      );
    }
    return (
      <code
        className="font-mono-tabular rounded-[5px] border border-white/[0.09] bg-white/[0.055] px-1.5 py-[1px] text-[0.88em] text-[#e6ebf5]"
        {...props}
      >
        {children}
      </code>
    );
  },
  pre: ({ children }) => (
    <pre className="mb-3 overflow-x-auto overscroll-x-contain rounded-[10px] border border-white/[0.09] bg-[#14161c] p-3.5 text-[12.5px] leading-[1.55] text-[#e5e9f2] last:mb-0">
      {children}
    </pre>
  ),
  hr: () => <hr className="my-4 border-white/[0.08]" />,
  table: ({ children }) => (
    <div className="mb-3 overflow-x-auto overscroll-x-contain rounded-[10px] border border-white/[0.08] last:mb-0">
      <table className="w-full border-collapse text-left text-[13px]">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-white/[0.035] text-[#d6dae4]">{children}</thead>,
  th: ({ children }) => (
    <th className="border-b border-white/[0.09] px-3 py-2 font-medium">{children}</th>
  ),
  td: ({ children }) => (
    <td className="border-b border-white/[0.06] px-3 py-2 align-top text-[#d2d6df] last:border-b-0">
      {children}
    </td>
  ),
};

interface MarkdownMessageProps {
  content: string;
  className?: string;
}

export function MarkdownMessage({ content, className }: MarkdownMessageProps) {
  const normalized = useMemo(() => normalizeMarkdown(content), [content]);

  if (!normalized) return null;

  return (
    <div
      data-slot="markdown-message"
      className={cn("min-w-0 break-words [overflow-wrap:anywhere]", className)}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}
        components={MARKDOWN_COMPONENTS}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
}
