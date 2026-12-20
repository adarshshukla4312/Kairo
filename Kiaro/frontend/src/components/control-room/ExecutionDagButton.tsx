import { GitBranch } from "@phosphor-icons/react";

interface ExecutionDagButtonProps {
  active?: boolean;
  onClick: () => void;
  label?: string;
}

/**
 * Tactile dark-pill Execution DAG trigger matching the clean matte-dark + crisp-rim reference.
 */
export function ExecutionDagButton({
  active = false,
  onClick,
  label = "Execution DAG",
}: ExecutionDagButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`inline-flex min-h-[44px] max-w-full select-none touch-manipulation items-center gap-2 whitespace-nowrap rounded-full border px-4 text-[13px] font-medium tracking-[-0.01em] transition-[color,background-color,border-color,transform] duration-100 ease-out active:scale-[0.96] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] sm:min-h-[36px] ${
        active
          ? "border-white/55 bg-[#202229] text-[#ffffff] active:bg-[#2a2d36]"
          : "border-white/22 bg-[#141414] text-[#f5f6f8] hover:border-white/40 hover:bg-[#1c1d22] active:border-white/55 active:bg-[#242730]"
      }`}
    >
      <span className="truncate">{label}</span>
      <GitBranch size={15} weight="regular" aria-hidden="true" className="shrink-0" />
    </button>
  );
}
