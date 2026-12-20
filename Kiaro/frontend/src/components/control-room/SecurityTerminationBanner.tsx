import { ShieldSlash } from "@phosphor-icons/react";
import type { SecurityVerdict } from "../../types/kairo";

interface SecurityTerminationBannerProps {
  security: SecurityVerdict;
  message: string;
}

export function SecurityTerminationBanner({ security, message }: SecurityTerminationBannerProps) {
  return (
    <div
      role="alert"
      className="min-w-0 rounded-[12px] border border-[#ff5555] bg-[#2e1214] px-3.5 py-3 text-[#f5f6f8] sm:px-4 sm:py-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-[#ff5555]">
          <ShieldSlash size={18} weight="duotone" aria-hidden="true" className="shrink-0" />
          <span className="min-w-0 break-words text-[13px] font-semibold">
            Air-Gap Security Termination
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
          <span className="font-mono-tabular max-w-full break-all rounded-full border border-[#ff5555]/50 bg-[#0f0f0f]/50 px-2.5 py-0.5 text-[11px] font-medium uppercase text-[#ff5555]">
            {security.source}
          </span>
          <span className="font-mono-tabular max-w-full break-words rounded-full border border-[#ff5555]/40 bg-[#0f0f0f]/50 px-2.5 py-0.5 text-[11px] text-[#f5f6f8]">
            p_mal={security.malicious_prob.toFixed(2)} • 0 Models Called
          </span>
        </div>
      </div>
      <p className="mt-2 max-w-[68ch] break-words text-[13.5px] leading-relaxed text-[#f5f6f8]">
        {message}
      </p>
    </div>
  );
}
