import { ChartBar, ChatCircleText, Clock, Scales } from "@phosphor-icons/react";

export type ControlRoomTab = "chat" | "compare" | "benchmarks";

interface TopControlBarProps {
  activeTab: ControlRoomTab;
  onTabChange: (tab: ControlRoomTab) => void;
  onOpenTraces: () => void;
}

export function TopControlBar({
  activeTab,
  onTabChange,
  onOpenTraces,
}: TopControlBarProps) {
  const tabs: Array<{
    id: ControlRoomTab;
    label: string;
    Icon: typeof ChatCircleText;
  }> = [
    { id: "chat", label: "Chat", Icon: ChatCircleText },
    { id: "compare", label: "Compare", Icon: Scales },
    { id: "benchmarks", label: "Benchmarks", Icon: ChartBar },
  ];

  return (
    <header className="shrink-0 border-b border-[#1c1e24] bg-[#0f0f0f]/80 pt-[env(safe-area-inset-top,0px)] pl-[max(0.75rem,env(safe-area-inset-left,0px))] pr-[max(0.75rem,env(safe-area-inset-right,0px))] backdrop-blur-md sm:pl-[max(1rem,env(safe-area-inset-left,0px))] sm:pr-[max(1rem,env(safe-area-inset-right,0px))] lg:pl-[max(1.5rem,env(safe-area-inset-left,0px))] lg:pr-[max(1.5rem,env(safe-area-inset-right,0px))]">
      <div className="flex h-[56px] w-full items-center justify-between gap-2 sm:gap-4">
        {/* Left: Responsive KAIRO mark (symbol on narrow phones, full lockup on sm+) */}
        <div className="flex shrink-0 items-center">
          <a
            href="#top"
            aria-label="KAIRO Home"
            onClick={(e) => {
              e.preventDefault();
              onTabChange("chat");
            }}
            className="flex min-h-[44px] min-w-[44px] select-none touch-manipulation items-center justify-center rounded-[8px] transition-[transform,opacity] duration-100 ease-out active:scale-[0.95] active:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] sm:min-w-0 sm:justify-start"
          >
            <img
              src="/brand/kairo-symbol-small.svg"
              alt="KAIRO"
              className="h-[24px] w-[24px] sm:hidden"
            />
            <img
              src="/brand/kairo-lockup-dark.svg"
              alt="KAIRO"
              className="hidden h-[26px] w-auto sm:block md:h-[28px]"
            />
          </a>
        </div>

        {/* Center: Navigation with Phosphor icons + active bottom hairline */}
        <nav
          aria-label="Primary views"
          className="flex h-full min-w-0 items-center gap-1 min-[430px]:gap-1.5 sm:gap-5 md:gap-7"
        >
          {tabs.map(({ id, label, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                aria-label={label}
                aria-current={active ? "page" : undefined}
                title={label}
                onClick={() => onTabChange(id)}
                className={`relative flex h-full min-h-[44px] min-w-[44px] shrink-0 select-none touch-manipulation items-center justify-center gap-1.5 whitespace-nowrap px-2 text-[12px] font-medium transition-[color,transform,opacity] duration-100 ease-out active:scale-[0.96] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] sm:min-w-0 sm:px-1 sm:text-[13px] ${
                  active ? "text-[#f5f6f8]" : "text-[#828794] hover:text-[#f5f6f8]"
                }`}
              >
                <Icon size={17} weight={active ? "fill" : "regular"} className="shrink-0 min-[430px]:h-[15px] min-[430px]:w-[15px]" />
                <span className="hidden min-[430px]:inline">{label}</span>
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-1 bottom-0 h-[1.5px] bg-[#638cff] sm:inset-x-0"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Right: Session History trigger */}
        <div className="flex shrink-0 items-center">
          <button
            type="button"
            aria-label="History"
            title="Session History"
            onClick={onOpenTraces}
            className="inline-flex min-h-[44px] min-w-[44px] shrink-0 select-none touch-manipulation items-center justify-center gap-1.5 rounded-[8px] px-2 text-[12.5px] font-medium text-[#828794] transition-[color,background-color,transform] duration-100 ease-out hover:bg-white/[0.04] hover:text-[#f5f6f8] active:scale-[0.95] active:bg-white/[0.08] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#638cff] sm:min-w-0 sm:px-2.5"
          >
            <Clock size={16} className="shrink-0 sm:h-[14px] sm:w-[14px]" />
            <span className="hidden sm:inline">History</span>
          </button>
        </div>
      </div>
    </header>
  );
}
