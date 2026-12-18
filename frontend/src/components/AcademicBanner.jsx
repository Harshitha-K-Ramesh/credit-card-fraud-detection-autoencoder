import { AlertTriangle } from "lucide-react";

export default function AcademicBanner({ compact = false }) {
  return (
    <div
      className={`rounded-xl border border-amber-400/30 bg-amber-500/10 text-amber-200 ${
        compact ? "px-3.5 py-2 text-xs" : "px-4 py-3 text-sm"
      } flex items-start gap-3`}
    >
      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
      <div>
        <span className="font-semibold text-amber-300">Academic Demonstration Notice: </span>
        This application is built for academic Deep Learning research and education only. It is
        not a production banking security system and must not be used for real-world payment
        authorization.
      </div>
    </div>
  );
}
