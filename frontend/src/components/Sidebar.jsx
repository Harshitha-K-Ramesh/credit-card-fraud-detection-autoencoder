import {
  Activity,
  Award,
  Cpu,
  Database,
  FileSearch,
  Home,
  Info,
  LayoutDashboard,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import { useState } from "react";

export const NAV_ITEMS = [
  { id: "home", label: "Home & Pipeline", icon: Home },
  { id: "dashboard", label: "Fraud Dashboard", icon: LayoutDashboard },
  { id: "dataset", label: "Dataset Info", icon: Database },
  { id: "architecture", label: "Model Architecture", icon: Cpu },
  { id: "training", label: "Model Training", icon: Activity },
  { id: "analysis", label: "Transaction Analysis", icon: FileSearch },
  { id: "evaluation", label: "Model Evaluation", icon: Award },
  { id: "about", label: "About Project", icon: Info },
];

export default function Sidebar({ activePage, onNavigate, modelSummary }) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleSelect = (id) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  const navContent = (
    <div className="flex flex-col h-full">
      <div className="p-5 border-b border-slate-800/80">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-400 via-blue-500 to-purple-600 flex items-center justify-center shadow-glowCyan">
            <ShieldCheck className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="font-bold text-base tracking-tight text-white">SentinelAE</div>
            <div className="text-[11px] text-cyan-300/80 font-mono">
              Autoencoder Fraud AI
            </div>
          </div>
        </div>
      </div>

      <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => handleSelect(item.id)}
              className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all ${
                active
                  ? "bg-gradient-to-r from-cyan-500/20 via-blue-500/15 to-purple-500/15 text-cyan-200 border border-cyan-400/35 shadow-glowCyan"
                  : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent"
              }`}
            >
              <Icon className={`w-4 h-4 ${active ? "text-cyan-400" : "text-slate-400"}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {modelSummary && (
        <div className="p-4 border-t border-slate-800/80">
          <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 text-xs space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Active Model</span>
              <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                Ready
              </span>
            </div>
            <div className="text-slate-200 font-medium truncate">
              {modelSummary.best_experiment_name}
            </div>
            <div className="text-[11px] text-slate-400 font-mono">
              Latent: {modelSummary.architecture?.latent_dim}D • Metric:{" "}
              {modelSummary.score_metric?.toUpperCase()}
            </div>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <>
      {/* Mobile Header */}
      <div className="lg:hidden sticky top-0 z-40 flex items-center justify-between px-4 py-3 bg-[#060c1d]/90 backdrop-blur-md border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400 to-purple-600 flex items-center justify-center">
            <ShieldCheck className="w-4 h-4 text-white" />
          </div>
          <span className="font-bold text-white">SentinelAE</span>
        </div>
        <button
          onClick={() => setMobileOpen(!mobileOpen)}
          className="p-2 rounded-lg bg-slate-800/70 text-slate-200"
          aria-label="Toggle navigation"
        >
          {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div className="w-72 bg-[#060c1d] border-r border-slate-800 h-full">
            {navContent}
          </div>
          <div
            className="flex-1 bg-black/60 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
        </div>
      )}

      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-[#060c1d]/90 backdrop-blur-xl border-r border-slate-800/80 z-30">
        {navContent}
      </aside>
    </>
  );
}
