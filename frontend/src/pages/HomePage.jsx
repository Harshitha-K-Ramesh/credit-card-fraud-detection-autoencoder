import { motion } from "framer-motion";
import {
  ArrowRight,
  Cpu,
  Database,
  FileSearch,
  Lock,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import AcademicBanner from "../components/AcademicBanner";
import AnimatedCounter from "../components/AnimatedCounter";
import AnimatedPipeline from "../components/AnimatedPipeline";
import GlassCard from "../components/GlassCard";

export default function HomePage({ overview, onNavigate }) {
  const ds = overview?.dataset_overview;
  const kpis = overview?.dashboard_kpis;
  const model = overview?.model_summary;
  const tm = kpis?.test_metrics;

  return (
    <div className="space-y-6">
      <AcademicBanner />

      {/* Hero Section */}
      <motion.div
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        className="relative overflow-hidden rounded-3xl border border-cyan-500/25 bg-gradient-to-br from-[#0b1530] via-[#070d1f] to-[#120b29] p-6 sm:p-10"
      >
        <div className="absolute -top-24 -right-24 w-72 h-72 rounded-full bg-cyan-500/15 blur-3xl pointer-events-none" />
        <div className="absolute -bottom-24 -left-24 w-72 h-72 rounded-full bg-purple-600/15 blur-3xl pointer-events-none" />

        <div className="relative z-10 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-400/30 text-cyan-300 text-xs font-medium mb-4">
            <Sparkles className="w-3.5 h-3.5" />
            Deep Learning Anomaly Detection • PyTorch Autoencoder
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-white leading-tight">
            Credit Card Fraud Detection{" "}
            <span className="gradient-text">Using Deep Learning</span>
          </h1>

          <p className="mt-4 text-slate-300 text-sm sm:text-base leading-relaxed max-w-3xl">
            {overview?.project_info?.problem_statement}
          </p>

          <div className="mt-6 flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate("analysis")}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-sm shadow-glowCyan transition-all"
            >
              <FileSearch className="w-4 h-4" />
              Analyze Transactions
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => onNavigate("dashboard")}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-slate-900/80 hover:bg-slate-800 border border-slate-700 text-slate-100 font-semibold text-sm transition-all"
            >
              Explore Fraud Dashboard
            </button>
            <button
              onClick={() => onNavigate("evaluation")}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-purple-500/10 hover:bg-purple-500/20 border border-purple-400/30 text-purple-200 font-semibold text-sm transition-all"
            >
              View Test Metrics
            </button>
          </div>
        </div>
      </motion.div>

      {/* Key Highlight Metrics Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <GlassCard delay={0.05}>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>ULB Historical Dataset</span>
            <Database className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-2xl sm:text-3xl font-bold text-white">
            <AnimatedCounter value={ds?.total_transactions || 0} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {ds?.normal_transactions?.toLocaleString()} normal •{" "}
            <span className="text-rose-400 font-medium">
              {ds?.fraudulent_transactions?.toLocaleString()} fraud ({ds?.fraud_percentage}%)
            </span>
          </div>
        </GlassCard>

        <GlassCard delay={0.1}>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Unseen Test ROC-AUC</span>
            <Cpu className="w-4 h-4 text-blue-400" />
          </div>
          <div className="text-2xl sm:text-3xl font-bold text-cyan-300">
            <AnimatedCounter value={tm?.roc_auc || 0} decimals={2} suffix="%" />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            PR-AUC:{" "}
            <span className="text-purple-300 font-medium">
              {tm?.pr_auc?.toFixed(2)}%
            </span>{" "}
            • Acc: {tm?.accuracy?.toFixed(2)}%
          </div>
        </GlassCard>

        <GlassCard delay={0.15}>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Unseen Test F1-Score</span>
            <ShieldAlert className="w-4 h-4 text-purple-400" />
          </div>
          <div className="text-2xl sm:text-3xl font-bold text-purple-300">
            <AnimatedCounter value={tm?.f1_score || 0} decimals={2} suffix="%" />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Precision: {tm?.precision?.toFixed(2)}% • Recall: {tm?.recall?.toFixed(2)}%
          </div>
        </GlassCard>

        <GlassCard delay={0.2}>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Optimized Latent Space</span>
            <Lock className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl sm:text-3xl font-bold text-emerald-300">
            {model?.architecture?.latent_dim || 0}D Bottleneck
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {model?.experiments_count} architectures benchmarked •{" "}
            {model?.architecture?.compression_ratio}× compression
          </div>
        </GlassCard>
      </div>

      {/* Animated Working Pipeline ("How the System Works") */}
      <AnimatedPipeline overview={overview} />
    </div>
  );
}
