import { CheckCircle2, Database, ExternalLink, Layers, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import AnimatedCounter from "../components/AnimatedCounter";
import GlassCard from "../components/GlassCard";

export default function DatasetPage({ dataset }) {
  if (!dataset) {
    return <div className="text-slate-400">Loading dataset information...</div>;
  }

  const s = dataset.summary;
  const splits = dataset.split_stats;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white">
            Dataset Information & Zero-Leakage Splits
          </h1>
          <p className="text-sm text-slate-400 mt-1">{s.dataset_name}</p>
        </div>
        <a
          href={s.kaggle_reference}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 border border-slate-700 hover:border-cyan-400/50 text-xs font-medium text-cyan-300 transition-colors"
        >
          Kaggle Reference <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </div>

      {/* Source Banner */}
      <GlassCard className="border-cyan-500/25">
        <div className="flex items-start gap-3">
          <Database className="w-5 h-5 text-cyan-400 mt-0.5 shrink-0" />
          <div className="text-sm space-y-1">
            <div className="font-semibold text-white">Automated Acquisition Source</div>
            <div className="text-slate-300">{s.source_used}</div>
            <div className="text-xs text-slate-400">
              Time span: {s.time_span_hours} hours (2 days of European cardholder transactions) •
              Missing values: {s.missing_values_total} • Raw exact duplicates removed before
              splitting: {s.duplicate_rows_raw.toLocaleString()}
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Summary Counts */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <GlassCard>
          <div className="text-xs text-slate-400">Total Transactions</div>
          <div className="text-3xl font-bold text-white mt-1">
            <AnimatedCounter value={s.total_transactions} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {splits.rows_after_dedup.toLocaleString()} unique after deduplication
          </div>
        </GlassCard>

        <GlassCard>
          <div className="text-xs text-slate-400">Input Features</div>
          <div className="text-3xl font-bold text-cyan-300 mt-1">
            {s.num_features} → {splits.engineered_feature_count}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Time, V1–V28 (PCA), Amount → 31D engineered
          </div>
        </GlassCard>

        <GlassCard>
          <div className="text-xs text-slate-400">Legitimate Transactions</div>
          <div className="text-3xl font-bold text-emerald-300 mt-1">
            <AnimatedCounter value={s.normal_transactions} />
          </div>
          <div className="text-xs text-slate-400 mt-1">{s.normal_percentage}% of dataset</div>
        </GlassCard>

        <GlassCard>
          <div className="text-xs text-slate-400">Fraudulent Transactions</div>
          <div className="text-3xl font-bold text-rose-400 mt-1">
            <AnimatedCounter value={s.fraudulent_transactions} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {s.fraud_percentage}% ({s.imbalance_ratio})
          </div>
        </GlassCard>
      </div>

      {/* Zero-Leakage Split Breakdown & Preprocessing Steps */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <div className="flex items-center gap-2 mb-4">
            <Layers className="w-4 h-4 text-purple-400" />
            <h2 className="text-base font-semibold text-white">
              Zero-Leakage Train / Validation / Test Split
            </h2>
          </div>

          <div className="space-y-3 text-sm">
            <div className="p-3.5 rounded-xl bg-emerald-500/10 border border-emerald-500/25">
              <div className="flex justify-between font-semibold text-emerald-300">
                <span>Training Set (Normal Transactions Only)</span>
                <span className="font-mono">
                  {splits.train_normal_only_used.toLocaleString()}
                </span>
              </div>
              <p className="text-xs text-slate-300 mt-1">
                Autoencoder learns ONLY normal transaction manifolds.{" "}
                {splits.train_frauds_excluded_from_training} frauds in the 70% train pool were
                excluded so training remains strictly unsupervised.
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-blue-500/10 border border-blue-500/25">
              <div className="flex justify-between font-semibold text-blue-300">
                <span>Validation Set (Architecture & Threshold Tuning)</span>
                <span className="font-mono">{splits.val_total.toLocaleString()}</span>
              </div>
              <p className="text-xs text-slate-300 mt-1">
                {splits.val_normal.toLocaleString()} normal + {splits.val_fraud} fraud. Used
                exclusively to rank 10 Autoencoder experiments and select the anomaly threshold.
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-purple-500/10 border border-purple-500/25">
              <div className="flex justify-between font-semibold text-purple-300">
                <span>Held-Out Test Set (Completely Unseen)</span>
                <span className="font-mono">{splits.test_total.toLocaleString()}</span>
              </div>
              <p className="text-xs text-slate-300 mt-1">
                {splits.test_normal.toLocaleString()} normal + {splits.test_fraud} fraud.
                Evaluated exactly once after final model & threshold selection.
              </p>
            </div>
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center gap-2 mb-4">
            <ShieldAlert className="w-4 h-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-white">
              Automated Preprocessing Pipeline
            </h2>
          </div>
          <ul className="space-y-2.5 text-sm text-slate-300">
            {dataset.preprocessing_steps.map((step, i) => (
              <li key={i} className="flex items-start gap-2.5">
                <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
                <span>{step}</span>
              </li>
            ))}
          </ul>

          <div className="mt-4 pt-4 border-t border-slate-800 grid grid-cols-3 gap-2 text-xs">
            <div className="bg-slate-900/70 rounded-lg p-2.5">
              <div className="text-slate-400">Mean Normal Amt</div>
              <div className="font-mono font-semibold text-white">
                ${s.amount_stats.normal.mean.toFixed(2)}
              </div>
            </div>
            <div className="bg-slate-900/70 rounded-lg p-2.5">
              <div className="text-slate-400">Mean Fraud Amt</div>
              <div className="font-mono font-semibold text-rose-300">
                ${s.amount_stats.fraud.mean.toFixed(2)}
              </div>
            </div>
            <div className="bg-slate-900/70 rounded-lg p-2.5">
              <div className="text-slate-400">Max Amount</div>
              <div className="font-mono font-semibold text-cyan-300">
                ${s.amount_stats.overall.max.toLocaleString()}
              </div>
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Top Discriminative Features */}
      <GlassCard>
        <h2 className="text-base font-semibold text-white">
          Top Features Shifting Between Legitimate and Fraudulent Transactions
        </h2>
        <p className="text-xs text-slate-400 mb-4">
          Standardized mean shift (|z-shift|) between fraud and normal distributions
        </p>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={s.top_discriminative_features}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis dataKey="feature" stroke="#94a3b8" fontSize={12} />
              <YAxis stroke="#94a3b8" fontSize={12} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0a1124",
                  borderColor: "#334155",
                  borderRadius: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Bar
                dataKey="abs_z_shift"
                name="|Mean Shift| (Std Units)"
                fill="#a855f7"
                radius={[6, 6, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </GlassCard>
    </div>
  );
}
