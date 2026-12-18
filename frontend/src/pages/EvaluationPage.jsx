import { CheckCircle2, HelpCircle, Info, Target } from "lucide-react";
import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import GlassCard from "../components/GlassCard";

export default function EvaluationPage({ evaluationData }) {
  const [activeSplit, setActiveSplit] = useState("test");

  if (!evaluationData) {
    return <div className="text-slate-400">Loading model evaluation...</div>;
  }

  const evalRoot = evaluationData.evaluation;
  const activeReport = evalRoot[activeSplit];
  const m = activeReport.metrics;
  const cm = m.confusion_matrix;
  const trainNorm = evalRoot.train_normal_score_summary;
  const explanations = evaluationData.metric_explanations || [];

  const targetCards = [
    { label: "Accuracy", val: m.accuracy, target: true },
    { label: "Precision", val: m.precision, target: true },
    { label: "Recall", val: m.recall, target: true },
    { label: "F1-Score", val: m.f1_score, target: true },
    { label: "ROC-AUC", val: m.roc_auc, target: true },
    { label: "PR-AUC", val: m.pr_auc, target: true },
    { label: "Specificity (TNR)", val: m.specificity, target: false },
    { label: "False Positive Rate", val: m.false_positive_rate, target: false },
    { label: "False Negative Rate", val: m.false_negative_rate, target: false },
  ];

  const clsReportRows = Object.entries(activeReport.classification_report || {}).filter(
    ([key]) => key !== "accuracy"
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white">
            Model Evaluation & Genuine Diagnostics
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Transparent separation between Training (normal-only), Validation (tuning), and
            completely unseen Test evaluation.
          </p>
        </div>

        <div className="inline-flex rounded-xl bg-slate-900/90 border border-slate-800 p-1">
          <button
            onClick={() => setActiveSplit("test")}
            className={`px-4 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeSplit === "test"
                ? "bg-purple-500/20 text-purple-200 border border-purple-400/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Unseen Test Set
          </button>
          <button
            onClick={() => setActiveSplit("validation")}
            className={`px-4 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeSplit === "validation"
                ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Validation Set
          </button>
        </div>
      </div>

      {/* Train / Val / Test Distinction Banner */}
      <GlassCard className="border-blue-500/25">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs sm:text-sm">
          <div className="rounded-xl bg-slate-900/75 p-3.5 border border-slate-800">
            <div className="text-emerald-300 font-semibold">
              1. Training (Normal-Only Unsupervised)
            </div>
            <div className="text-slate-400 mt-1">
              {evalRoot.split_stats.train_normal_only_used.toLocaleString()} legitimate txns • Mean
              recon error: <span className="font-mono text-white">{trainNorm.mean}</span> (p95:{" "}
              <span className="font-mono text-white">{trainNorm.p95}</span>)
            </div>
          </div>
          <div className="rounded-xl bg-slate-900/75 p-3.5 border border-slate-800">
            <div className="text-cyan-300 font-semibold">
              2. Validation (Model & Threshold Selection)
            </div>
            <div className="text-slate-400 mt-1">
              {evalRoot.validation.metrics.total_samples.toLocaleString()} txns (
              {evalRoot.validation.metrics.actual_fraud} fraud) • F1:{" "}
              <span className="font-mono text-white">
                {evalRoot.validation.metrics.f1_score.toFixed(2)}%
              </span>{" "}
              • PR-AUC:{" "}
              <span className="font-mono text-white">
                {evalRoot.validation.metrics.pr_auc.toFixed(2)}%
              </span>
            </div>
          </div>
          <div className="rounded-xl bg-slate-900/75 p-3.5 border border-purple-500/30">
            <div className="text-purple-300 font-semibold">
              3. Unseen Test (Final Evaluation Only)
            </div>
            <div className="text-slate-400 mt-1">
              {evalRoot.test.metrics.total_samples.toLocaleString()} txns (
              {evalRoot.test.metrics.actual_fraud} fraud) • F1:{" "}
              <span className="font-mono text-white">
                {evalRoot.test.metrics.f1_score.toFixed(2)}%
              </span>{" "}
              • PR-AUC:{" "}
              <span className="font-mono text-white">
                {evalRoot.test.metrics.pr_auc.toFixed(2)}%
              </span>
            </div>
          </div>
        </div>
      </GlassCard>

      {/* 9 Metrics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {targetCards.map((card) => {
          const metTarget = card.target && card.val >= 90.0;
          return (
            <GlassCard key={card.label}>
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>{card.label}</span>
                {card.target ? (
                  metTarget ? (
                    <span className="inline-flex items-center gap-1 text-emerald-300">
                      <CheckCircle2 className="w-3.5 h-3.5" /> ≥ 90% Target Met
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-amber-300">
                      <Target className="w-3.5 h-3.5" /> Target ≥ 90%
                    </span>
                  )
                ) : (
                  <Info className="w-3.5 h-3.5 text-slate-500" />
                )}
              </div>
              <div className="text-3xl font-bold font-mono text-white mt-2">
                {card.val.toFixed(2)}%
              </div>
            </GlassCard>
          );
        })}
      </div>

      {/* ROC Curve & Precision-Recall Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            ROC Curve (ROC-AUC: {m.roc_auc.toFixed(2)}%)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            True Positive Rate vs False Positive Rate across all thresholds
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={activeReport.roc_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="tpr" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="tpr"
                  name="TPR (Recall)"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Precision–Recall Curve (PR-AUC: {m.pr_auc.toFixed(2)}%)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Precision vs Recall trade-off under extreme 0.17% fraud imbalance
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={activeReport.pr_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis
                  dataKey="recall"
                  type="number"
                  domain={[0, 1]}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <YAxis
                  dataKey="precision"
                  type="number"
                  domain={[0, 1]}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="precision"
                  name="Precision"
                  stroke="#c084fc"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Confusion Matrix + Reconstruction Error Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h2 className="text-base font-semibold text-white mb-4">
            Confusion Matrix ({activeSplit === "test" ? "Unseen Test" : "Validation"})
          </h2>
          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="rounded-2xl bg-emerald-500/15 border border-emerald-400/35 p-5">
              <div className="text-xs text-emerald-300 font-medium">True Negative (TN)</div>
              <div className="text-3xl font-bold font-mono text-white mt-1">
                {cm.tn.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">Normal correctly allowed</div>
            </div>
            <div className="rounded-2xl bg-amber-500/15 border border-amber-400/35 p-5">
              <div className="text-xs text-amber-300 font-medium">False Positive (FP)</div>
              <div className="text-3xl font-bold font-mono text-white mt-1">
                {cm.fp.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">Normal flagged as suspicious</div>
            </div>
            <div className="rounded-2xl bg-rose-500/15 border border-rose-400/35 p-5">
              <div className="text-xs text-rose-300 font-medium">False Negative (FN)</div>
              <div className="text-3xl font-bold font-mono text-white mt-1">
                {cm.fn.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">Missed fraud transactions</div>
            </div>
            <div className="rounded-2xl bg-cyan-500/15 border border-cyan-400/35 p-5">
              <div className="text-xs text-cyan-300 font-medium">True Positive (TP)</div>
              <div className="text-3xl font-bold font-mono text-white mt-1">
                {cm.tp.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">Frauds accurately caught</div>
            </div>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Reconstruction Error Distribution ({activeSplit})
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Decision threshold τ = {m.threshold.toFixed(5)}
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={activeReport.error_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="bin_label" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Area
                  type="monotone"
                  dataKey="normal_pct"
                  name="Normal (%)"
                  stroke="#22d3ee"
                  fill="rgba(34,211,238,0.22)"
                />
                <Area
                  type="monotone"
                  dataKey="fraud_pct"
                  name="Fraud (%)"
                  stroke="#f43f5e"
                  fill="rgba(244,63,94,0.28)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Classification Report */}
      <GlassCard>
        <h2 className="text-base font-semibold text-white mb-4">
          Classification Report
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Class / Average</th>
                <th className="py-2 pr-4">Precision</th>
                <th className="py-2 pr-4">Recall</th>
                <th className="py-2 pr-4">F1-Score</th>
                <th className="py-2">Support</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {clsReportRows.map(([label, vals]) => (
                <tr key={label} className="text-slate-200">
                  <td className="py-2.5 pr-4 font-medium">{label}</td>
                  <td className="py-2.5 pr-4 font-mono">
                    {(vals.precision * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono">
                    {(vals.recall * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono">
                    {(vals["f1-score"] * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 font-mono">{vals.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Plain-Language Metric Guide */}
      <GlassCard>
        <div className="flex items-center gap-2 mb-4">
          <HelpCircle className="w-4 h-4 text-cyan-400" />
          <h2 className="text-base font-semibold text-white">
            What Each Evaluation Metric Means (Plain Language)
          </h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
          {explanations.map((item) => (
            <div
              key={item.metric}
              className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5"
            >
              <div className="font-semibold text-cyan-300 text-sm">{item.metric}</div>
              <div className="text-[11px] font-mono text-purple-300 mt-0.5">{item.formula}</div>
              <p className="text-xs text-slate-300 mt-2 leading-relaxed">{item.meaning}</p>
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}
