import { Award, CheckCircle2, Cpu, Zap } from "lucide-react";
import {
  Bar,
  BarChart,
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

export default function TrainingPage({ trainingData, experimentsData }) {
  if (!trainingData || !experimentsData) {
    return <div className="text-slate-400">Loading training & optimization telemetry...</div>;
  }

  const training = trainingData.training;
  const meta = trainingData.model_meta;
  const experiments = experimentsData.experiments || [];

  const comparisonChart = experiments.map((e) => ({
    name: e.config.exp_id.replace("exp_", "#"),
    f1: e.val_metrics.f1_score,
    pr_auc: e.val_metrics.pr_auc,
    roc_auc: e.val_metrics.roc_auc,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white">
          Model Training & Optimization Experiments
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          {experimentsData.selection_criterion}
        </p>
      </div>

      {/* Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Selected Winner (Validation)</span>
            <Award className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-base font-bold text-cyan-300 mt-2">
            {meta.best_experiment_name}
          </div>
          <div className="text-xs text-slate-400 mt-1 font-mono">
            {meta.best_experiment_id}
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Best Normal Val Loss</span>
            <Zap className="w-4 h-4 text-purple-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono mt-2">
            {training.best_normal_val_loss}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Completed in {training.epochs_completed} epochs
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Optimal Anomaly Threshold (τ)</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-emerald-300 font-mono mt-2">
            {meta.threshold.toFixed(5)}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Metric: {meta.config.score_metric.toUpperCase()} (Val-tuned)
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Training Accelerator</span>
            <Cpu className="w-4 h-4 text-blue-400" />
          </div>
          <div className="text-2xl font-bold text-blue-300 uppercase mt-2">
            {meta.device_trained}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {experiments.length} architectures benchmarked
          </div>
        </GlassCard>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Best Model Training Convergence (Normal Transactions Only)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Reconstruction loss across epochs (Train normal vs Early-stop normal validation)
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={training.history}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line
                  type="monotone"
                  dataKey="train_loss"
                  name="Training Loss"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                />
                <Line
                  type="monotone"
                  dataKey="normal_val_loss"
                  name="Normal Early-Stop Loss"
                  stroke="#a855f7"
                  strokeWidth={2.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Optimization Benchmark Across Experiments (Validation %)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Comparing Validation F1-Score, PR-AUC, and ROC-AUC across all tested architectures
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="f1" name="Val F1 (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                <Bar dataKey="pr_auc" name="Val PR-AUC (%)" fill="#a855f7" radius={[4, 4, 0, 0]} />
                <Bar dataKey="roc_auc" name="Val ROC-AUC (%)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Full Experiment Leaderboard Table */}
      <GlassCard>
        <h2 className="text-base font-semibold text-white mb-4">
          All Optimization Experiments (Ranked by Validation Performance)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3">Rank</th>
                <th className="py-2.5 pr-3">Experiment</th>
                <th className="py-2.5 pr-3">Topology</th>
                <th className="py-2.5 pr-3">Act / Scaler / Score</th>
                <th className="py-2.5 pr-3">Val Acc</th>
                <th className="py-2.5 pr-3">Val Prec</th>
                <th className="py-2.5 pr-3">Val Rec</th>
                <th className="py-2.5 pr-3">Val F1</th>
                <th className="py-2.5 pr-3">Val ROC-AUC</th>
                <th className="py-2.5">Val PR-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {experiments.map((exp) => (
                <tr
                  key={exp.config.exp_id}
                  className={
                    exp.is_selected
                      ? "bg-cyan-500/10 text-white"
                      : "text-slate-300 hover:bg-slate-800/40"
                  }
                >
                  <td className="py-3 pr-3 font-mono font-bold">
                    {exp.is_selected ? "★ #1" : `#${exp.rank}`}
                  </td>
                  <td className="py-3 pr-3 font-medium">
                    {exp.config.name}
                    {exp.is_selected && (
                      <span className="ml-2 px-2 py-0.5 rounded-full text-[10px] bg-cyan-500/20 text-cyan-300 border border-cyan-400/30">
                        Selected
                      </span>
                    )}
                  </td>
                  <td className="py-3 pr-3 font-mono text-xs text-slate-400">
                    [{exp.config.hidden_dims.join(",")}]→{exp.config.latent_dim}D
                  </td>
                  <td className="py-3 pr-3 font-mono text-xs text-slate-300">
                    {exp.config.activation} / {exp.config.scaler_name} /{" "}
                    {exp.config.score_metric}
                  </td>
                  <td className="py-3 pr-3 font-mono">
                    {exp.val_metrics.accuracy.toFixed(2)}%
                  </td>
                  <td className="py-3 pr-3 font-mono">
                    {exp.val_metrics.precision.toFixed(2)}%
                  </td>
                  <td className="py-3 pr-3 font-mono">
                    {exp.val_metrics.recall.toFixed(2)}%
                  </td>
                  <td className="py-3 pr-3 font-mono font-semibold text-cyan-300">
                    {exp.val_metrics.f1_score.toFixed(2)}%
                  </td>
                  <td className="py-3 pr-3 font-mono">
                    {exp.val_metrics.roc_auc.toFixed(2)}%
                  </td>
                  <td className="py-3 font-mono font-semibold text-purple-300">
                    {exp.val_metrics.pr_auc.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>
    </div>
  );
}
