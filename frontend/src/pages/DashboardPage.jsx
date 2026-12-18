import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import AnimatedCounter from "../components/AnimatedCounter";
import GlassCard from "../components/GlassCard";

export default function DashboardPage({ overview }) {
  const kpis = overview?.dashboard_kpis;
  const ds = overview?.dataset_overview;
  const tm = kpis?.test_metrics;
  const charts = overview?.charts;

  const pieData = [
    {
      name: "Predicted Normal",
      value: kpis?.normal_detected_test || 0,
      color: "#22d3ee",
    },
    {
      name: "Predicted Suspicious",
      value: kpis?.suspicious_detected_test || 0,
      color: "#f43f5e",
    },
  ];

  const classCompareData = [
    {
      name: "Legitimate (Dataset)",
      count: ds?.normal_transactions || 0,
      fill: "#22d3ee",
    },
    {
      name: "Fraudulent (Dataset)",
      count: ds?.fraudulent_transactions || 0,
      fill: "#f43f5e",
    },
  ];

  const evalBars = tm
    ? [
        { metric: "Accuracy", score: tm.accuracy },
        { metric: "Precision", score: tm.precision },
        { metric: "Recall", score: tm.recall },
        { metric: "F1-Score", score: tm.f1_score },
        { metric: "ROC-AUC", score: tm.roc_auc },
        { metric: "PR-AUC", score: tm.pr_auc },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white">
          Fraud Detection Dashboard
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Live telemetry from the trained Autoencoder evaluated on the completely unseen{" "}
          {kpis?.total_analyzed_test?.toLocaleString()}-transaction test split.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Total Transactions Analyzed</span>
            <Activity className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-3xl font-bold text-white mt-2">
            <AnimatedCounter value={kpis?.total_analyzed_test || 0} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Unseen Test Split (15% stratified)
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Normal Transactions Detected</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-3xl font-bold text-emerald-300 mt-2">
            <AnimatedCounter value={kpis?.normal_detected_test || 0} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Specificity: {tm?.specificity?.toFixed(2)}%
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Suspicious Transactions Flagged</span>
            <AlertTriangle className="w-4 h-4 text-rose-400" />
          </div>
          <div className="text-3xl font-bold text-rose-400 mt-2">
            <AnimatedCounter value={kpis?.suspicious_detected_test || 0} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Actual frauds in test: {kpis?.actual_fraud_test} • TP:{" "}
            {tm?.confusion_matrix?.tp}
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Flagged Transaction Rate</span>
            <ShieldCheck className="w-4 h-4 text-purple-400" />
          </div>
          <div className="text-3xl font-bold text-purple-300 mt-2">
            <AnimatedCounter
              value={kpis?.detected_fraud_rate_pct || 0}
              decimals={3}
              suffix="%"
            />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            True dataset fraud rate: {ds?.fraud_percentage}%
          </div>
        </GlassCard>
      </div>

      {/* Model Evaluation Bar + Prediction Split */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <GlassCard className="lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-white">
                Unseen Test Evaluation Metrics (%)
              </h2>
              <p className="text-xs text-slate-400">
                Genuine metrics computed from PyTorch Autoencoder predictions on unseen test data
              </p>
            </div>
            <TrendingUp className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={evalBars} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="metric" stroke="#94a3b8" fontSize={12} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                    color: "#f8fafc",
                  }}
                  formatter={(val) => [`${Number(val).toFixed(2)}%`, "Score"]}
                />
                <Bar dataKey="score" radius={[8, 8, 0, 0]}>
                  {evalBars.map((entry, idx) => (
                    <Cell
                      key={entry.metric}
                      fill={
                        entry.score >= 90
                          ? "#22d3ee"
                          : idx % 2 === 0
                          ? "#60a5fa"
                          : "#a855f7"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Test Detection Breakdown
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Normal vs Suspicious predictions ({kpis?.total_analyzed_test?.toLocaleString()} txns)
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={52}
                  outerRadius={80}
                  paddingAngle={4}
                >
                  {pieData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs pt-2 border-t border-slate-800">
            <div className="bg-slate-900/70 rounded-lg p-2">
              <div className="text-slate-400">True Positives</div>
              <div className="font-mono font-bold text-emerald-300">
                {tm?.confusion_matrix?.tp} / {kpis?.actual_fraud_test}
              </div>
            </div>
            <div className="bg-slate-900/70 rounded-lg p-2">
              <div className="text-slate-400">False Positives</div>
              <div className="font-mono font-bold text-amber-300">
                {tm?.confusion_matrix?.fp}
              </div>
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Anomaly Score Distribution + Training Loss */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Anomaly Score (Reconstruction Error) Distribution
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Percentage density of reconstruction error for normal vs fraudulent test transactions
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={charts?.error_distribution || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="bin_label" stroke="#94a3b8" fontSize={11} />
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
                  fill="rgba(34, 211, 238, 0.25)"
                />
                <Area
                  type="monotone"
                  dataKey="fraud_pct"
                  name="Fraud (%)"
                  stroke="#f43f5e"
                  fill="rgba(244, 63, 94, 0.28)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Autoencoder Training & Validation Loss Curve
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Trained exclusively on normal transactions with cosine annealing learning rate
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={charts?.training_history || []}>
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
                  name="Train Loss (Normal)"
                  stroke="#22d3ee"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="normal_val_loss"
                  name="Early-Stop Normal Val Loss"
                  stroke="#c084fc"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Fraud vs Legitimate Dataset Comparison + Transaction Amount Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <GlassCard>
          <h2 className="text-base font-semibold text-white">
            Fraud vs. Legitimate Dataset Scale
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Severe class imbalance ({ds?.imbalance_ratio})
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classCompareData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1124",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Bar dataKey="count" radius={[8, 8, 0, 0]}>
                  {classCompareData.map((item) => (
                    <Cell key={item.name} fill={item.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-2">
          <h2 className="text-base font-semibold text-white">
            Transaction Amount Distribution (Log-Binned Density %)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Normalized transaction amount profile comparing legitimate vs. fraudulent activity
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts?.amount_distribution || []}>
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
                <Bar dataKey="normal_pct" name="Normal (%)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="fraud_pct" name="Fraud (%)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
