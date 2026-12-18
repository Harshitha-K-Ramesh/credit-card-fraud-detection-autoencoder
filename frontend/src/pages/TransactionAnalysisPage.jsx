import {
  AlertOctagon,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Play,
  Sliders,
  Upload,
} from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import AcademicBanner from "../components/AcademicBanner";
import GlassCard from "../components/GlassCard";

const DEFAULT_FEATURES = {
  Time: 45000,
  Amount: 149.5,
  ...Object.fromEntries(Array.from({ length: 28 }, (_, i) => [`V${i + 1}`, 0.0])),
};

const FEATURE_KEYS = ["Time", ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), "Amount"];

export default function TransactionAnalysisPage({ overview }) {
  const defaultThreshold = overview?.model_summary?.threshold ?? 1.0;

  const [mode, setMode] = useState("manual"); // 'manual' | 'csv'
  const [features, setFeatures] = useState(DEFAULT_FEATURES);
  const [samples, setSamples] = useState([]);
  const [customThreshold, setCustomThreshold] = useState(defaultThreshold);
  const [useCustomThreshold, setUseCustomThreshold] = useState(false);

  const [csvFile, setCsvFile] = useState(null);
  const [filterMode, setFilterMode] = useState("all"); // 'all' | 'suspicious' | 'normal'

  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [analysisResult, setAnalysisResult] = useState(null);

  useEffect(() => {
    setCustomThreshold(defaultThreshold);
  }, [defaultThreshold]);

  useEffect(() => {
    api
      .getSamples()
      .then((res) => setSamples(res.samples || []))
      .catch(() => {});
  }, []);

  const loadSample = (sample) => {
    setFeatures({ ...sample.features });
    setAnalysisResult(null);
    setErrorMsg("");
  };

  const handleFeatureChange = (key, rawVal) => {
    setFeatures((prev) => ({
      ...prev,
      [key]: rawVal === "" ? "" : Number(rawVal),
    }));
  };

  const runManualPrediction = async (e) => {
    e.preventDefault();
    setErrorMsg("");
    setLoading(true);
    try {
      const cleaned = {};
      for (const k of FEATURE_KEYS) {
        const val = Number(features[k]);
        if (Number.isNaN(val)) {
          throw new Error(`Invalid numeric value for ${k}`);
        }
        cleaned[k] = val;
      }
      const res = await api.predictTransactions(
        [cleaned],
        true,
        useCustomThreshold ? Number(customThreshold) : null
      );
      setAnalysisResult(res);
    } catch (err) {
      setErrorMsg(err.message || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const runCsvPrediction = async (e) => {
    e.preventDefault();
    if (!csvFile) {
      setErrorMsg("Please choose a CSV file first.");
      return;
    }
    setErrorMsg("");
    setLoading(true);
    try {
      const res = await api.predictCsv(
        csvFile,
        5000,
        useCustomThreshold ? Number(customThreshold) : null
      );
      setAnalysisResult(res);
    } catch (err) {
      setErrorMsg(err.message || "CSV analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const downloadSampleCsv = () => {
    if (!samples.length) return;
    const header = [...FEATURE_KEYS, "Class"].join(",");
    const rows = samples.map((s) =>
      [...FEATURE_KEYS.map((k) => s.features[k]), s.ground_truth_class].join(",")
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "sample_test_transactions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const rows = analysisResult?.results || [];
  const filteredRows = rows.filter((r) => {
    if (filterMode === "suspicious") return r.is_suspicious;
    if (filterMode === "normal") return !r.is_suspicious;
    return true;
  });

  return (
    <div className="space-y-6">
      <AcademicBanner />

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white">
            Interactive Transaction Analysis
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Enter transaction features manually, load unseen test samples, or upload a CSV batch to
            run live Autoencoder anomaly scoring.
          </p>
        </div>

        <div className="inline-flex rounded-xl bg-slate-900/90 border border-slate-800 p-1">
          <button
            onClick={() => setMode("manual")}
            className={`px-4 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              mode === "manual"
                ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Manual Input
          </button>
          <button
            onClick={() => setMode("csv")}
            className={`px-4 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              mode === "csv"
                ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            CSV Batch Upload
          </button>
        </div>
      </div>

      {/* Threshold Control */}
      <GlassCard className="border-slate-700/60">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Sliders className="w-4 h-4 text-cyan-400" />
            <div>
              <div className="text-sm font-semibold text-white">
                Anomaly Detection Threshold (τ)
              </div>
              <div className="text-xs text-slate-400">
                Validation-optimized default: <span className="font-mono text-cyan-300">{defaultThreshold.toFixed(6)}</span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={useCustomThreshold}
                onChange={(e) => setUseCustomThreshold(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900 text-cyan-400"
              />
              Override threshold manually
            </label>
            <input
              type="number"
              step="0.01"
              min="0.001"
              disabled={!useCustomThreshold}
              value={customThreshold}
              onChange={(e) => setCustomThreshold(e.target.value)}
              className="w-32 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-sm font-mono text-cyan-300 disabled:opacity-40"
            />
          </div>
        </div>
      </GlassCard>

      {mode === "manual" ? (
        <GlassCard>
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 mb-3">
            <div>
              <h2 className="text-base font-semibold text-white">
                Transaction Feature Vector (Time, V1–V28, Amount)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Note: <span className="font-mono text-slate-300">V1–V28 = 0</span> represents a
                normal centered cardholder profile, so changing only <span className="font-mono text-slate-300">Time</span> &amp; <span className="font-mono text-slate-300">Amount</span> alone will stay Normal unless behavioral PCA features (especially <span className="font-mono text-cyan-300">V14, V17, V12, V10</span>) are anomalous. Click a preset below to test real unseen transactions!
              </p>
            </div>
            <div className="flex flex-wrap gap-2 shrink-0">
              {samples
                .filter((s) => s.ground_truth_class === 0)
                .slice(0, 2)
                .map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => loadSample(s)}
                    className="px-3 py-1.5 rounded-lg bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 text-xs font-medium transition-colors"
                  >
                    Normal (${s.features.Amount.toFixed(2)})
                  </button>
                ))}
              {samples
                .filter((s) => s.ground_truth_class === 1)
                .slice(0, 3)
                .map((s, idx) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => loadSample(s)}
                    className="px-3 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/30 text-rose-300 text-xs font-medium transition-colors"
                  >
                    Fraud #{idx + 1} (${s.features.Amount.toFixed(2)})
                  </button>
                ))}
            </div>
          </div>

          <form onSubmit={runManualPrediction} className="space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
              {FEATURE_KEYS.map((key) => (
                <div key={key} className="bg-slate-950/70 border border-slate-800 rounded-xl p-2">
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    {key}
                  </label>
                  <input
                    type="number"
                    step="any"
                    min={key === "Amount" ? "0" : undefined}
                    value={features[key]}
                    onChange={(e) => handleFeatureChange(key, e.target.value)}
                    className="w-full bg-transparent text-xs sm:text-sm font-mono text-white focus:outline-none"
                    required
                  />
                </div>
              ))}
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-50 text-white text-sm font-semibold shadow-glowCyan"
              >
                <Play className="w-4 h-4" />
                {loading ? "Running Autoencoder..." : "Run Fraud Detection"}
              </button>
            </div>
          </form>
        </GlassCard>
      ) : (
        <GlassCard>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-base font-semibold text-white">
                Batch CSV Fraud Screening
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Upload a CSV containing <span className="font-mono">Time, V1..V28, Amount</span>{" "}
                (optional <span className="font-mono">Class</span> column is only used for reference comparison).
              </p>
            </div>
            <button
              type="button"
              onClick={downloadSampleCsv}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-cyan-300"
            >
              <Download className="w-3.5 h-3.5" />
              Download Sample Test CSV
            </button>
          </div>

          <form onSubmit={runCsvPrediction} className="space-y-4">
            <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-cyan-400/60 rounded-2xl p-8 cursor-pointer bg-slate-950/50 transition-colors">
              <Upload className="w-8 h-8 text-cyan-400 mb-2" />
              <span className="text-sm font-medium text-slate-200">
                {csvFile ? csvFile.name : "Click to select a .csv transaction file"}
              </span>
              <span className="text-xs text-slate-400 mt-1">
                Analyzes up to 5,000 rows per upload in real time
              </span>
              <input
                type="file"
                accept=".csv"
                className="hidden"
                onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
              />
            </label>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={loading || !csvFile}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 disabled:opacity-50 text-white text-sm font-semibold shadow-glowCyan"
              >
                <FileSpreadsheet className="w-4 h-4" />
                {loading ? "Scoring Transactions..." : "Analyze CSV Batch"}
              </button>
            </div>
          </form>
        </GlassCard>
      )}

      {errorMsg && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/35 text-rose-300 text-sm">
          {errorMsg}
        </div>
      )}

      {/* Results Section */}
      {analysisResult && (
        <div className="space-y-5">
          {/* Summary Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3.5">
            <GlassCard>
              <div className="text-xs text-slate-400">Transactions Scored</div>
              <div className="text-2xl font-bold text-white mt-1">
                {analysisResult.summary.total_analyzed}
              </div>
            </GlassCard>
            <GlassCard>
              <div className="text-xs text-slate-400">Normal</div>
              <div className="text-2xl font-bold text-emerald-300 mt-1">
                {analysisResult.summary.normal_count}
              </div>
            </GlassCard>
            <GlassCard>
              <div className="text-xs text-slate-400">Suspicious Flagged</div>
              <div className="text-2xl font-bold text-rose-400 mt-1">
                {analysisResult.summary.suspicious_count}
              </div>
            </GlassCard>
            <GlassCard>
              <div className="text-xs text-slate-400">Active Threshold (τ)</div>
              <div className="text-xl font-bold font-mono text-cyan-300 mt-1">
                {analysisResult.summary.threshold.toFixed(5)}
              </div>
            </GlassCard>
            <GlassCard>
              <div className="text-xs text-slate-400">Inference Latency</div>
              <div className="text-2xl font-bold font-mono text-purple-300 mt-1">
                {analysisResult.summary.latency_ms} ms
              </div>
            </GlassCard>
          </div>

          {/* Transaction Results Table */}
          <GlassCard>
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
              <h2 className="text-base font-semibold text-white">
                Transaction-Level Autoencoder Results
              </h2>
              <div className="flex gap-2">
                {["all", "suspicious", "normal"].map((f) => (
                  <button
                    key={f}
                    onClick={() => setFilterMode(f)}
                    className={`px-3 py-1 rounded-lg text-xs font-medium capitalize ${
                      filterMode === f
                        ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                        : "bg-slate-900 text-slate-400 border border-slate-800"
                    }`}
                  >
                    {f}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-[460px]">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="sticky top-0 bg-[#0a1124] border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2.5 pr-3">#</th>
                    <th className="py-2.5 pr-3">Time (s)</th>
                    <th className="py-2.5 pr-3">Amount</th>
                    <th className="py-2.5 pr-3">Reconstruction Error</th>
                    <th className="py-2.5 pr-3">Threshold (τ)</th>
                    <th className="py-2.5 pr-3">Ratio</th>
                    <th className="py-2.5 pr-3">Prediction</th>
                    <th className="py-2.5 pr-3">Top Anomaly Feature</th>
                    {rows[0]?.actual_label && <th className="py-2.5">Actual Label</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredRows.slice(0, 300).map((row) => (
                    <tr
                      key={row.row_index}
                      className={
                        row.is_suspicious
                          ? "bg-rose-500/12 text-rose-100"
                          : "text-slate-300 hover:bg-slate-800/40"
                      }
                    >
                      <td className="py-2.5 pr-3 font-mono">{row.row_index}</td>
                      <td className="py-2.5 pr-3 font-mono">{row.time.toFixed(0)}</td>
                      <td className="py-2.5 pr-3 font-mono">${row.amount.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 font-mono font-semibold">
                        {row.reconstruction_error.toFixed(5)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-slate-400">
                        {row.threshold.toFixed(5)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {row.ratio_to_threshold.toFixed(2)}×
                      </td>
                      <td className="py-2.5 pr-3">
                        {row.is_suspicious ? (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-rose-500/20 border border-rose-400/40 text-rose-300 text-xs font-semibold">
                            <AlertOctagon className="w-3 h-3" /> Suspicious
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/30 text-emerald-300 text-xs font-semibold">
                            <CheckCircle2 className="w-3 h-3" /> Normal
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-xs text-cyan-300">
                        {row.top_anomalous_features?.[0]?.feature} (
                        {row.top_anomalous_features?.[0]?.error})
                      </td>
                      {row.actual_label && (
                        <td className="py-2.5 font-mono text-xs">{row.actual_label}</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </GlassCard>
        </div>
      )}
    </div>
  );
}
