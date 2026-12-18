import { motion } from "framer-motion";
import {
  Activity,
  AlertOctagon,
  ArrowRight,
  Binary,
  CheckCircle2,
  Database,
  Gauge,
  Layers,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
} from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import GlassCard from "./GlassCard";

const STAGES = [
  {
    key: "dataset",
    title: "1. Historical Dataset",
    subtitle: "ULB 284,807 Txns",
    icon: Database,
    color: "cyan",
  },
  {
    key: "preprocess",
    title: "2. Preprocessing",
    subtitle: "Scale & Engineer 31D",
    icon: Sliders,
    color: "blue",
  },
  {
    key: "train",
    title: "3. Normal Training",
    subtitle: "Legitimate Only (y=0)",
    icon: Sparkles,
    color: "indigo",
  },
  {
    key: "encode",
    title: "4. Encoder",
    subtitle: "Compress to Latent z",
    icon: Binary,
    color: "purple",
  },
  {
    key: "decode",
    title: "5. Decoder",
    subtitle: "Reconstruct Input x̂",
    icon: Layers,
    color: "fuchsia",
  },
  {
    key: "error",
    title: "6. Recon Error",
    subtitle: "Compute Error Score",
    icon: Activity,
    color: "amber",
  },
  {
    key: "threshold",
    title: "7. Threshold Check",
    subtitle: "Error ≥ τ Comparison",
    icon: Gauge,
    color: "orange",
  },
  {
    key: "result",
    title: "8. Fraud Decision",
    subtitle: "Normal vs Suspicious",
    icon: CheckCircle2,
    color: "emerald",
  },
];

export default function AnimatedPipeline({ overview }) {
  const [samples, setSamples] = useState([]);
  const [selectedSampleId, setSelectedSampleId] = useState("");
  const [activeStep, setActiveStep] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const [traceData, setTraceData] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    api
      .getSamples()
      .then((res) => {
        if (res.samples?.length) {
          setSamples(res.samples);
          const firstFraud = res.samples.find((s) => s.ground_truth_class === 1);
          setSelectedSampleId((firstFraud || res.samples[0]).id);
        }
      })
      .catch(() => {});
  }, []);

  const runLivePipeline = async (sampleOverrideId = null) => {
    const targetId = sampleOverrideId || selectedSampleId;
    const sample = samples.find((s) => s.id === targetId);
    if (!sample) return;

    setErrorMsg("");
    setIsRunning(true);
    setActiveStep(0);
    setTraceData(null);

    try {
      const response = await api.predictTransactions([sample.features], true);
      const trace = response.pipeline_trace;
      const result = response.results?.[0];

      for (let i = 0; i < STAGES.length; i++) {
        setActiveStep(i);
        // Smooth sequential step illumination synced with real backend trace
        await new Promise((resolve) => setTimeout(resolve, 340));
      }
      setTraceData({ trace, result, sample });
    } catch (err) {
      setErrorMsg(err.message || "Failed to execute pipeline trace.");
    } finally {
      setIsRunning(false);
    }
  };

  useEffect(() => {
    if (samples.length > 0 && !traceData && !isRunning) {
      runLivePipeline(selectedSampleId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samples.length]);

  const currentResult = traceData?.result;
  const currentTrace = traceData?.trace;
  const isFraudDecision = currentResult?.is_suspicious;

  return (
    <GlassCard className="border-cyan-500/25 overflow-hidden" hover={false}>
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-6">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-400/30 text-cyan-300 text-xs font-medium mb-2">
            <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
            Live Backend-Connected Pipeline
          </div>
          <h2 className="text-xl sm:text-2xl font-bold text-white">
            How the System Works — Animated Autoencoder Pipeline
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Select a real unseen test transaction and watch it flow through PyTorch preprocessing,
            latent compression, reconstruction, and anomaly thresholding.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedSampleId}
            onChange={(e) => setSelectedSampleId(e.target.value)}
            disabled={isRunning || samples.length === 0}
            className="bg-slate-900/90 border border-slate-700 rounded-xl px-3 py-2 text-xs sm:text-sm text-slate-200 focus:outline-none focus:border-cyan-400"
          >
            {samples.map((s) => (
              <option key={s.id} value={s.id}>
                {s.ground_truth_class === 1 ? "🚨 Fraud" : "✅ Normal"} — $
                {Number(s.features.Amount).toFixed(2)} ({s.id})
              </option>
            ))}
          </select>

          <button
            onClick={() => runLivePipeline()}
            disabled={isRunning || samples.length === 0}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-50 text-white text-sm font-semibold shadow-glowCyan transition-all"
          >
            {isRunning ? (
              <RotateCcw className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {isRunning ? "Running Forward Pass..." : "Run Live Pipeline"}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="mb-4 p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs">
          {errorMsg}
        </div>
      )}

      {/* 8-Stage Animated Pipeline Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        {STAGES.map((stage, idx) => {
          const Icon = stage.icon;
          const isActive = idx === activeStep && isRunning;
          const isPassed = traceData ? true : idx <= activeStep;
          const isFinalAlert = stage.key === "result" && traceData && isFraudDecision;

          return (
            <motion.div
              key={stage.key}
              animate={{
                scale: isActive ? 1.03 : 1,
                borderColor: isFinalAlert
                  ? "rgba(244, 63, 94, 0.7)"
                  : isActive
                  ? "rgba(34, 211, 238, 0.85)"
                  : isPassed
                  ? "rgba(56, 189, 248, 0.35)"
                  : "rgba(148, 163, 184, 0.14)",
              }}
              transition={{ duration: 0.25 }}
              onClick={() => setActiveStep(idx)}
              className={`relative cursor-pointer rounded-xl p-3.5 border bg-slate-950/70 transition-colors ${
                isActive ? "shadow-glowCyan" : ""
              } ${isFinalAlert ? "bg-rose-950/30 shadow-glowRed" : ""}`}
            >
              <div className="flex items-center justify-between mb-2">
                <div
                  className={`w-8 h-8 rounded-lg flex items-center justify-center ${
                    isFinalAlert
                      ? "bg-rose-500/20 text-rose-400"
                      : isPassed
                      ? "bg-cyan-500/15 text-cyan-300"
                      : "bg-slate-800/80 text-slate-500"
                  }`}
                >
                  {isFinalAlert ? (
                    <AlertOctagon className="w-4 h-4" />
                  ) : (
                    <Icon className="w-4 h-4" />
                  )}
                </div>
                {idx < STAGES.length - 1 && (
                  <div className="flex items-center gap-1 text-slate-500">
                    <motion.div
                      animate={
                        isActive || isRunning
                          ? { x: [0, 5, 0], opacity: [0.3, 1, 0.3] }
                          : { opacity: 0.4 }
                      }
                      transition={{ duration: 0.9, repeat: Infinity }}
                    >
                      <ArrowRight className="w-3.5 h-3.5 text-cyan-400" />
                    </motion.div>
                  </div>
                )}
              </div>

              <div className="text-xs font-semibold text-white">{stage.title}</div>
              <div className="text-[11px] text-slate-400 mt-0.5">{stage.subtitle}</div>

              {/* Live status bar */}
              <div className="mt-2.5 h-1 rounded-full bg-slate-800 overflow-hidden">
                <motion.div
                  initial={{ width: "0%" }}
                  animate={{ width: isPassed ? "100%" : "0%" }}
                  transition={{ duration: 0.35 }}
                  className={`h-full ${
                    isFinalAlert
                      ? "bg-gradient-to-r from-rose-500 to-orange-400"
                      : "bg-gradient-to-r from-cyan-400 via-blue-500 to-purple-500"
                  }`}
                />
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Live Backend Tensor Telemetry Strip */}
      {currentTrace && currentResult && (
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="mt-5 grid grid-cols-1 lg:grid-cols-4 gap-3.5"
        >
          <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
            <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-1">
              1–2. Raw → Scaled Input (31D)
            </div>
            <div className="text-xs font-mono text-cyan-300">
              Amount: ${currentResult.amount.toFixed(2)} | V14:{" "}
              {currentTrace.raw_input_preview.V14}
            </div>
            <div className="text-[11px] text-slate-400 font-mono mt-1 truncate">
              z-scaled[0..4]: [
              {currentTrace.scaled_input_vector.slice(0, 4).join(", ")}...]
            </div>
          </div>

          <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
            <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-1">
              4. Compressed Latent Space ({currentTrace.latent_vector.length}D)
            </div>
            <div className="text-xs font-mono text-purple-300 break-all">
              z = [{currentTrace.latent_vector.join(", ")}]
            </div>
            <div className="text-[11px] text-slate-400 mt-1">
              Compression:{" "}
              {overview?.model_summary?.architecture?.compression_ratio || "—"}×
            </div>
          </div>

          <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
            <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-1">
              6–7. Error vs Threshold (τ)
            </div>
            <div className="flex items-baseline gap-2">
              <span
                className={`text-lg font-bold font-mono ${
                  isFraudDecision ? "text-rose-400" : "text-emerald-400"
                }`}
              >
                {currentResult.reconstruction_error.toFixed(4)}
              </span>
              <span className="text-xs text-slate-400 font-mono">
                vs τ = {currentResult.threshold.toFixed(4)}
              </span>
            </div>
            <div className="text-[11px] text-slate-400 mt-1">
              Ratio: {currentResult.ratio_to_threshold.toFixed(2)}× threshold •{" "}
              {currentTrace.timings_ms.total} ms
            </div>
          </div>

          <div
            className={`rounded-xl border p-3.5 ${
              isFraudDecision
                ? "bg-rose-500/10 border-rose-500/40"
                : "bg-emerald-500/10 border-emerald-500/40"
            }`}
          >
            <div className="text-[11px] uppercase tracking-wider text-slate-300 mb-1">
              8. Real-Time Autoencoder Verdict
            </div>
            <div
              className={`text-lg font-bold flex items-center gap-2 ${
                isFraudDecision ? "text-rose-300" : "text-emerald-300"
              }`}
            >
              {isFraudDecision ? (
                <>
                  <AlertOctagon className="w-5 h-5" /> Suspicious Fraud
                </>
              ) : (
                <>
                  <CheckCircle2 className="w-5 h-5" /> Normal Transaction
                </>
              )}
            </div>
            <div className="text-[11px] text-slate-300 mt-1">
              Top anomaly driver:{" "}
              <span className="font-mono text-cyan-300">
                {currentResult.top_anomalous_features?.[0]?.feature}
              </span>{" "}
              ({currentResult.top_anomalous_features?.[0]?.error})
            </div>
          </div>
        </motion.div>
      )}
    </GlassCard>
  );
}
