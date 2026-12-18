import { motion } from "framer-motion";
import { ArrowRight, Cpu, Layers, Sliders } from "lucide-react";
import GlassCard from "../components/GlassCard";

export default function ArchitecturePage({ trainingData }) {
  const meta = trainingData?.model_meta;
  const arch = meta?.architecture;
  const cfg = meta?.config;

  if (!arch) {
    return <div className="text-slate-400">Loading Autoencoder architecture...</div>;
  }

  const encoderLayers = arch.encoder_flow || [];
  const decoderLayers = arch.decoder_flow || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white">
          Autoencoder Model Architecture
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Selected best configuration: <span className="text-cyan-300">{meta.best_experiment_name}</span>
        </p>
      </div>

      {/* Visual Architecture Diagram */}
      <GlassCard className="border-purple-500/25">
        <div className="flex items-center gap-2 mb-5">
          <Cpu className="w-5 h-5 text-cyan-400" />
          <h2 className="text-base font-semibold text-white">
            Symmetric Encoder → Bottleneck → Decoder Topology
          </h2>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-3 py-4">
          {encoderLayers.map((dim, idx) => {
            const isInput = idx === 0;
            const isBottleneck = idx === encoderLayers.length - 1;
            return (
              <div key={`enc-${idx}`} className="flex items-center gap-3">
                <motion.div
                  initial={{ scale: 0.9, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ delay: idx * 0.08 }}
                  className={`rounded-2xl px-4 py-4 border text-center min-w-[105px] ${
                    isBottleneck
                      ? "bg-purple-500/20 border-purple-400 shadow-glowPurple"
                      : isInput
                      ? "bg-cyan-500/15 border-cyan-400/50"
                      : "bg-blue-500/10 border-blue-400/35"
                  }`}
                >
                  <div className="text-[11px] uppercase tracking-wider text-slate-300">
                    {isInput ? "Input" : isBottleneck ? "Latent z" : `Encoder ${idx}`}
                  </div>
                  <div className="text-2xl font-bold text-white font-mono mt-1">
                    {dim}D
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    {isInput
                      ? "Scaled Features"
                      : isBottleneck
                      ? "Bottleneck"
                      : `${arch.activation.toUpperCase()} + ${arch.norm_type}`}
                  </div>
                </motion.div>
                <ArrowRight className="w-4 h-4 text-cyan-400 shrink-0" />
              </div>
            );
          })}

          {decoderLayers.slice(1).map((dim, idx) => {
            const isOutput = idx === decoderLayers.slice(1).length - 1;
            return (
              <div key={`dec-${idx}`} className="flex items-center gap-3">
                <motion.div
                  initial={{ scale: 0.9, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ delay: (encoderLayers.length + idx) * 0.08 }}
                  className={`rounded-2xl px-4 py-4 border text-center min-w-[105px] ${
                    isOutput
                      ? "bg-emerald-500/15 border-emerald-400/50"
                      : "bg-indigo-500/10 border-indigo-400/35"
                  }`}
                >
                  <div className="text-[11px] uppercase tracking-wider text-slate-300">
                    {isOutput ? "Output x̂" : `Decoder ${idx + 1}`}
                  </div>
                  <div className="text-2xl font-bold text-white font-mono mt-1">
                    {dim}D
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    {isOutput
                      ? "Reconstructed"
                      : `${arch.activation.toUpperCase()} + ${arch.norm_type}`}
                  </div>
                </motion.div>
                {!isOutput && <ArrowRight className="w-4 h-4 text-purple-400 shrink-0" />}
              </div>
            );
          })}
        </div>
      </GlassCard>

      {/* Hyperparameters & Mathematical Mechanism */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <div className="flex items-center gap-2 mb-4">
            <Sliders className="w-4 h-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-white">
              Optimized Architecture Parameters
            </h2>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            {[
              ["Input Dimension", `${arch.input_dim} features`],
              ["Latent Bottleneck", `${arch.latent_dim} dims (${arch.compression_ratio}×)`],
              ["Hidden Layers", `[${arch.encoder_hidden_dims.join(" → ")}]`],
              ["Activation Function", arch.activation.toUpperCase()],
              ["Normalization", arch.norm_type],
              ["Dropout Rate", String(arch.dropout)],
              ["Trainable Parameters", arch.trainable_parameters.toLocaleString()],
              ["Feature Scaler", cfg.scaler_name],
              ["Training Loss", cfg.train_loss_type.toUpperCase()],
              ["Anomaly Score Metric", cfg.score_metric.toUpperCase()],
              ["Learning Rate", String(cfg.learning_rate)],
              ["Denoising Noise σ", String(cfg.noise_std || 0)],
            ].map(([label, val]) => (
              <div
                key={label}
                className="rounded-xl bg-slate-900/75 border border-slate-800 p-3"
              >
                <div className="text-xs text-slate-400">{label}</div>
                <div className="font-mono font-semibold text-slate-100 mt-0.5">{val}</div>
              </div>
            ))}
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center gap-2 mb-4">
            <Layers className="w-4 h-4 text-purple-400" />
            <h2 className="text-base font-semibold text-white">
              Why the Autoencoder Catches Fraud Without Labels
            </h2>
          </div>
          <div className="space-y-3 text-sm text-slate-300 leading-relaxed">
            <p>
              <span className="text-cyan-300 font-semibold">1. Normal-Only Manifold Learning:</span>{" "}
              During training, the network sees only legitimate cardholder transactions. The narrow{" "}
              <span className="font-mono text-purple-300">{arch.latent_dim}D</span> bottleneck forces
              the encoder to capture the shared correlation structure of normal spending.
            </p>
            <p>
              <span className="text-cyan-300 font-semibold">2. Denoising Regularization:</span>{" "}
              Gaussian corruption during training prevents identity memorization and forces smooth
              manifold projection.
            </p>
            <p>
              <span className="text-cyan-300 font-semibold">3. Reconstruction Error Signal:</span>{" "}
              When an unseen fraudulent transaction arrives with unusual PCA correlations, the
              decoder cannot faithfully reconstruct it from the normal manifold, producing a large
              reconstruction error.
            </p>
            <p>
              <span className="text-cyan-300 font-semibold">4. Validation Thresholding:</span>{" "}
              Transactions with error ≥{" "}
              <span className="font-mono text-amber-300">{meta.threshold.toFixed(5)}</span> (selected
              strictly on the Validation set) are flagged as suspicious.
            </p>
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
