import { BookOpen, Cpu, Database, Layers, ShieldCheck } from "lucide-react";
import AcademicBanner from "../components/AcademicBanner";
import GlassCard from "../components/GlassCard";

export default function AboutPage({ overview }) {
  const info = overview?.project_info;

  return (
    <div className="space-y-6">
      <AcademicBanner />

      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-white">About the Project</h1>
        <p className="text-sm text-slate-400 mt-1">
          Academic Deep Learning project demonstrating unsupervised credit card anomaly detection.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <div className="flex items-center gap-2 mb-3">
            <BookOpen className="w-4 h-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-white">Problem Statement & Approach</h2>
          </div>
          <p className="text-sm text-slate-300 leading-relaxed">{info?.problem_statement}</p>
          <p className="text-sm text-slate-300 leading-relaxed mt-3">
            Unlike supervised classifiers that rely heavily on labeled fraud examples, an
            unsupervised Autoencoder models only normal cardholder behavior during training. Any
            novel or suspicious transaction that deviates from the learned manifold triggers a high
            reconstruction error and is flagged for review.
          </p>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center gap-2 mb-3">
            <Layers className="w-4 h-4 text-purple-400" />
            <h2 className="text-base font-semibold text-white">Full-Stack Technology Stack</h2>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs sm:text-sm">
            {[
              ["Deep Learning", "PyTorch Autoencoder"],
              ["Backend API", "Python FastAPI + Uvicorn"],
              ["Data Science", "Pandas, NumPy, Scikit-learn"],
              ["Frontend UI", "React.js + Vite"],
              ["Styling", "Tailwind CSS (Glassmorphism)"],
              ["Animations & Charts", "Framer Motion + Recharts"],
            ].map(([k, v]) => (
              <div
                key={k}
                className="rounded-xl bg-slate-900/75 border border-slate-800 p-3"
              >
                <div className="text-xs text-slate-400">{k}</div>
                <div className="font-semibold text-white mt-0.5">{v}</div>
              </div>
            ))}
          </div>
        </GlassCard>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <GlassCard>
          <Database className="w-5 h-5 text-cyan-400 mb-2" />
          <div className="font-semibold text-white text-sm">ULB Historical Dataset</div>
          <p className="text-xs text-slate-400 mt-1 leading-relaxed">
            284,807 credit card transactions (492 frauds, 0.1727%) acquired automatically with zero
            manual setup and deduplicated before splitting.
          </p>
        </GlassCard>

        <GlassCard>
          <Cpu className="w-5 h-5 text-purple-400 mb-2" />
          <div className="font-semibold text-white text-sm">Systematic Optimization</div>
          <p className="text-xs text-slate-400 mt-1 leading-relaxed">
            10 Autoencoder experiments benchmarked across latent space sizes, activations, scalers,
            denoising noise, and error metrics using Validation only.
          </p>
        </GlassCard>

        <GlassCard>
          <ShieldCheck className="w-5 h-5 text-emerald-400 mb-2" />
          <div className="font-semibold text-white text-sm">Strict Integrity</div>
          <p className="text-xs text-slate-400 mt-1 leading-relaxed">
            Zero data leakage: scalers and Autoencoder weights fit strictly on normal training data,
            while the Test split remains unseen until final evaluation.
          </p>
        </GlassCard>
      </div>
    </div>
  );
}
