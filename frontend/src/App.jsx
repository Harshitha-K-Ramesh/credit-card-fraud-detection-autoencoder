import { AnimatePresence, motion } from "framer-motion";
import { Loader2, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "./api/client";
import Sidebar from "./components/Sidebar";
import AboutPage from "./pages/AboutPage";
import ArchitecturePage from "./pages/ArchitecturePage";
import DashboardPage from "./pages/DashboardPage";
import DatasetPage from "./pages/DatasetPage";
import EvaluationPage from "./pages/EvaluationPage";
import HomePage from "./pages/HomePage";
import TrainingPage from "./pages/TrainingPage";
import TransactionAnalysisPage from "./pages/TransactionAnalysisPage";

export default function App() {
  const [activePage, setActivePage] = useState("home");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [overview, setOverview] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [training, setTraining] = useState(null);
  const [evaluation, setEvaluation] = useState(null);

  const loadAll = async () => {
    setLoading(true);
    setError("");
    try {
      const [ov, ds, exp, tr, ev] = await Promise.all([
        api.getOverview(),
        api.getDataset(),
        api.getExperiments(),
        api.getTraining(),
        api.getEvaluation(),
      ]);
      setOverview(ov);
      setDataset(ds);
      setExperiments(exp);
      setTraining(tr);
      setEvaluation(ev);
    } catch (err) {
      setError(
        err.message ||
          "Unable to connect to the FastAPI backend. Ensure training artifacts exist and the API server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const renderPage = () => {
    switch (activePage) {
      case "home":
        return <HomePage overview={overview} onNavigate={setActivePage} />;
      case "dashboard":
        return <DashboardPage overview={overview} />;
      case "dataset":
        return <DatasetPage dataset={dataset} />;
      case "architecture":
        return <ArchitecturePage trainingData={training} />;
      case "training":
        return (
          <TrainingPage trainingData={training} experimentsData={experiments} />
        );
      case "analysis":
        return <TransactionAnalysisPage overview={overview} />;
      case "evaluation":
        return <EvaluationPage evaluationData={evaluation} />;
      case "about":
        return <AboutPage overview={overview} />;
      default:
        return <HomePage overview={overview} onNavigate={setActivePage} />;
    }
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        modelSummary={overview?.model_summary}
      />

      <main className="flex-1 lg:pl-64">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {loading ? (
            <div className="flex flex-col items-center justify-center min-h-[70vh] gap-4">
              <Loader2 className="w-10 h-10 text-cyan-400 animate-spin" />
              <div className="text-slate-300 text-sm">
                Loading SentinelAE Deep Learning Telemetry...
              </div>
            </div>
          ) : error ? (
            <div className="rounded-2xl bg-rose-500/10 border border-rose-500/35 p-6 text-center space-y-4 max-w-xl mx-auto mt-16">
              <div className="text-lg font-semibold text-rose-300">
                Backend Connection Notice
              </div>
              <p className="text-sm text-slate-300">{error}</p>
              <button
                onClick={loadAll}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 text-sm font-medium"
              >
                <RefreshCw className="w-4 h-4" /> Retry Connection
              </button>
            </div>
          ) : (
            <AnimatePresence mode="wait">
              <motion.div
                key={activePage}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.22 }}
              >
                {renderPage()}
              </motion.div>
            </AnimatePresence>
          )}
        </div>
      </main>
    </div>
  );
}
