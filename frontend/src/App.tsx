import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  Check,
  Database,
  FlaskConical,
  MessageSquareText,
  Sparkles,
} from "lucide-react";
import { getMetrics, predictSentiment } from "./services/api";
import type { DatasetPreview, ModelInfo, Prediction } from "./types";
import "./App.css";

type TabId = "dataset" | "model" | "analyzer";

const tabs: { id: TabId; label: string; icon: typeof Database; number: string }[] = [
  { id: "dataset", label: "Dataset info", icon: Database, number: "01" },
  { id: "model", label: "Train model", icon: FlaskConical, number: "02" },
  { id: "analyzer", label: "Sentiment analyzer", icon: MessageSquareText, number: "03" },
];

const formatNumber = (value?: number) => (value ?? 0).toLocaleString();

function PreviewTable({ rows, cleaned = false }: { rows: DatasetPreview[]; cleaned?: boolean }) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th className="row-number">#</th>
            <th>Sentiment</th>
            <th>{cleaned ? "Cleaned text" : "Original text"}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.sentiment}-${index}`}>
              <td className="row-number">{String(index + 1).padStart(2, "0")}</td>
              <td><span className={`sentiment-tag ${row.sentiment.toLowerCase()}`}>{row.sentiment}</span></td>
              <td>{cleaned ? row.clean_text : row.text || <span className="muted">Empty text</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <p className="empty-note">Dataset preview will appear after training.</p>}
    </div>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState<TabId>("dataset");
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [metricsError, setMetricsError] = useState("");
  const [text, setText] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predictionError, setPredictionError] = useState("");
  const [loading, setLoading] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);

  useEffect(() => {
    getMetrics()
      .then(setModelInfo)
      .catch(() => setMetricsError("Could not load model information. Check that the backend is running."))
      .finally(() => setLoading(false));
  }, []);

  const handlePredict = async () => {
    if (!text.trim()) return;
    setAnalyzing(true);
    setPrediction(null);
    setPredictionError("");
    try {
      setPrediction(await predictSentiment(text));
    } catch {
      setPredictionError("Could not connect to the AI backend. Make sure the API is running, then try again.");
    } finally {
      setAnalyzing(false);
    }
  };

  const trainData = modelInfo?.dataset_info?.train;
  const report = modelInfo?.test_classification_report;
  const classMetrics = report
    ? Object.entries(report).filter((entry): entry is [string, Record<string, number>] => typeof entry[1] !== "number" && "f1-score" in entry[1])
    : [];

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="Sentiment Lab home">
          <span className="brand-mark"><Activity size={19} strokeWidth={2.5} /></span>
          <span>Twitter Entity Sentiment Analysis<span className="brand-light">(Kaggle)</span></span>
        </a>
        <div className="topbar-status"><span className={`status-dot ${modelInfo ? "online" : ""}`} />{modelInfo ? "Model ready" : "Connecting to model"}</div>
      </header>

      <nav className="tab-bar" aria-label="Workspace sections" role="tablist">
        {tabs.map(({ id, label, icon: Icon, number }) => (
          <button
            key={id}
            className={`tab-button ${activeTab === id ? "active" : ""}`}
            onClick={() => setActiveTab(id)}
            role="tab"
            aria-selected={activeTab === id}
            aria-controls={`${id}-panel`}
            id={`${id}-tab`}
          >
            <span className="tab-number">{number}</span><Icon size={17} />{label}
            {activeTab === id && <span className="tab-indicator" />}
          </button>
        ))}
      </nav>

      <div className="workspace-content">
        {loading && !modelInfo ? (
          <div className="state-card"><span className="loader" />Loading model workspace…</div>
        ) : metricsError && !modelInfo ? (
          <div className="state-card error-state"><strong>Can’t reach the model</strong><span>{metricsError}</span></div>
        ) : (
          <>
            {activeTab === "dataset" && (
              <section id="dataset-panel" role="tabpanel" aria-labelledby="dataset-tab" className="tab-panel">
                <div className="section-heading">
                  <div><span className="section-kicker">01 / DATA OVERVIEW</span><h2>Inside the dataset</h2><p>A quick look at the data used to teach the classifier.</p></div>
                  <span className="dataset-badge"><Database size={15} /> {modelInfo?.dataset ?? "Sentiment dataset"}</span>
                </div>

                <div className="stats-grid dataset-stats">
                  <StatCard label="Raw training rows" value={formatNumber(trainData?.raw_samples ?? trainData?.input_samples)} note="Before cleanup" icon={<Database size={17} />} />
                  <StatCard label="Ready for training" value={formatNumber(trainData?.retained_samples)} note="After cleanup" icon={<Check size={17} />} accent />
                  <StatCard label="Missing / blank" value={formatNumber(trainData?.null_count ?? trainData?.removed_missing_or_blank)} note="Rows removed" icon={<span className="stat-symbol">∅</span>} />
                  <StatCard label="Duplicate text" value={formatNumber(trainData?.duplicate_count ?? trainData?.removed_duplicate_text)} note="Rows removed" icon={<span className="stat-symbol">↻</span>} />
                </div>

                <div className="data-panels">
                  <div className="content-card">
                    <div className="card-heading"><div><span className="step-label">A</span><div><h3>Before cleanup</h3><p>Original examples from the training file</p></div></div><span className="count-pill">5 rows</span></div>
                    <PreviewTable rows={trainData?.preview_before ?? []} />
                  </div>
                  <div className="content-card">
                    <div className="card-heading"><div><span className="step-label cleaned-step">B</span><div><h3>After cleanup</h3><p>Text normalized and ready for the model</p></div></div><span className="count-pill">5 rows</span></div>
                    <PreviewTable rows={trainData?.preview_after ?? []} cleaned />
                  </div>
                </div>
                <div className="note-strip"><Sparkles size={17} /><span><strong>Text preprocessing</strong> removes links, mentions, hashtag markers, and extra whitespace before training.</span></div>
              </section>
            )}

            {activeTab === "model" && (
              <section id="model-panel" role="tabpanel" aria-labelledby="model-tab" className="tab-panel">
                <div className="section-heading">
                  <div><span className="section-kicker">02 / MODEL PERFORMANCE</span><h2>How the model performs</h2><p>Evaluation results from held-out test data and the provided validation set.</p></div>
                  <span className="model-badge"><FlaskConical size={15} /> {modelInfo?.model ?? "Sentiment classifier"}</span>
                </div>

                <div className="stats-grid model-stats">
                  <StatCard label="Test accuracy" value={`${modelInfo?.test_accuracy ?? 0}%`} note="Held-out test split" icon={<BarChart3 size={17} />} accent />
                  <StatCard label="Training examples" value={formatNumber(modelInfo?.train_samples)} note="Used to fit the model" icon={<Database size={17} />} />
                  <StatCard label="Validation accuracy" value={`${modelInfo?.validation_accuracy ?? 0}%`} note={`${formatNumber(modelInfo?.validation_samples)} validation rows`} icon={<Check size={17} />} />
                  <StatCard label="Weighted F1 score" value={`${modelInfo?.f1_score ?? 0}%`} note="Precision / recall balance" icon={<Activity size={17} />} />
                </div>

                <div className="content-card performance-card">
                  <div className="card-heading"><div><span className="step-label">+</span><div><h3>Additional test metrics</h3><p>Weighted scores across all sentiment classes</p></div></div></div>
                  <div className="metric-lines">
                    <MetricLine label="Precision" value={modelInfo?.precision ?? 0} />
                    <MetricLine label="Recall" value={modelInfo?.recall ?? 0} />
                    <MetricLine label="F1 score" value={modelInfo?.f1_score ?? 0} />
                  </div>
                  {classMetrics.length > 0 && (
                    <div className="table-scroll class-table-wrap">
                      <table className="class-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>Examples</th></tr></thead>
                        <tbody>{classMetrics.map(([label, values]) => <tr key={label}><td><span className={`sentiment-tag ${label.toLowerCase()}`}>{label}</span></td><td>{(values.precision * 100).toFixed(1)}%</td><td>{(values.recall * 100).toFixed(1)}%</td><td>{(values["f1-score"] * 100).toFixed(1)}%</td><td>{formatNumber(values.support)}</td></tr>)}</tbody>
                      </table>
                    </div>
                  )}
                </div>
                <div className="note-strip"><ArrowUpRight size={17} /><span>Training split: <strong>{formatNumber(trainData?.retained_samples)} cleaned examples</strong>. Test split: <strong>{formatNumber(modelInfo?.test_samples)} examples</strong>.</span></div>
              </section>
            )}

            {activeTab === "analyzer" && (
              <section id="analyzer-panel" role="tabpanel" aria-labelledby="analyzer-tab" className="tab-panel analyzer-panel">
                <div className="section-heading">
                  <div><span className="section-kicker">03 / TRY IT YOURSELF</span><h2>Read the room</h2><p>Paste a post or comment and let the model interpret its tone.</p></div>
                  <span className="model-badge"><span className="status-dot online" /> Live prediction</span>
                </div>

                <div className="analyzer-layout">
                  <div className="content-card analyzer-input-card">
                    <label htmlFor="sentiment-text" className="field-label">Your text</label>
                    <textarea
                      id="sentiment-text"
                      value={text}
                      onChange={(event) => { setText(event.target.value); setPrediction(null); setPredictionError(""); }}
                      placeholder="Type or paste a social post here…"
                      rows={7}
                      maxLength={5000}
                    />
                    <div className="input-footer"><span>Up to 5,000 characters</span><span>{text.length.toLocaleString()} / 5,000</span></div>
                    {predictionError && <p className="inline-error" role="alert">{predictionError}</p>}
                    <button className="analyze-button" onClick={handlePredict} disabled={analyzing || !text.trim()}>
                      {analyzing ? <><span className="button-spinner" /> Analyzing…</> : <><Sparkles size={17} /> Analyze sentiment <ArrowUpRight size={16} /></>}
                    </button>
                  </div>

                  <div className={`result-card ${prediction ? "has-result" : ""}`}>
                    {prediction ? (
                      <>
                        <div className="result-topline"><span>ANALYSIS RESULT</span><span className="result-check"><Check size={14} /></span></div>
                        <span className={`result-sentiment ${prediction.sentiment.toLowerCase()}`}>{prediction.sentiment}</span>
                        <p className="result-caption">Overall sentiment detected in your text.</p>
                        <div className="confidence-row"><span>Confidence</span><strong>{prediction.confidence}%</strong></div>
                        <div className="confidence-track"><span style={{ width: `${prediction.confidence}%` }} /></div>
                        <div className="score-row"><span>Polarity score</span><strong>{prediction.score > 0 ? "+" : ""}{prediction.score.toFixed(2)}</strong></div>
                        {prediction.probabilities && <div className="probability-list">{Object.entries(prediction.probabilities).map(([label, probability]) => <div key={label}><span>{label}</span><strong>{probability.toFixed(1)}%</strong></div>)}</div>}
                        <blockquote>“{prediction.text}”</blockquote>
                      </>
                    ) : (
                      <div className="result-placeholder"><span className="placeholder-icon"><MessageSquareText size={23} /></span><span className="section-kicker">YOUR RESULT</span><h3>Sentiment will appear here</h3><p>Submit some text to see its predicted tone, confidence, and polarity.</p><div className="placeholder-line" /><div className="placeholder-line short" /></div>
                    )}
                  </div>
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </main>
  );
}

function StatCard({ label, value, note, icon, accent = false }: { label: string; value: string; note: string; icon: ReactNode; accent?: boolean }) {
  return <article className={`stat-card ${accent ? "accent" : ""}`}><div className="stat-top"><span>{label}</span><span className="stat-icon">{icon}</span></div><strong className="stat-value">{value}</strong><span className="stat-note">{note}</span></article>;
}

function MetricLine({ label, value }: { label: string; value: number }) {
  return <div className="metric-line"><div><span>{label}</span><strong>{value.toFixed(2)}%</strong></div><div className="metric-track"><span style={{ width: `${Math.min(value, 100)}%` }} /></div></div>;
}

export default App;
