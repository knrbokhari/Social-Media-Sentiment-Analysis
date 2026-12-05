
import { useEffect, useState } from "react";
import {
  getMetrics,
  predictSentiment,
} from "./services/api";

import type { Metrics, Prediction } from "./types";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import "./App.css";

function App() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);

  const [text, setText] = useState("");

  const [prediction, setPrediction] =
    useState<Prediction | null>(null);

  const [loading, setLoading] = useState(false);

  useEffect(() => {
    getMetrics()
      .then(setMetrics)
      .catch(console.error);
  }, []);

  const handlePredict = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setPrediction(null);

    try {
      const result = await predictSentiment(text);
      setPrediction(result);
    } catch {
      alert("Could not connect to AI backend");
    } finally {
      setLoading(false);
    }
  };

  const distributionData = metrics
    ? Object.entries(metrics.dataset_distribution).map(
        ([sentiment, count]) => ({
          sentiment,
          count,
        })
      )
    : [];

  return (
    <div className="dashboard">

      <header>
        <h1>Social Media Sentiment Analyzer</h1>

        <p>
          Machine Learning powered sentiment classification
        </p>
      </header>

      {!metrics ? (
        <p>Loading model metrics...</p>
      ) : (
        <>
          {/* Metrics Cards */}

          <div className="metrics-grid">

            <div className="metric-card">
              <h3>Training Accuracy</h3>
              <h2>{metrics.train_accuracy}%</h2>
            </div>

            <div className="metric-card">
              <h3>Testing Accuracy</h3>
              <h2>{metrics.test_accuracy}%</h2>
            </div>

            <div className="metric-card">
              <h3>Precision</h3>
              <h2>{metrics.precision}%</h2>
            </div>

            <div className="metric-card">
              <h3>Recall</h3>
              <h2>{metrics.recall}%</h2>
            </div>

            <div className="metric-card">
              <h3>F1 Score</h3>
              <h2>{metrics.f1_score}%</h2>
            </div>

            <div className="metric-card">
              <h3>Total Dataset</h3>
              <h2>{metrics.total_samples.toLocaleString()}</h2>
            </div>

          </div>

          {/* Dataset Distribution */}

          <section className="section">
            <h2>Dataset Sentiment Distribution</h2>

            <div style={{ width: "100%", height: 300 }}>
              <ResponsiveContainer>
                <BarChart data={distributionData}>
                  <XAxis dataKey="sentiment" />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="count" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Confusion Matrix */}

          <section className="section">
            <h2>Confusion Matrix</h2>

            <table>
              <thead>
                <tr>
                  <th>Actual / Predicted</th>

                  {metrics.classes.map((cls) => (
                    <th key={cls}>{cls}</th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {metrics.confusion_matrix.map(
                  (row, rowIndex) => (
                    <tr key={rowIndex}>
                      <th>{metrics.classes[rowIndex]}</th>

                      {row.map((value, colIndex) => (
                        <td key={colIndex}>{value}</td>
                      ))}
                    </tr>
                  )
                )}
              </tbody>
            </table>
          </section>

          {/* Sentiment Analyzer */}

          <section className="section analyzer">
            <h2>Try the AI Model</h2>

            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Enter a social media comment..."
              rows={5}
            />

            <button
              onClick={handlePredict}
              disabled={loading || !text.trim()}
            >
              {loading
                ? "Analyzing..."
                : "Analyze Sentiment"}
            </button>

            {prediction && (
              <div className="prediction-result">

                <h3>
                  Sentiment: {prediction.sentiment}
                </h3>

                <p>
                  Confidence: {prediction.confidence}%
                </p>

                <p>
                  Text: {prediction.text}
                </p>

              </div>
            )}

          </section>
        </>
      )}

    </div>
  );
}

export default App;
