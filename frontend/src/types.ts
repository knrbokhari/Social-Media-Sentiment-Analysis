/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Metrics {
  train_accuracy: number;
  test_accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;

  classes: string[];
  confusion_matrix: number[][];

  classification_report: Record<string, any>;

  dataset_distribution: Record<string, number>;

  total_samples: number;
  train_samples: number;
  test_samples: number;
}

export interface Prediction {
  text: string;
  sentiment: string;
  confidence: number;
}
