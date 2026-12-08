export interface DatasetPreview {
  text: string;
  sentiment: string;
  clean_text: string;
}

export interface DatasetSplitInfo {
  input_samples: number;
  raw_samples: number;
  removed_missing_or_blank: number;
  removed_conflicting_labels: number;
  removed_duplicate_text: number;
  retained_samples: number;
  null_count: number;
  duplicate_count: number;
  preview_before?: DatasetPreview[];
  preview_after?: DatasetPreview[];
}

export interface ModelInfo {
  model: string;
  dataset: string;
  labels: string[];
  train_samples: number;
  test_samples: number;
  validation_samples: number;
  validation_accuracy: number;
  test_accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  dataset_info?: {
    train: DatasetSplitInfo;
    validation: DatasetSplitInfo;
  };
  test_classification_report?: Record<string, Record<string, number> | number>;
}

export interface Prediction {
  text: string;
  sentiment: string;
  score: number;
  confidence: number;
  probabilities?: Record<string, number>;
}
