export interface ModelConfig {
  version: string;
  decoder: string;
  alphabet: string;
  input_width: number;
  input_height: number;
  pad_mode?: string;
  stretch?: number;
  threshold: number;
}

export type OcrStatus = 'ok' | 'low_confidence' | 'empty';

export interface OcrResult {
  text: string;
  candidate: string;
  status: OcrStatus;
  score: number;
  threshold: number;
  elapsedMs: number;
  sourceWidth: number;
  sourceHeight: number;
  resizedWidth: number;
  inputWidth: number;
  inputHeight: number;
  modelVersion: string;
}

export interface SampleItem {
  id: string;
  title: string;
  category: string;
  description: string;
  url: string;
  sourceNote: string;
  expectedHint?: string;
}
