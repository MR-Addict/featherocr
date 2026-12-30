export interface CropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ModelConfig {
  version: string;
  alphabet: string;
  input_width: number;
  input_height: number;
  stretch?: number;
  threshold: number;
}

export type OcrStatus = 'ok' | 'low_confidence' | 'empty';

export interface OcrResult {
  text: string;
  candidate: string;
  status: OcrStatus;
  score: number;
  elapsedMs: number;
  sourceWidth: number;
  sourceHeight: number;
  resizedWidth: number;
  inputHeight: number;
}

export interface DecodedImage {
  rgb: Uint8Array;
  width: number;
  height: number;
}

export interface PreprocessedTensor {
  data: Float32Array;
  resizedWidth: number;
}

export interface LongLineSegment {
  x0: number;
  x1: number;
}
