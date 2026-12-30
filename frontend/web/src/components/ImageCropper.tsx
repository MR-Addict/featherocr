import { useState } from 'react';
import { ReactCrop, type PercentCrop } from 'react-image-crop';
import 'react-image-crop/dist/ReactCrop.css';
import type { CropRect } from '@featherocr/common/ocr/types';
import type { WebMessages } from '../i18n';

interface ImageCropperProps {
  src: string;
  initialCrop: CropRect | null;
  msg: WebMessages;
  onConfirm: (crop: CropRect) => void;
  onClear: () => void;
  onCancel: () => void;
}

const DEFAULT_CROP: PercentCrop = {
  unit: '%',
  x: 0,
  y: 0,
  width: 100,
  height: 100,
};

function toPercentCrop(crop: CropRect | null): PercentCrop {
  if (!crop) return DEFAULT_CROP;
  return {
    unit: '%',
    x: crop.x * 100,
    y: crop.y * 100,
    width: crop.width * 100,
    height: crop.height * 100,
  };
}

function toCropRect(crop: PercentCrop): CropRect | null {
  if (!crop || crop.width < 1 || crop.height < 1) return null;
  const x = Math.max(0, Math.min(1, crop.x / 100));
  const y = Math.max(0, Math.min(1, crop.y / 100));
  const width = Math.max(0, Math.min(1 - x, crop.width / 100));
  const height = Math.max(0, Math.min(1 - y, crop.height / 100));
  if (width <= 0 || height <= 0) return null;
  return { x, y, width, height };
}

function ResetIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M3 12a9 9 0 1 0 3-6.7L3 8"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M3 3v5h5"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M18 6L6 18M6 6l12 12"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M5 13l4 4L19 7"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function ImageCropper({
  src,
  initialCrop,
  msg,
  onConfirm,
  onClear,
  onCancel,
}: ImageCropperProps) {
  const [crop, setCrop] = useState<PercentCrop>(() => toPercentCrop(initialCrop));
  const validRect = toCropRect(crop);

  return (
    <div className="pane-inner">
      <div className="pane-header">
        <span className="pane-label">{msg.cropLabel}</span>
        <div className="pane-actions">
          {initialCrop && (
            <button
              type="button"
              className="icon-btn"
              aria-label={msg.restoreOriginal}
              title={msg.restoreOriginal}
              onClick={onClear}
            >
              <ResetIcon />
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            aria-label={msg.cancel}
            title={msg.cancel}
            onClick={onCancel}
          >
            <CloseIcon />
          </button>
          <button
            type="button"
            className="icon-btn primary"
            aria-label={msg.confirmCrop}
            title={msg.confirmCrop}
            disabled={!validRect}
            onClick={() => {
              if (validRect) onConfirm(validRect);
            }}
          >
            <CheckIcon />
          </button>
        </div>
      </div>

      <div className="pane-stage">
        <ReactCrop
          crop={crop}
          onChange={(_: unknown, percentCrop: PercentCrop) => setCrop(percentCrop)}
          minWidth={12}
          minHeight={12}
          keepSelection
          className="feather-crop"
        >
          <img src={src} alt={msg.cropAlt} draggable={false} />
        </ReactCrop>
      </div>
    </div>
  );
}
