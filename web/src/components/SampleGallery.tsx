import { useMemo, useState } from 'react';
import type { SampleItem, ScenarioFilter } from '../ocr/types';
import { SAMPLES, SCENARIOS } from '../samples';

interface SampleGalleryProps {
  activeSampleId: string | null;
  disabled: boolean;
  onSelect: (sample: SampleItem) => void;
}

export function SampleGallery({ activeSampleId, disabled, onSelect }: SampleGalleryProps) {
  const [scenario, setScenario] = useState<ScenarioFilter>('all');

  const visibleSamples = useMemo(
    () => (scenario === 'all' ? SAMPLES : SAMPLES.filter((sample) => sample.scenario === scenario)),
    [scenario]
  );

  return (
    <section className="samples-section" aria-label="示例">
      <div className="samples-bar">
        <h2>示例</h2>
        <div className="scenario-tabs" role="tablist" aria-label="筛选示例">
          {SCENARIOS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={scenario === item.id}
              className={`scenario-tab ${scenario === item.id ? 'active' : ''}`}
              onClick={() => setScenario(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="samples-grid">
        {visibleSamples.map((sample) => (
          <button
            key={sample.id}
            type="button"
            className={`sample-card ${activeSampleId === sample.id ? 'active' : ''}`}
            disabled={disabled}
            aria-pressed={activeSampleId === sample.id}
            onClick={() => onSelect(sample)}
          >
            <div className="sample-thumb">
              <img src={sample.url} alt={sample.title} loading="lazy" />
            </div>
            <div className="sample-meta">
              <span className="sample-title">{sample.title}</span>
              <span className={`sample-hint ${sample.expectedStatus === 'reject' ? 'is-reject' : ''}`}>
                {sample.expectedStatus === 'reject' ? '拒识' : sample.category}
              </span>
            </div>
          </button>
        ))}
      </div>
    </section>
  );
}
