import { useState } from 'react';
import type { WebMessages } from '../i18n';
import { SAMPLES, SCENARIOS, type SampleItem, type ScenarioFilter } from '../samples';

interface SampleGalleryProps {
  activeSampleId: string | null;
  disabled: boolean;
  msg: WebMessages;
  onSelect: (sample: SampleItem) => void;
}

export function SampleGallery({ activeSampleId, disabled, msg, onSelect }: SampleGalleryProps) {
  const [scenario, setScenario] = useState<ScenarioFilter>('all');
  const visibleSamples =
    scenario === 'all' ? SAMPLES : SAMPLES.filter((sample) => sample.scenario === scenario);

  return (
    <section className="samples-section" aria-label={msg.samplesHeading}>
      <div className="samples-bar">
        <h2>{msg.samplesHeading}</h2>
        <div className="scenario-tabs" role="tablist" aria-label={msg.samplesFilterAria}>
          {SCENARIOS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={scenario === item.id}
              className={`scenario-tab ${scenario === item.id ? 'active' : ''}`}
              onClick={() => setScenario(item.id)}
            >
              {msg.scenarios[item.id]}
            </button>
          ))}
        </div>
      </div>

      <div className="samples-grid">
        {visibleSamples.map((sample) => {
          const localized = msg.sampleMeta[sample.id];
          const title = localized?.title ?? sample.title;
          const category = localized?.category ?? sample.category;
          return (
            <button
              key={sample.id}
              type="button"
              className={`sample-card ${activeSampleId === sample.id ? 'active' : ''}`}
              disabled={disabled}
              aria-pressed={activeSampleId === sample.id}
              onClick={() => onSelect(sample)}
            >
              <div className="sample-thumb">
                <img src={sample.url} alt={title} loading="lazy" />
              </div>
              <div className="sample-meta">
                <span className="sample-title">{title}</span>
                <span className={`sample-hint ${sample.scenario === 'reject' ? 'is-reject' : ''}`}>
                  {sample.scenario === 'reject' ? msg.rejectHint : category}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
