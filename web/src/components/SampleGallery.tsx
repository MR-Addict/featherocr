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

  const counts = useMemo(() => {
    const next: Record<ScenarioFilter, number> = {
      all: SAMPLES.length,
      meters: 0,
      labels: 0,
      scenes: 0,
      captcha: 0,
      reject: 0,
    };
    for (const sample of SAMPLES) next[sample.scenario] += 1;
    return next;
  }, []);

  const activeScenario = SCENARIOS.find((item) => item.id === scenario) ?? SCENARIOS[0];
  const visibleSamples = useMemo(
    () => (scenario === 'all' ? SAMPLES : SAMPLES.filter((sample) => sample.scenario === scenario)),
    [scenario]
  );

  return (
    <section className="samples-section" aria-label="场景示例">
      <div className="section-head">
        <h2>场景示例</h2>
        <span>点击示例，在本地模型与当前阈值下识别</span>
      </div>

      <div className="scenario-tabs" role="group" aria-label="按场景筛选示例">
        {SCENARIOS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`scenario-tab ${scenario === item.id ? 'active' : ''}`}
            aria-pressed={scenario === item.id}
            onClick={() => setScenario(item.id)}
          >
            {item.label}
            <span className="tab-count">{counts[item.id]}</span>
          </button>
        ))}
      </div>

      <p className="scenario-desc">{activeScenario.description}</p>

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
            <div className="sample-info">
              <div className="sample-title-row">
                <strong>{sample.title}</strong>
                <span className="sample-category">{sample.category}</span>
              </div>
              <span className="sample-desc">{sample.description}</span>
              <div className="sample-tags">
                {sample.tags.map((tag) => (
                  <span className="sample-tag" key={tag}>
                    {tag}
                  </span>
                ))}
              </div>
            </div>
          </button>
        ))}
      </div>
    </section>
  );
}
