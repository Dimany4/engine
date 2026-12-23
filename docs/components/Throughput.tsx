'use client';

import { useEffect, useState } from 'react';

const ENDPOINT = 'https://api.hanzo.ai/v1/benchmark/throughput';
const LABEL: Record<string, string> = { prefill: 'Prefill', decode: 'Decode', ttft: 'TTFT' };

interface Metric {
  median?: number | null;
  min?: number | null;
  max?: number | null;
  unit?: string;
}

interface BenchmarkRun {
  engine?: string;
  engineVersion?: string;
  engineBuild?: string;
  model?: string;
  format?: string;
  host?: string;
  promptTokens?: number;
  clients?: number;
  runs?: number;
  measuredAt?: string;
  quality?: { verdict?: string; checks?: string };
  metrics?: Record<string, Metric>;
}

export interface ThroughputProps {
  query: Record<string, string | number>;
  metrics?: string[];
  concurrent?: boolean;
  minPromptTokens?: number;
}

function reading(metric?: Metric): string {
  if (!metric || metric.median === undefined || metric.median === null) return '-';
  const unit = metric.unit ? ` ${metric.unit}` : '';
  const spread = metric.min === metric.max ? `${metric.min}` : `${metric.min}-${metric.max}`;
  return `${metric.median} (${spread})${unit}`;
}

export function Throughput({
  query,
  metrics = ['prefill', 'decode', 'ttft'],
  concurrent = false,
  minPromptTokens = 0,
}: ThroughputProps) {
  const [runs, setRuns] = useState<BenchmarkRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const search = new URLSearchParams(
    Object.entries(query).map(([k, v]) => [k, String(v)]),
  ).toString();

  useEffect(() => {
    let active = true;
    fetch(`${ENDPOINT}?${search}`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data) => {
        if (!active) return;
        const list: BenchmarkRun[] = Array.isArray(data?.runs) ? data.runs : Array.isArray(data) ? data : [];
        const filtered = list.filter((r) => {
          const ok = String(r?.quality?.verdict ?? '').toLowerCase() === 'pass';
          const pt = Number(r?.promptTokens ?? 0);
          return ok && pt >= minPromptTokens;
        });
        setRuns(filtered);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : 'unavailable');
      });
    return () => {
      active = false;
    };
  }, [search, minPromptTokens]);

  if (error) {
    return (
      <p className="text-sm text-fd-muted-foreground">
        Measured runs unavailable ({error}). Query <code>/v1/benchmark/throughput?{search}</code> directly.
      </p>
    );
  }
  if (!runs) {
    return <p className="text-sm text-fd-muted-foreground">Loading measured runs...</p>;
  }
  if (runs.length === 0) {
    return <p className="text-sm text-fd-muted-foreground">No verified runs match this filter yet.</p>;
  }

  return (
    <div className="my-4 overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr>
            {concurrent && <th>Clients</th>}
            <th>Prompt tokens</th>
            {metrics.map((m) => (
              <th key={m}>{LABEL[m] ?? m} (median, range)</th>
            ))}
            <th>Engine</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r, i) => (
            <tr key={i}>
              {concurrent && <td>{r.clients ?? '-'}</td>}
              <td>{r.promptTokens ?? '-'}</td>
              {metrics.map((m) => (
                <td key={m}>{reading(r.metrics?.[m])}</td>
              ))}
              <td>{`${r.engine ?? 'hanzo'} ${r.engineVersion ?? ''}`.trim()}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
