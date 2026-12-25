import React, { useState } from 'react';
import { Sparkles, ArrowRight, SlidersHorizontal, CheckCircle2, Loader2 } from 'lucide-react';
import type { ParsedCampaignGoal } from '../types/campaign';
import { formatINR } from '../utils/format';

interface Props {
  brief: string;
  setBrief: (val: string) => void;
  parsedGoal: ParsedCampaignGoal | null;
  loading: boolean;
  onParse: () => void;
  onGeneratePlan: (overrides?: { budget_inr?: number; objective?: 'reach' | 'engagement' | 'balanced' }) => void;
}

const EXAMPLE_BRIEFS = [
  'We are launching an organic skincare product for college students. We have ₹10 lakh. Prioritize engagement and reach.',
  'Launching a matte sunscreen for Gen Z college students with ₹8 lakh budget, focus on maximum reach and avoid politics.',
  'Promote our budget wireless earbuds for gamers and tech enthusiasts. Budget ₹6 lakh. Prioritize engagement.',
];

export const CampaignWorkspace: React.FC<Props> = ({
  brief,
  setBrief,
  parsedGoal,
  loading,
  onParse,
  onGeneratePlan,
}) => {
  const [budgetOverride, setBudgetOverride] = useState<number | undefined>(undefined);
  const [objectiveOverride, setObjectiveOverride] = useState<'reach' | 'engagement' | 'balanced' | undefined>(undefined);

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300">
              <Sparkles className="h-3.5 w-3.5" /> AI-Native Campaign Intake
            </span>
            <h1 className="mt-3 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
              Describe your campaign goal in plain words
            </h1>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
              No filters or spreadsheets. Spend It Right extracts your requirements, runs three specialist agents on real historical creator performance, and optimizes every rupee.
            </p>
          </div>
        </div>

        <div className="mt-5">
          <label htmlFor="campaign-brief" className="sr-only">
            Campaign Brief
          </label>
          <textarea
            id="campaign-brief"
            rows={3}
            value={brief}
            onChange={(e) => setBrief(e.target.value)}
            placeholder="e.g., We are launching an organic skincare product for college students. We have ₹10 lakh. Prioritize engagement and reach."
            className="w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
          />
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Try an example:</span>
          {EXAMPLE_BRIEFS.map((ex, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setBrief(ex)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
            >
              Example {idx + 1}
            </button>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1.5 text-xs text-slate-500">
              <SlidersHorizontal className="h-3.5 w-3.5" /> Quick budget:
            </div>
            {[1_000_000, 800_000, 600_000].map((amt) => (
              <button
                key={amt}
                type="button"
                onClick={() => setBudgetOverride(amt)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  budgetOverride === amt
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                }`}
              >
                {formatINR(amt)}
              </button>
            ))}

            <select
              aria-label="Campaign objective override"
              value={objectiveOverride || ''}
              onChange={(e) =>
                setObjectiveOverride((e.target.value || undefined) as 'reach' | 'engagement' | 'balanced' | undefined)
              }
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <option value="">Auto objective</option>
              <option value="balanced">Balanced (Reach + Engagement)</option>
              <option value="reach">Maximize Reach</option>
              <option value="engagement">Maximize Engagement</option>
            </select>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onParse}
              disabled={loading || brief.trim().length < 5}
              className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              Preview Extraction
            </button>
            <button
              type="button"
              onClick={() =>
                onGeneratePlan({
                  budget_inr: budgetOverride,
                  objective: objectiveOverride,
                })
              }
              disabled={loading || brief.trim().length < 5}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Running Agents...
                </>
              ) : (
                <>
                  Generate Spending Plan <ArrowRight className="h-4 w-4" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {parsedGoal && (
        <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-5 dark:border-emerald-900/50 dark:bg-emerald-950/20">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-emerald-800 dark:text-emerald-300">
              <CheckCircle2 className="h-4 w-4" /> Extracted Campaign Requirements
            </div>
            <span className="rounded-full bg-white px-2.5 py-0.5 text-xs font-medium text-slate-600 shadow-sm dark:bg-slate-800 dark:text-slate-300">
              Parser: {parsedGoal.extraction_provider}
            </span>
          </div>
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl bg-white p-3 shadow-sm dark:bg-slate-900">
              <div className="text-xs text-slate-500">Product</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-white">{parsedGoal.product}</div>
            </div>
            <div className="rounded-xl bg-white p-3 shadow-sm dark:bg-slate-900">
              <div className="text-xs text-slate-500">Target Audience</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-white">{parsedGoal.target_audience}</div>
            </div>
            <div className="rounded-xl bg-white p-3 shadow-sm dark:bg-slate-900">
              <div className="text-xs text-slate-500">Objective</div>
              <div className="mt-0.5 text-sm font-semibold capitalize text-indigo-700 dark:text-indigo-300">{parsedGoal.objective}</div>
            </div>
            <div className="rounded-xl bg-white p-3 shadow-sm dark:bg-slate-900">
              <div className="text-xs text-slate-500">Budget</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-white">{formatINR(parsedGoal.budget_inr)}</div>
            </div>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Keywords:</span>
            {parsedGoal.keywords.map((k) => (
              <span key={k} className="rounded-md bg-white px-2 py-0.5 text-xs font-medium text-slate-700 shadow-sm dark:bg-slate-800 dark:text-slate-200">
                #{k}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
