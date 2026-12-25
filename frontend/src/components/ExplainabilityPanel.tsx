import React from 'react';
import { HelpCircle, ShieldAlert, XCircle } from 'lucide-react';
import type { CampaignPlanResponse } from '../types/campaign';
import { formatCompact, formatINR } from '../utils/format';

interface Props {
  plan: CampaignPlanResponse;
  selectedCreatorId: string | null;
  onSelectCreator: (creatorId: string) => void;
}

export const ExplainabilityPanel: React.FC<Props> = ({
  plan,
  selectedCreatorId,
  onSelectCreator,
}) => {
  const allocations = plan.recommendation.allocations;
  const activeId =
    (selectedCreatorId && plan.explanations[selectedCreatorId] ? selectedCreatorId : null) ||
    allocations[0]?.creator_id ||
    null;
  const exp = activeId ? plan.explanations[activeId] : null;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <HelpCircle className="h-4 w-4 text-indigo-600" /> Decision Explainability — 5 Questions per Creator
          </div>
          <div className="flex flex-wrap gap-2">
            {allocations.map((a) => (
              <button
                key={a.creator_id}
                type="button"
                onClick={() => onSelectCreator(a.creator_id)}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                  activeId === a.creator_id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                }`}
              >
                {a.creator_id} ({a.category})
              </button>
            ))}
          </div>
        </div>

        {exp ? (
          <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-100 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-800/40">
              <div className="text-xs font-bold uppercase text-indigo-600 dark:text-indigo-400">
                1. Why was {exp.creator_id} selected?
              </div>
              <p className="mt-1.5 text-sm text-slate-700 dark:text-slate-200">{exp.why_selected}</p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-800/40">
              <div className="text-xs font-bold uppercase text-indigo-600 dark:text-indigo-400">
                2. Why this budget?
              </div>
              <p className="mt-1.5 text-sm text-slate-700 dark:text-slate-200">{exp.why_this_budget}</p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-800/40">
              <div className="text-xs font-bold uppercase text-slate-600 dark:text-slate-400">
                3. What alternative was rejected?
              </div>
              <p className="mt-1.5 text-sm text-slate-700 dark:text-slate-200">{exp.alternative_rejected}</p>
            </div>
            <div className="rounded-xl border border-amber-200/70 bg-amber-50/40 p-4 dark:border-amber-900/40 dark:bg-amber-950/20">
              <div className="flex items-center gap-1 text-xs font-bold uppercase text-amber-800 dark:text-amber-300">
                <ShieldAlert className="h-3.5 w-3.5" /> 4. What risks exist?
              </div>
              <p className="mt-1.5 text-sm text-slate-700 dark:text-slate-200">{exp.risks}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 md:col-span-2 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs font-bold uppercase text-rose-600 dark:text-rose-400">
                5. What could make this prediction wrong?
              </div>
              <p className="mt-1.5 text-sm text-slate-700 dark:text-slate-200">
                {exp.what_could_make_prediction_wrong}
              </p>
            </div>
          </div>
        ) : (
          <p className="mt-4 text-sm text-slate-500">No creator allocations available to explain.</p>
        )}
      </div>

      {/* Rejected Alternatives */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <XCircle className="h-4 w-4 text-rose-500" /> Notable Rejected Alternatives (Trade-Offs)
        </div>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-100 text-slate-500 dark:border-slate-800">
              <tr>
                <th className="py-2">Creator</th>
                <th className="py-2">Category</th>
                <th className="py-2">Sim. Rate</th>
                <th className="py-2">Pred. Views</th>
                <th className="py-2">Why Not Selected</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {plan.recommendation.rejected_alternatives.map((r) => (
                <tr key={r.creator_id}>
                  <td className="py-2 font-semibold text-slate-900 dark:text-white">{r.creator_id}</td>
                  <td className="py-2">{r.category}</td>
                  <td className="py-2">{formatINR(r.simulated_cost_per_post_inr)}</td>
                  <td className="py-2">{formatCompact(r.predicted_views_central)}</td>
                  <td className="py-2 text-slate-600 dark:text-slate-300">{r.rejection_reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
