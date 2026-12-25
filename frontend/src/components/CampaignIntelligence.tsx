import React from 'react';
import { TrendingUp, Cpu, ShieldAlert, Scale } from 'lucide-react';
import type { CampaignPlanResponse } from '../types/campaign';
import { formatCompact } from '../utils/format';

interface Props {
  plan: CampaignPlanResponse;
}

export const CampaignIntelligence: React.FC<Props> = ({ plan }) => {
  const { intelligence } = plan;

  return (
    <div className="space-y-6">
      {/* Agent Disagreement Reconciliation */}
      <div className="rounded-2xl border border-amber-200 bg-amber-50/40 p-5 dark:border-amber-900/50 dark:bg-amber-950/20">
        <div className="flex items-center gap-2 text-sm font-semibold text-amber-900 dark:text-amber-200">
          <Scale className="h-4 w-4" /> Agent Disagreements & Decision Reconciliation ({intelligence.agent_disagreements.length})
        </div>
        <p className="mt-1 text-xs text-amber-800/80 dark:text-amber-300/80">
          When Trend Scout, Influencer Intel, and Campaign Auditor disagree on a creator, the LangGraph reconciliation node resolves the conflict transparently before OR-Tools allocates budget.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
          {intelligence.agent_disagreements.slice(0, 6).map((d) => (
            <div
              key={`${d.creator_id}-${d.conflict_type}`}
              className="rounded-xl border border-amber-200/80 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold text-slate-900 dark:text-white">
                  {d.creator_id} · <span className="font-normal text-slate-500">{d.category}</span>
                </span>
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-900/60 dark:text-amber-200">
                  {d.conflict_type}
                </span>
              </div>
              <ul className="mt-2.5 space-y-1 text-xs text-slate-600 dark:text-slate-300">
                <li><strong>Influencer Intel:</strong> {d.influencer_intel_signal}</li>
                <li><strong>Trend Scout:</strong> {d.trend_scout_signal}</li>
                <li><strong>Campaign Auditor:</strong> {d.campaign_auditor_signal}</li>
              </ul>
              <div className="mt-2.5 rounded-lg bg-slate-50 p-2 text-xs font-medium text-indigo-700 dark:bg-slate-800 dark:text-indigo-300">
                <strong>Resolution:</strong> {d.resolution}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Three Specialist Agent Cards */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Trend Scout */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <TrendingUp className="h-4 w-4 text-indigo-600" /> 1. Trend Scout (Data-Derived Time-Series Forecasts)
          </div>
          <div className="mt-4 space-y-3">
            {intelligence.trend_scout.slice(0, 7).map((t) => (
              <div
                key={t.topic}
                className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold capitalize text-slate-900 dark:text-white">
                    {t.topic}
                    {t.is_campaign_matched && (
                      <span className="ml-2 rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700">
                        Campaign Match
                      </span>
                    )}
                  </span>
                  <span
                    className={`text-xs font-bold ${
                      t.growth_rate >= 0 ? 'text-emerald-600' : 'text-rose-600'
                    }`}
                  >
                    {t.growth_rate >= 0 ? '+' : ''}
                    {t.growth_rate}%
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">{t.explanation}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Influencer Intel + Campaign Auditor Preview */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
              <Cpu className="h-4 w-4 text-emerald-600" /> 2 & 3. Influencer Intel + Campaign Auditor
            </div>
            <span className="inline-flex items-center gap-1 text-xs text-slate-500">
              <ShieldAlert className="h-3.5 w-3.5 text-amber-500" />
              {intelligence.flagged_creators_count}/{intelligence.candidates_evaluated} flagged for review
            </span>
          </div>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 text-slate-500 dark:border-slate-800">
                <tr>
                  <th className="py-2">Creator</th>
                  <th className="py-2">Pred. Views (80% CI)</th>
                  <th className="py-2">vs. Recent</th>
                  <th className="py-2">Relevance</th>
                  <th className="py-2">Audit</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {intelligence.top_candidates_preview.slice(0, 10).map((c) => (
                  <tr key={c.creator_id}>
                    <td className="py-2 font-semibold text-slate-900 dark:text-white">
                      {c.creator_id}
                      <div className="text-[11px] font-normal text-slate-500">{c.category}</div>
                    </td>
                    <td className="py-2">
                      <span className="font-semibold">{formatCompact(c.predicted_views_central)}</span>
                      <div className="text-[11px] text-slate-500">
                        {formatCompact(c.predicted_views_low)}–{formatCompact(c.predicted_views_high)}
                      </div>
                    </td>
                    <td
                      className={`py-2 font-semibold ${
                        c.vs_recent_baseline_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'
                      }`}
                    >
                      {c.vs_recent_baseline_pct >= 0 ? '+' : ''}
                      {c.vs_recent_baseline_pct}%
                    </td>
                    <td className="py-2">{Math.round(c.relevance_score * 100)}%</td>
                    <td className="py-2">{c.audit_status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
