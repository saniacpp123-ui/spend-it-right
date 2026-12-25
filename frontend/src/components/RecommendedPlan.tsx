import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from 'recharts';
import { CheckCircle2, ShieldCheck, AlertTriangle, TrendingUp, Award, Info } from 'lucide-react';
import type { CampaignPlanResponse } from '../types/campaign';
import { formatCompact, formatINR, formatINRShort } from '../utils/format';

interface Props {
  plan: CampaignPlanResponse;
  onSelectCreator: (creatorId: string) => void;
  onApprove: () => void;
  loading: boolean;
}

export const RecommendedPlan: React.FC<Props> = ({
  plan,
  onSelectCreator,
  onApprove,
  loading,
}) => {
  const { recommendation: rec, baseline_comparison: base } = plan;

  const chartData = rec.allocations.map((a) => ({
    creator: a.creator_id,
    budgetLakhs: Number((a.total_budget_inr / 100_000).toFixed(2)),
    expectedViewsK: Math.round(a.expected_views_central / 1_000),
  }));

  return (
    <div className="space-y-6">
      {/* Executive Banner */}
      <div className="rounded-2xl border border-indigo-200 bg-gradient-to-r from-indigo-600 to-violet-600 p-6 text-white shadow-md">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-100">
              <span>Unified Recommendation · Plan v{plan.version}</span>
              <span>•</span>
              <span className="rounded-full bg-white/20 px-2 py-0.5 capitalize">{plan.approval_status}</span>
            </div>
            <p className="mt-2 text-sm leading-relaxed text-indigo-50">{plan.executive_summary}</p>
          </div>
          <button
            type="button"
            disabled={loading || plan.approval_status === 'approved'}
            onClick={onApprove}
            className="inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-sm font-semibold text-indigo-700 shadow-sm transition hover:bg-indigo-50 disabled:opacity-60"
          >
            <CheckCircle2 className="h-4 w-4" />
            {plan.approval_status === 'approved' ? 'Plan Approved' : 'Approve Campaign Plan'}
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium text-slate-500">Allocated Spend</div>
          <div className="mt-1 text-2xl font-bold text-slate-900 dark:text-white">
            {formatINR(rec.total_spent_inr)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {rec.budget_utilization_pct}% of {formatINRShort(rec.budget_inr)} · Unused {formatINR(rec.unused_budget_inr)}
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium text-slate-500">Expected Views (Trained ML)</div>
          <div className="mt-1 text-2xl font-bold text-indigo-600 dark:text-indigo-400">
            {formatCompact(rec.expected_views_central)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            80% Conformal Range: {formatCompact(rec.expected_views_low)} – {formatCompact(rec.expected_views_high)}
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium text-slate-500">Expected Likes</div>
          <div className="mt-1 text-2xl font-bold text-emerald-600 dark:text-emerald-400">
            {formatCompact(rec.expected_likes)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Across {rec.allocations.reduce((s, a) => s + a.posts_allocated, 0)} sponsored posts
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1 text-xs font-medium text-slate-500">
            <Award className="h-3.5 w-3.5 text-amber-500" /> vs. Most-Followed Baseline
          </div>
          <div className="mt-1 text-2xl font-bold text-slate-900 dark:text-white">
            {base.vs_spend_it_right.views_lift_pct >= 0 ? '+' : ''}
            {base.vs_spend_it_right.views_lift_pct}% Views
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Baseline: {formatCompact(base.expected_views_central)} views ({base.num_creators} mega-creators)
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Budget Allocation by Anonymized Creator (₹ Lakhs · Simulated Rates)
          </h3>
          <div className="mt-4 h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="creator" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="budgetLakhs" name="Budget (₹ Lakhs)" fill="#4f46e5" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Predicted Views by Creator (Thousands · LightGBM Central Estimate)
          </h3>
          <div className="mt-4 h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="creator" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="expectedViewsK" name="Expected Views (K)" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Allocation Table */}
      <div className="rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-4 dark:border-slate-800">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Recommended Creator Roster ({rec.allocations.length} Anonymized Creators)
          </h3>
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-950/50 dark:text-amber-300">
            <Info className="h-3 w-3" /> All creator prices are simulated
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/50">
              <tr>
                <th className="px-4 py-3">Creator</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Posts</th>
                <th className="px-4 py-3">Budget (Sim.)</th>
                <th className="px-4 py-3">Expected Views (80% CI)</th>
                <th className="px-4 py-3">Relevance</th>
                <th className="px-4 py-3">Audit</th>
                <th className="px-4 py-3">Why?</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {rec.allocations.map((a) => (
                <tr key={a.creator_id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                  <td className="px-4 py-3 font-semibold text-slate-900 dark:text-white">
                    {a.creator_id}
                    <div className="text-xs font-normal text-slate-500">
                      {formatINR(a.simulated_cost_per_post_inr)}/post
                    </div>
                  </td>
                  <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{a.category}</td>
                  <td className="px-4 py-3 font-medium">{a.posts_allocated}</td>
                  <td className="px-4 py-3 font-semibold text-slate-900 dark:text-white">
                    {formatINR(a.total_budget_inr)}
                    <div className="text-xs font-normal text-slate-500">{a.budget_share_pct}%</div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="font-semibold text-indigo-700 dark:text-indigo-300">
                      {formatCompact(a.expected_views_central)}
                    </div>
                    <div className="text-xs text-slate-500">
                      {formatCompact(a.expected_views_low)} – {formatCompact(a.expected_views_high)}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-14 rounded-full bg-slate-200 dark:bg-slate-700">
                        <div
                          className="h-1.5 rounded-full bg-emerald-500"
                          style={{ width: `${Math.round(a.relevance_score * 100)}%` }}
                        />
                      </div>
                      <span className="text-xs font-medium">{Math.round(a.relevance_score * 100)}%</span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ${
                        a.audit_status === 'Clear'
                          ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300'
                          : 'bg-amber-50 text-amber-700 dark:bg-amber-950/50 dark:text-amber-300'
                      }`}
                    >
                      {a.audit_status === 'Clear' ? (
                        <ShieldCheck className="h-3 w-3" />
                      ) : (
                        <AlertTriangle className="h-3 w-3" />
                      )}
                      {a.audit_status}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <button
                      type="button"
                      onClick={() => onSelectCreator(a.creator_id)}
                      className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 hover:underline dark:text-indigo-400"
                    >
                      <TrendingUp className="h-3.5 w-3.5" /> Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
