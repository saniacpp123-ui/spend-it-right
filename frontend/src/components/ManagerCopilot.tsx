import React, { useState } from 'react';
import { MessageSquare, Send, Loader2, RefreshCw } from 'lucide-react';
import type { CampaignPlanResponse } from '../types/campaign';

export interface CopilotMessage {
  role: 'manager' | 'copilot';
  text: string;
}

interface Props {
  plan: CampaignPlanResponse;
  messages: CopilotMessage[];
  loading: boolean;
  onSendFeedback: (text: string) => void;
}

export const ManagerCopilot: React.FC<Props> = ({
  plan,
  messages,
  loading,
  onSendFeedback,
}) => {
  const [input, setInput] = useState('');
  const firstCreator = plan.recommendation.allocations[0]?.creator_id || 'CR-001';
  const firstRejected = plan.recommendation.rejected_alternatives[0]?.creator_id || 'CR-043';

  const quickActions = [
    'Reduce budget to ₹6 lakh',
    'Reduce budget to ₹8 lakh',
    'Prioritize engagement',
    `Exclude ${firstCreator}`,
    `Why not ${firstRejected}?`,
  ];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || loading) return;
    onSendFeedback(input.trim());
    setInput('');
  };

  return (
    <div className="flex h-full flex-col rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="border-b border-slate-100 p-4 dark:border-slate-800">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <MessageSquare className="h-4 w-4 text-indigo-600" /> Interactive Manager Copilot
          </div>
          <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            <RefreshCw className="h-3 w-3" /> v{plan.version}
          </span>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Challenge any decision, cut budget, change objective, or exclude a creator. Replans via OR-Tools without retraining ML.
        </p>
      </div>

      {/* Quick Actions */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-100 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/30">
        {quickActions.map((cmd) => (
          <button
            key={cmd}
            type="button"
            disabled={loading}
            onClick={() => onSendFeedback(cmd)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            {cmd}
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4" style={{ maxHeight: '360px' }}>
        {messages.length === 0 ? (
          <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-500 dark:bg-slate-800/50">
            Try clicking <strong>“Reduce budget to ₹6 lakh”</strong> or ask <strong>“Why not {firstRejected}?”</strong> to see live conditional LangGraph replanning.
          </div>
        ) : (
          messages.map((m, idx) => (
            <div
              key={idx}
              className={`rounded-xl p-3 text-xs leading-relaxed ${
                m.role === 'manager'
                  ? 'ml-6 bg-indigo-600 text-white'
                  : 'mr-4 border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
              }`}
            >
              <div className="mb-0.5 text-[10px] font-bold uppercase opacity-75">
                {m.role === 'manager' ? 'Brand Manager' : 'Spend It Right Copilot'}
              </div>
              {m.text}
            </div>
          ))
        )}
      </div>

      {/* Input */}
      <form onSubmit={handleSubmit} className="border-t border-slate-100 p-3 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="e.g., Cut budget to ₹6,00,000 or Exclude CR-014"
            className="flex-1 rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-white"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            aria-label="Send feedback"
            className="inline-flex items-center justify-center rounded-xl bg-indigo-600 p-2 text-white transition hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          </button>
        </div>
      </form>
    </div>
  );
};
