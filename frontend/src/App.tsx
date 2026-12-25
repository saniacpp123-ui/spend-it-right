import React, { useEffect, useState } from 'react';
import {
  Sparkles,
  LayoutDashboard,
  BrainCircuit,
  HelpCircle,
  Moon,
  Sun,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react';
import {
  createCampaignPlan,
  fetchHealth,
  parseCampaignBrief,
  replanCampaign,
  sendManagerFeedback,
} from './api/client';
import type {
  CampaignPlanResponse,
  HealthResponse,
  ParsedCampaignGoal,
} from './types/campaign';
import { CampaignWorkspace } from './components/CampaignWorkspace';
import { RecommendedPlan } from './components/RecommendedPlan';
import { CampaignIntelligence } from './components/CampaignIntelligence';
import { ExplainabilityPanel } from './components/ExplainabilityPanel';
import { ManagerCopilot, type CopilotMessage } from './components/ManagerCopilot';

type Tab = 'workspace' | 'plan' | 'intelligence' | 'explainability';

export function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [activeTab, setActiveTab] = useState<Tab>('workspace');
  const [brief, setBrief] = useState(
    'We are launching an organic skincare product for college students. We have ₹10 lakh. Prioritize engagement and reach.'
  );
  const [parsedGoal, setParsedGoal] = useState<ParsedCampaignGoal | null>(null);
  const [plan, setPlan] = useState<CampaignPlanResponse | null>(null);
  const [selectedCreatorId, setSelectedCreatorId] = useState<string | null>(null);
  const [messages, setMessages] = useState<CopilotMessage[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const handleParse = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await parseCampaignBrief(brief);
      setParsedGoal(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to parse campaign brief.');
    } finally {
      setLoading(false);
    }
  };

  const handleGeneratePlan = async (overrides?: {
    budget_inr?: number;
    objective?: 'reach' | 'engagement' | 'balanced';
  }) => {
    setError(null);
    setLoading(true);
    try {
      const res = await createCampaignPlan({
        brief,
        budget_inr: overrides?.budget_inr,
        objective: overrides?.objective,
      });
      setPlan(res);
      setParsedGoal(res.parsed_goal);
      setMessages([]);
      setSelectedCreatorId(res.recommendation.allocations[0]?.creator_id || null);
      setActiveTab('plan');
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to generate campaign plan.');
    } finally {
      setLoading(false);
    }
  };

  const handleFeedback = async (text: string) => {
    if (!plan) return;
    setError(null);
    setLoading(true);
    setMessages((prev) => [...prev, { role: 'manager', text }]);
    try {
      const updated = await sendManagerFeedback(plan.campaign_id, text);
      setPlan(updated);
      setMessages((prev) => [
        ...prev,
        {
          role: 'copilot',
          text: updated.feedback_result?.assistant_reply || 'Plan updated successfully.',
        },
      ]);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to apply manager feedback.';
      setError(msg);
      setMessages((prev) => [...prev, { role: 'copilot', text: `Error: ${msg}` }]);
    } finally {
      setLoading(false);
    }
  };

  const handleApprove = async () => {
    if (!plan) return;
    setError(null);
    setLoading(true);
    try {
      const updated = await replanCampaign(plan.campaign_id, { approve: true });
      setPlan(updated);
      setMessages((prev) => [
        ...prev,
        { role: 'copilot', text: `Campaign plan v${updated.version} approved and persisted.` },
      ]);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to approve campaign plan.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <div className="text-base font-bold tracking-tight">Spend It Right</div>
              <div className="text-[11px] text-slate-500">
                AI-Native Creator Campaign Co-Pilot · EnCode 2027 × Live2.ai
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {health && (
              <span className="hidden items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 sm:inline-flex dark:bg-emerald-950/60 dark:text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                ML Ready · {health.creators_loaded} Creators
              </span>
            )}
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Toggle dark mode"
              className="rounded-xl border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 sm:px-6">
          {[
            { id: 'workspace' as Tab, label: '1. Campaign Workspace', icon: Sparkles, disabled: false },
            { id: 'plan' as Tab, label: '2. Recommended Plan', icon: LayoutDashboard, disabled: !plan },
            { id: 'intelligence' as Tab, label: '3. Agent Intelligence', icon: BrainCircuit, disabled: !plan },
            { id: 'explainability' as Tab, label: '4. Explainability', icon: HelpCircle, disabled: !plan },
          ].map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                disabled={t.disabled}
                onClick={() => setActiveTab(t.id)}
                className={`inline-flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-semibold transition ${
                  activeTab === t.id
                    ? 'border-indigo-600 text-indigo-600 dark:border-indigo-400 dark:text-indigo-400'
                    : 'border-transparent text-slate-500 hover:text-slate-800 disabled:opacity-40 dark:text-slate-400'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {error && (
          <div
            role="alert"
            className="mb-5 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200"
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <div className={plan && activeTab !== 'workspace' ? 'grid grid-cols-1 gap-6 xl:grid-cols-12' : ''}>
          <div className={plan && activeTab !== 'workspace' ? 'xl:col-span-8' : ''}>
            {activeTab === 'workspace' && (
              <CampaignWorkspace
                brief={brief}
                setBrief={setBrief}
                parsedGoal={parsedGoal}
                loading={loading}
                onParse={handleParse}
                onGeneratePlan={handleGeneratePlan}
              />
            )}

            {activeTab === 'plan' && plan && (
              <RecommendedPlan
                plan={plan}
                loading={loading}
                onApprove={handleApprove}
                onSelectCreator={(cid) => {
                  setSelectedCreatorId(cid);
                  setActiveTab('explainability');
                }}
              />
            )}

            {activeTab === 'intelligence' && plan && <CampaignIntelligence plan={plan} />}

            {activeTab === 'explainability' && plan && (
              <ExplainabilityPanel
                plan={plan}
                selectedCreatorId={selectedCreatorId}
                onSelectCreator={setSelectedCreatorId}
              />
            )}
          </div>

          {plan && activeTab !== 'workspace' && (
            <div className="xl:col-span-4">
              <ManagerCopilot
                plan={plan}
                messages={messages}
                loading={loading}
                onSendFeedback={handleFeedback}
              />
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
