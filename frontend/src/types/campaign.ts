export interface ParsedCampaignGoal {
  product: string;
  target_audience: string;
  objective: 'reach' | 'engagement' | 'balanced';
  budget_inr: number;
  keywords: string[];
  restrictions: string[];
  clarification_needed: string | null;
  extraction_provider: string;
}

export interface CreatorAllocation {
  creator_id: string;
  category: string;
  posts_allocated: number;
  simulated_cost_per_post_inr: number;
  is_cost_simulated: boolean;
  total_budget_inr: number;
  budget_share_pct: number;
  expected_views_low: number;
  expected_views_central: number;
  expected_views_high: number;
  expected_likes: number;
  expected_engagement_rate: number;
  relevance_score: number;
  audit_status: string;
  trust_multiplier: number;
  trend_multiplier: number;
  confidence_level: string;
  vs_recent_baseline_pct: number;
  risk_flags: string[];
}

export interface RejectedAlternative {
  creator_id: string;
  category: string;
  simulated_cost_per_post_inr: number;
  predicted_views_central: number;
  relevance_score: number;
  audit_status: string;
  rejection_reason: string;
}

export interface TrendTopic {
  topic: string;
  historical_activity: number;
  avg_weekly_views: number;
  growth_rate: number;
  forecast: number;
  forecast_model: string;
  backtest_mae: number | null;
  confidence: 'high' | 'medium' | 'low';
  is_campaign_matched: boolean;
  explanation: string;
}

export interface AgentDisagreement {
  creator_id: string;
  category: string;
  conflict_type: string;
  influencer_intel_signal: string;
  trend_scout_signal: string;
  campaign_auditor_signal: string;
  resolution: string;
}

export interface CreatorExplanation {
  creator_id: string;
  why_selected: string;
  why_this_budget: string;
  alternative_rejected: string;
  risks: string;
  what_could_make_prediction_wrong: string;
}

export interface CandidatePreview {
  creator_id: string;
  category: string;
  simulated_cost_inr: number;
  predicted_views_low: number;
  predicted_views_central: number;
  predicted_views_high: number;
  predicted_likes: number;
  relevance_score: number;
  audit_status: string;
  confidence_level: string;
  vs_recent_baseline_pct: number;
}

export interface CampaignPlanResponse {
  campaign_id: string;
  version: number;
  approval_status: 'draft' | 'approved';
  parsed_goal: ParsedCampaignGoal;
  budget_inr: number;
  objective: 'reach' | 'engagement' | 'balanced';
  max_posts_per_creator: number;
  excluded_creators: string[];
  executive_summary: string;
  recommendation: {
    status: string;
    budget_inr: number;
    total_spent_inr: number;
    unused_budget_inr: number;
    budget_utilization_pct: number;
    expected_views_low: number;
    expected_views_central: number;
    expected_views_high: number;
    expected_likes: number;
    allocations: CreatorAllocation[];
    rejected_alternatives: RejectedAlternative[];
  };
  baseline_comparison: {
    strategy: string;
    total_spent_inr: number;
    num_creators: number;
    expected_views_central: number;
    expected_likes: number;
    vs_spend_it_right: {
      views_lift_pct: number;
      likes_lift_pct: number;
    };
  };
  explanations: Record<string, CreatorExplanation>;
  intelligence: {
    trend_scout: TrendTopic[];
    agent_disagreements: AgentDisagreement[];
    candidates_evaluated: number;
    flagged_creators_count: number;
    top_candidates_preview: CandidatePreview[];
  };
  execution_trace: string[];
  pricing_disclaimer: string;
  feedback_result?: {
    parsed_action: string;
    plan_updated: boolean;
    ml_retrained: boolean;
    assistant_reply: string;
  };
}

export interface HealthResponse {
  status: string;
  database_mode: string;
  ml_model_loaded: boolean;
  creators_loaded: number;
  llm_provider: {
    active_provider: string;
    active_model: string;
  };
}
