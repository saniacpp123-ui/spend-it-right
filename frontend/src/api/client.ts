import axios from 'axios';
import type {
  CampaignPlanResponse,
  HealthResponse,
  ParsedCampaignGoal,
} from '../types/campaign';

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') ||
  'http://localhost:8000';

export const apiClient = axios.create({
  baseURL: `${API_BASE_URL}/api/v1`,
  timeout: 90000,
  headers: { 'Content-Type': 'application/json' },
});

export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>('/health');
  return data;
}

export async function parseCampaignBrief(brief: string): Promise<ParsedCampaignGoal> {
  const { data } = await apiClient.post<ParsedCampaignGoal>('/campaigns/parse', { brief });
  return data;
}

export async function createCampaignPlan(payload: {
  brief: string;
  budget_inr?: number;
  objective?: 'reach' | 'engagement' | 'balanced';
  max_posts_per_creator?: number;
}): Promise<CampaignPlanResponse> {
  const { data } = await apiClient.post<CampaignPlanResponse>('/campaigns/plan', payload);
  return data;
}

export async function replanCampaign(
  campaignId: string,
  payload: {
    budget_inr?: number;
    objective?: 'reach' | 'engagement' | 'balanced';
    excluded_creators?: string[];
    approve?: boolean;
  }
): Promise<CampaignPlanResponse> {
  const { data } = await apiClient.post<CampaignPlanResponse>(
    `/campaigns/${campaignId}/replan`,
    payload
  );
  return data;
}

export async function sendManagerFeedback(
  campaignId: string,
  feedback: string
): Promise<CampaignPlanResponse> {
  const { data } = await apiClient.post<CampaignPlanResponse>(
    `/campaigns/${campaignId}/feedback`,
    { feedback }
  );
  return data;
}

export async function fetchModelMetrics(): Promise<Record<string, unknown>> {
  const { data } = await apiClient.get<Record<string, unknown>>('/models/metrics');
  return data;
}
