/**
 * API client interface for ClaimAware backend.
 * Implement HTTP calls against the FastAPI service.
 */

export interface ApiConfig {
  baseUrl: string
}

export interface IClaimApiClient {
  healthCheck(): Promise<{ status: string; service: string; version: string }>
  // Placeholder methods — implement during hackathon
  createClaim(_payload: unknown): Promise<unknown>
  getClaim(_id: string): Promise<unknown>
  verifyClaim(_id: string): Promise<unknown>
}

export class ClaimApiClient implements IClaimApiClient {
  private config: ApiConfig

  constructor(config: ApiConfig) {
    this.config = config
  }

  async healthCheck(): Promise<{ status: string; service: string; version: string }> {
    const response = await fetch(`${this.config.baseUrl}/api/v1/health`)
    if (!response.ok) throw new Error('Health check failed')
    return response.json()
  }

  async createClaim(_payload: unknown): Promise<unknown> {
    throw new Error('Not implemented')
  }

  async getClaim(_id: string): Promise<unknown> {
    throw new Error('Not implemented')
  }

  async verifyClaim(_id: string): Promise<unknown> {
    throw new Error('Not implemented')
  }
}

export const apiClient = new ClaimApiClient({
  baseUrl: import.meta.env.VITE_API_URL || '',
})
