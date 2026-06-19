export type ClaimStatus = 'pending' | 'processing' | 'verified' | 'rejected' | 'requires_review'

export interface Claim {
  id: string
  policyNumber: string
  claimantName: string
  status: ClaimStatus
  imagePaths: string[]
  createdAt: string
  updatedAt: string
}

export interface VerificationResult {
  isValid: boolean
  confidence: number
  flags: string[]
}

export interface ClaimCreateRequest {
  policyNumber: string
  claimantName: string
}
