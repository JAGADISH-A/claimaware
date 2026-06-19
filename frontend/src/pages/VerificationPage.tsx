export default function VerificationPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Verification</h1>
        <p className="mt-1 text-slate-600">
          Monitor AI-powered damage assessment and verification results.
        </p>
      </div>

      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-12 text-center">
        <p className="text-slate-500">
          Verification results placeholder — connect to{' '}
          <code className="text-sm bg-slate-100 px-1.5 py-0.5 rounded">
            POST /api/v1/claims/verify
          </code>
        </p>
      </div>
    </div>
  )
}
