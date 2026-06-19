export default function ClaimsPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Claims</h1>
        <p className="mt-1 text-slate-600">Manage and submit damage claims for verification.</p>
      </div>

      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-12 text-center">
        <p className="text-slate-500">
          Claim submission form placeholder — connect to{' '}
          <code className="text-sm bg-slate-100 px-1.5 py-0.5 rounded">POST /api/v1/claims</code>
        </p>
      </div>
    </div>
  )
}
