import StatusCard from '../components/ui/StatusCard'

export default function DashboardPage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Dashboard</h1>
        <p className="mt-1 text-slate-600">
          Overview of the AI damage claim verification pipeline.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <StatusCard title="Pending Claims" value="—" description="Awaiting verification" />
        <StatusCard title="Verified Today" value="—" description="Successfully processed" />
        <StatusCard title="Requires Review" value="—" description="Flagged for manual review" />
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900">Getting Started</h2>
        <p className="mt-2 text-slate-600">
          This scaffold provides placeholder routes and components. Implement business logic in
          the backend services and connect via the API client in{' '}
          <code className="text-sm bg-slate-100 px-1.5 py-0.5 rounded">src/services/</code>.
        </p>
      </div>
    </div>
  )
}
