import React, { useState } from 'react'
import { postUploadCsv } from '../api'
import Summary from '../components/Summary'

export default function UploadView() {
  const [file, setFile] = useState(null)
  const [includeDebug, setIncludeDebug] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [summary, setSummary] = useState(null)

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    setSummary(null)
    if (!file) {
      setError('Please select a CSV file')
      return
    }
    setLoading(true)
    try {
      const res = await postUploadCsv(file, includeDebug)
      setSummary(res)
    } catch (err) {
      setError(err.message || 'Upload failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ textAlign: 'left' }}>
      <h2>Upload CSV</h2>
      <form onSubmit={handleSubmit}>
        <input
          type="file"
          accept=".csv"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <label style={{ marginLeft: 12 }}>
          <input
            type="checkbox"
            checked={includeDebug}
            onChange={(e) => setIncludeDebug(e.target.checked)}
          />
          Include debug
        </label>
        <button type="submit" disabled={loading} style={{ marginLeft: 12 }}>
          {loading ? 'Processing…' : 'Analyze'}
        </button>
      </form>

      {error && <p style={{ color: 'salmon' }}>{error}</p>}

      <Summary data={summary} />
    </div>
  )
}


