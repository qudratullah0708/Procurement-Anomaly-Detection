import React, { useState } from 'react'
import { postDetect } from '../api'
import ResultsTable from '../components/ResultsTable'

const exampleRecords = [
  {
    tender_id: 'EX-1',
    tender_proceduretype: 'OPEN',
    tender_recordedbidscount: 3,
    tender_estimatedprice: 100000,
    tender_finalprice: 110000,
  },
]

export default function DetectView() {
  const [jsonText, setJsonText] = useState(JSON.stringify(exampleRecords, null, 2))
  const [includeDebug, setIncludeDebug] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [results, setResults] = useState([])

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    setResults([])
    let records
    try {
      records = JSON.parse(jsonText)
      if (!Array.isArray(records)) throw new Error('JSON must be an array of records')
    } catch (err) {
      setError(`Invalid JSON: ${err.message}`)
      return
    }
    setLoading(true)
    try {
      const res = await postDetect(records, includeDebug)
      setResults(res)
    } catch (err) {
      setError(err.message || 'Detect failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ textAlign: 'left' }}>
      <h2>JSON Detect</h2>
      <form onSubmit={handleSubmit}>
        <div>
          <textarea
            value={jsonText}
            onChange={(e) => setJsonText(e.target.value)}
            rows={12}
            style={{ width: '100%', fontFamily: 'monospace' }}
          />
        </div>
        <label>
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

      <ResultsTable results={results} />
    </div>
  )
}


