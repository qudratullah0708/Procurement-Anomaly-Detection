import { useEffect, useState } from 'react'
import './App.css'
import UploadView from './views/UploadView'
import DetectView from './views/DetectView'
import { getHealth } from './api'

function App() {
  const [tab, setTab] = useState('upload')
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState('')

  useEffect(() => {
    getHealth().then(setHealth).catch((e) => setHealthError(e.message))
  }, [])

  return (
    <div>
      <h1>Procurement Anomaly Detection</h1>
      <div style={{ marginBottom: 12 }}>
        <button onClick={() => setTab('upload')} disabled={tab === 'upload'}>Upload CSV</button>
        <button onClick={() => setTab('detect')} disabled={tab === 'detect'} style={{ marginLeft: 8 }}>JSON Detect</button>
      </div>

      <div style={{ marginBottom: 12, color: health?.status === 'ok' ? '#4caf50' : 'salmon' }}>
        {health ? `Backend: ${health.status}` : healthError ? `Backend error: ${healthError}` : 'Checking backend…'}
      </div>

      {tab === 'upload' ? <UploadView /> : <DetectView />}
    </div>
  )
}

export default App
