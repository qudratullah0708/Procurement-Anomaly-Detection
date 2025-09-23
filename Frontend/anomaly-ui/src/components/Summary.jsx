import React from 'react'

export default function Summary({ data }) {
  if (!data) return null
  const dist = data.risk_distribution || {}

  return (
    <div style={{ textAlign: 'left', marginTop: 16 }}>
      <h3>Summary</h3>
      <ul>
        <li><strong>Total records:</strong> {data.total_records}</li>
        <li><strong>Anomalies:</strong> {data.anomaly_count} ({data.anomaly_percentage?.toFixed?.(2)}%)</li>
        <li><strong>Average risk score:</strong> {data.avg_risk_score?.toFixed?.(2)}</li>
        <li><strong>Max risk score:</strong> {data.max_risk_score?.toFixed?.(2)}</li>
      </ul>

      {dist && (
        <div>
          <h4>Risk distribution</h4>
          <ul>
            <li>Low: {dist.Low ?? 0}</li>
            <li>Medium: {dist.Medium ?? 0}</li>
            <li>High: {dist.High ?? 0}</li>
            <li>Very High: {dist['Very High'] ?? 0}</li>
          </ul>
        </div>
      )}

      {Array.isArray(data.high_risk_records) && data.high_risk_records.length > 0 && (
        <div>
          <h4>Top high-risk records</h4>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr>
                  <Th>tender_id</Th>
                  <Th>risk_score</Th>
                  <Th>risk_level</Th>
                  <Th>ensemble_anomaly_score</Th>
                  <Th>models_agreement</Th>
                  <Th>risk_factors</Th>
                </tr>
              </thead>
              <tbody>
                {data.high_risk_records.map((r, idx) => (
                  <tr key={idx}>
                    <Td>{r.tender_id}</Td>
                    <Td>{r.risk_score?.toFixed?.(2) ?? r.risk_score}</Td>
                    <Td>{r.risk_level}</Td>
                    <Td>{r.ensemble_anomaly_score?.toFixed?.(3) ?? r.ensemble_anomaly_score}</Td>
                    <Td>{r.models_agreement}</Td>
                    <Td>{Array.isArray(r.risk_factors) ? r.risk_factors.join(', ') : ''}</Td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

function Th({ children }) {
  return (
    <th style={{ textAlign: 'left', borderBottom: '1px solid #444', padding: '8px' }}>{children}</th>
  )
}

function Td({ children }) {
  return <td style={{ borderBottom: '1px solid #333', padding: '8px' }}>{children}</td>
}


