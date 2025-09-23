import React from 'react'

export default function ResultsTable({ results }) {
  if (!results || results.length === 0) return null

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            <Th>tender_id</Th>
            <Th>anomaly</Th>
            <Th>risk_score</Th>
            <Th>risk_level</Th>
            <Th>ensemble_anomaly_score</Th>
            <Th>risk_factor_count</Th>
            <Th>risk_factors</Th>
          </tr>
        </thead>
        <tbody>
          {results.map((r, idx) => (
            <tr key={idx}>
              <Td>{r.tender_id ?? 'N/A'}</Td>
              <Td>{r.anomaly ? 'Yes' : 'No'}</Td>
              <Td>{r.risk_score?.toFixed?.(2) ?? r.risk_score}</Td>
              <Td>{r.risk_level}</Td>
              <Td>{r.ensemble_anomaly_score?.toFixed?.(3) ?? r.ensemble_anomaly_score}</Td>
              <Td>{r.risk_factor_count}</Td>
              <Td>{Array.isArray(r.risk_factors) ? r.risk_factors.join(', ') : ''}</Td>
            </tr>
          ))}
        </tbody>
      </table>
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


