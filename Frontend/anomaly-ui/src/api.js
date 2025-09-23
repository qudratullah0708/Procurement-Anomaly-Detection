const BASE = '/api';

export async function getHealth() {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function postDetect(records, includeDebug = false) {
  const res = await fetch(`${BASE}/detect?include_debug=${includeDebug ? 'true' : 'false'}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ records }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Detect failed: ${res.status} ${text}`);
  }
  return res.json();
}

export async function postUploadCsv(file, includeDebug = false) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${BASE}/upload?include_debug=${includeDebug ? 'true' : 'false'}`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Upload failed: ${res.status} ${text}`);
  }
  return res.json();
}


