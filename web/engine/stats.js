// How many bytes of weights one token has to read: every layer's matrices plus the output table.
// (The embedding lookup reads only one row, and the norm weights are tiny, so they're left out.)

export function weightBytesPerToken(d, weights) {
  if (weights.manifest) return weights.manifest.bytesPerToken; // worked out by tools/export_quant.py
  const perLayer = (d.NQ + 2 * d.KVW) * d.H + d.H * d.NQ + 2 * d.I * d.H + d.H * d.I;
  return (d.L * perLayer + d.V * d.H) * 2;
}
