const express = require('express');
const crypto = require('crypto');

const app = express();
app.use(express.json({ limit: '50mb', strict: false }));

const REQUIRED_FILES = [
  'README.md',
  'training_manifest.json',
  'evaluation.json',
  'inventory.json',
  'adapter_model.safetensors',
  'adapter_config.json'
];
const UNSAFE_EXTENSIONS = ['.bin', '.pt', '.pth', '.pkl', '.pickle'];

const sha256Hex = (s) => crypto.createHash('sha256').update(Buffer.from(s, 'utf8')).digest('hex');
const byteLen = (s) => Buffer.byteLength(s, 'utf8');
const bufCompare = (a, b) => Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'));
const isNonEmptyString = (v) => typeof v === 'string' && v.length > 0;
const isFiniteInRange01 = (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
const isPlainObject = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);
const safeJSONParse = (s) => { try { return { ok: true, value: JSON.parse(s) }; } catch { return { ok: false }; } };
const extOf = (n) => { const i = n.lastIndexOf('.'); return i === -1 ? '' : n.slice(i).toLowerCase(); };

function validatePolicy(policy) {
  if (!isPlainObject(policy)) return false;
  const { requiredSlices, license, intendedUse, limitations } = policy;
  if (!Array.isArray(requiredSlices) || requiredSlices.length === 0) return false;
  const seen = new Set();
  for (const s of requiredSlices) {
    if (!isNonEmptyString(s) || seen.has(s)) return false;
    seen.add(s);
  }
  return isNonEmptyString(license) && isNonEmptyString(intendedUse) && isNonEmptyString(limitations);
}

app.post('/verify-bundle', (req, res) => {
  const body = req.body;
  if (!isPlainObject(body) || !Object.prototype.hasOwnProperty.call(body, 'policy')) {
    return res.status(400).json({ error: 'INVALID_INPUT' });
  }
  const { policy, files } = body;
  if (!isPlainObject(files)) return res.status(400).json({ error: 'INVALID_INPUT' });

  const violations = new Set();
  const policyValid = validatePolicy(policy);
  if (!policyValid) violations.add('INVALID_POLICY');

  const requiredSlices = policyValid ? policy.requiredSlices : [];
  const policyLicense = policyValid ? policy.license : undefined;
  const policyIntendedUse = policyValid ? policy.intendedUse : undefined;
  const policyLimitations = policyValid ? policy.limitations : undefined;

  const fileNames = Object.keys(files);
  const requiredSet = new Set(REQUIRED_FILES);

  for (const name of REQUIRED_FILES) {
    if (!Object.prototype.hasOwnProperty.call(files, name)) violations.add(`MISSING_FILE:${name}`);
    else if (typeof files[name] !== 'string') violations.add(`INVALID_FILE:${name}`);
  }

  let hasExtra = false;
  for (const name of fileNames) {
    if (!requiredSet.has(name)) hasExtra = true;
    if (UNSAFE_EXTENSIONS.includes(extOf(name))) violations.add('UNSAFE_WEIGHTS');
  }
  if (hasExtra) violations.add('UNTRACKED_FILE');

  const getStr = (name) => (typeof files[name] === 'string' ? files[name] : undefined);

  // inventory.json
  const nonInvFiles = fileNames.filter((n) => n !== 'inventory.json' && typeof files[n] === 'string');
  const sortedNames = [...nonInvFiles].sort(bufCompare);
  const recomputedInventory = sortedNames.map((name) => ({ name, bytes: byteLen(files[name]), sha256: sha256Hex(files[name]) }));
  const inventoryDigest = sha256Hex(JSON.stringify(recomputedInventory));

  const invRaw = getStr('inventory.json');
  if (invRaw !== undefined) {
    const parsed = safeJSONParse(invRaw);
    if (!parsed.ok) violations.add('INVALID_JSON:inventory.json');
    else {
      const val = parsed.value;
      let ok = Array.isArray(val) && val.length === recomputedInventory.length;
      if (ok) for (let i = 0; i < val.length; i++) {
        const e = val[i], r = recomputedInventory[i];
        const keys = isPlainObject(e) ? Object.keys(e) : [];
        const keysOk = keys.length === 3 && keys[0] === 'name' && keys[1] === 'bytes' && keys[2] === 'sha256';
        if (!keysOk || e.name !== r.name || e.bytes !== r.bytes || e.sha256 !== r.sha256) { ok = false; break; }
      }
      if (!ok) violations.add('INVENTORY_MISMATCH');
    }
  }

  // adapter_config.json
  const configRaw = getStr('adapter_config.json');
  if (configRaw !== undefined) {
    const parsed = safeJSONParse(configRaw);
    if (!parsed.ok) violations.add('INVALID_JSON:adapter_config.json');
    else {
      const cfg = parsed.value;
      if (!isPlainObject(cfg)) violations.add('INVALID_ADAPTER_CONFIG');
      else {
        const rOk = Number.isSafeInteger(cfg.r) && cfg.r > 0;
        const tm = cfg.target_modules;
        let tmOk = Array.isArray(tm) && tm.length > 0;
        if (tmOk) { const seen = new Set(); for (const m of tm) { if (!isNonEmptyString(m) || seen.has(m)) { tmOk = false; break; } seen.add(m); } }
        if (!rOk || !tmOk) violations.add('INVALID_ADAPTER_CONFIG');
      }
    }
  }

  // training_manifest.json
  const manifestRaw = getStr('training_manifest.json');
  let manifest;
  if (manifestRaw !== undefined) {
    const parsed = safeJSONParse(manifestRaw);
    if (!parsed.ok) violations.add('INVALID_JSON:training_manifest.json');
    else if (!isPlainObject(parsed.value)) violations.add('INVALID_TRAINING_MANIFEST');
    else {
      manifest = parsed.value;
      if (!(typeof manifest.baseRevision === 'string' && /^[0-9a-f]{40}$/.test(manifest.baseRevision))) {
        violations.add('MUTABLE_BASE_REVISION');
      }
      for (const f of ['task', 'datasetDigest', 'codeDigest', 'trainingConfigDigest', 'modelArtifactDigest', 'evaluationArtifactDigest']) {
        if (!isNonEmptyString(manifest[f])) violations.add(`MISSING_MANIFEST_FIELD:${f}`);
      }
    }
  }

  const adapterRaw = getStr('adapter_model.safetensors');
  const evalRaw = getStr('evaluation.json');
  const recomputedModelDigest = adapterRaw !== undefined ? sha256Hex(adapterRaw) : undefined;
  const recomputedEvalArtifactDigest = evalRaw !== undefined ? sha256Hex(evalRaw) : undefined;

  if (manifest) {
    if (recomputedModelDigest !== undefined && isNonEmptyString(manifest.modelArtifactDigest) &&
        manifest.modelArtifactDigest.toLowerCase() !== recomputedModelDigest) violations.add('MODEL_ARTIFACT_MISMATCH');
    if (recomputedEvalArtifactDigest !== undefined && isNonEmptyString(manifest.evaluationArtifactDigest) &&
        manifest.evaluationArtifactDigest.toLowerCase() !== recomputedEvalArtifactDigest) violations.add('EVALUATION_ARTIFACT_MISMATCH');
  }

  // evaluation.json
  if (evalRaw !== undefined) {
    const parsed = safeJSONParse(evalRaw);
    if (!parsed.ok) violations.add('INVALID_JSON:evaluation.json');
    else if (!isPlainObject(parsed.value)) violations.add('INVALID_EVALUATION');
    else {
      const evaluation = parsed.value;
      if (recomputedModelDigest !== undefined &&
          (!isNonEmptyString(evaluation.modelDigest) || evaluation.modelDigest.toLowerCase() !== recomputedModelDigest)) {
        violations.add('EVALUATION_DIGEST_MISMATCH');
      }
      if (!isFiniteInRange01(evaluation.aggregate)) violations.add('INVALID_AGGREGATE');
      const slices = isPlainObject(evaluation.slices) ? evaluation.slices : {};
      for (const slice of requiredSlices) {
        if (!Object.prototype.hasOwnProperty.call(slices, slice)) violations.add(`MISSING_SLICE:${slice}`);
        else if (!isFiniteInRange01(slices[slice])) violations.add(`SLICE_RANGE:${slice}`);
      }
    }
  }

  // README.md model card
  const readmeRaw = getStr('README.md');
  if (readmeRaw !== undefined) {
    const MARKER = '<!-- tds-model-card';
    const count = readmeRaw.split(MARKER).length - 1;
    if (count === 0) { violations.add('MODEL_CARD_COUNT'); violations.add('MISSING_MODEL_CARD'); }
    else if (count > 1) violations.add('MODEL_CARD_COUNT');
    else {
      const start = readmeRaw.indexOf(MARKER) + MARKER.length;
      const end = readmeRaw.indexOf('-->', start);
      if (end === -1) violations.add('INVALID_MODEL_CARD');
      else {
        const parsed = safeJSONParse(readmeRaw.slice(start, end).trim());
        if (!parsed.ok || !isPlainObject(parsed.value)) violations.add('INVALID_MODEL_CARD');
        else {
          const card = parsed.value;
          const expected = {
            task: manifest?.task, baseRevision: manifest?.baseRevision, datasetDigest: manifest?.datasetDigest,
            modelArtifactDigest: recomputedModelDigest, license: policyLicense,
            intendedUse: policyIntendedUse, limitations: policyLimitations
          };
          let mismatch = false;
          for (const k of Object.keys(expected)) if (expected[k] === undefined || card[k] !== expected[k]) { mismatch = true; break; }
          if (mismatch) violations.add('MODEL_CARD_MISMATCH');
        }
      }
    }
  }

  const sorted = Array.from(violations).sort(bufCompare);
  res.status(200).json({ decision: sorted.length === 0 ? 'admit' : 'reject', violations: sorted, inventoryDigest });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`listening on ${PORT}`));