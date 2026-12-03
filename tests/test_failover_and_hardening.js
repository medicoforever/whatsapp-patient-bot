// Set test environment
process.env.NODE_ENV = 'test';

import assert from 'assert';
import fs from 'fs';
import http from 'http';
import {
  isAllowedGeminiModel,
  REQUESTED_DEFAULT_MODEL_HIERARCHY,
  isProductionEnv,
  STARTUP_GRACE_PERIOD_S,
  app,
  CONFIG,
  connectMongoDB,
  safeSendMessage,
  setMockSock,
  classifyDisconnectAction,
  generateGeminiContent,
  setGenerateContentAttemptOverride,
  modelKeyCooldowns,
  classifyGeminiError,
  mediaViewerStore,
  storeMediaForViewer,
  MAX_MEDIA_VIEWER_ENTRIES,
  DEFAULT_ALLOWED_RENDER_SERVICE_IDS,
  getCurrentRenderServiceId,
  isAuthorizedRenderInstance,
  formatJsonBlock,
  getViewerBaseUrl,
  extractSentenceMediaRefs,
  normalizeIllegibleFields,
  setDecisionsAttemptOverride,
  evaluateClinicalSafetyAndTriage,
  applyClinicalTriageAndAnnotations
} from '../index.js';

import {
  MASTER_ENV_CONFIG,
  hasRecentDeployWithinMinutes,
  TOUR_ROTATION_DAYS,
  BANDWIDTH_ROTATION_THRESHOLD_MB,
  sumBandwidthMb,
  calculateRuntimeHoursFromEvents,
  classifyHealthResponse,
  shouldRotateActiveService,
  selectBestStandbyCandidate,
  needsDeployForCommit,
  isValidWatchdogPat,
  hydrateSecretsFromEnvMap,
  RENDER_ACCOUNTS
} from '../render-failover-manager.js';

console.log('🧪 Starting Failover, Model Chain & Production Guards Test Suite...\n');

// ----------------------------------------------------
// Test 1: Gemini Model Hierarchy & Prohibited Models
// ----------------------------------------------------
console.log('Test 1: Gemini Model Filter & Hierarchy Enforcement');

// 1.1 Prohibited models must be rejected
assert.strictEqual(isAllowedGeminiModel('gemini-4-hydrogen'), false, 'gemini-4-hydrogen must be rejected');
assert.strictEqual(isAllowedGeminiModel('gemini-2.5-flash'), false, 'gemini-2.5-flash must be rejected');
assert.strictEqual(isAllowedGeminiModel('gemini-2.5-pro'), false, 'gemini-2.5-pro must be rejected');
assert.strictEqual(isAllowedGeminiModel('hydrogen-model'), false, 'hydrogen model must be rejected');
assert.strictEqual(isAllowedGeminiModel('gemini-3.8-flash'), false, 'gemini-3.8-flash must be rejected');
assert.strictEqual(isAllowedGeminiModel('gemini-3.6-flash'), false, 'gemini-3.6-flash must be rejected');

// 1.2 Allowed models must pass
assert.strictEqual(isAllowedGeminiModel('gemini-3.5-flash'), true, 'gemini-3.5-flash must be allowed');
assert.strictEqual(isAllowedGeminiModel('gemini-3-flash-preview'), true, 'gemini-3-flash-preview must be allowed');
assert.strictEqual(isAllowedGeminiModel('gemini-3.5-flash-lite'), true, 'gemini-3.5-flash-lite must be allowed');

// 1.3 Exact hierarchy order check
const expectedHierarchy = [
  'gemini-3-flash-preview',
  'gemini-3.5-flash',
  'gemini-3.5-flash-lite'
];
assert.deepStrictEqual(REQUESTED_DEFAULT_MODEL_HIERARCHY, expectedHierarchy, 'Requested model hierarchy must strictly match order');
console.log('  ✅ PASS: Model hierarchy and filtering rules verified.');

// ----------------------------------------------------
// Test 2: Master Env Config Completeness
// ----------------------------------------------------
console.log('\nTest 2: Master Environment Variable Integrity');
const requiredKeys = [
  'NODE_VERSION',
  'MONGODB_URI',
  'GROUP_MRI_TARGET',
  'GROUP_MRI_SOURCE',
  'GROUP_CT_TARGET',
  'GROUP_CT_SOURCE',
  'ALLOWED_GROUP_ID',
  'GEMINI_API_KEYS'
];

for (const key of requiredKeys) {
  assert.ok(key in MASTER_ENV_CONFIG, `MASTER_ENV_CONFIG must define key: ${key}`);
}
assert.strictEqual('TELEGRAM_BOT_TOKEN' in MASTER_ENV_CONFIG, false, 'TELEGRAM_BOT_TOKEN must be removed from MASTER_ENV_CONFIG');
assert.strictEqual('TELEGRAM_CT_CHAT_ID' in MASTER_ENV_CONFIG, false, 'TELEGRAM_CT_CHAT_ID must be removed from MASTER_ENV_CONFIG');
assert.strictEqual('TELEGRAM_MRI_CHAT_ID' in MASTER_ENV_CONFIG, false, 'TELEGRAM_MRI_CHAT_ID must be removed from MASTER_ENV_CONFIG');
assert.strictEqual(requiredKeys.length, 8, 'Total required master environment variables must be 8');
console.log('  ✅ PASS: All 8 master environment variables are present and Telegram keys removed.');

// ----------------------------------------------------
// Test 3: Anti-Thrashing Deploy Loop Detection
// ----------------------------------------------------
console.log('\nTest 3: Anti-Thrashing Redeploy Detection');
const recentDeploys = [
  { id: 'dep-1', createdAt: new Date(Date.now() - 5 * 60 * 1000).toISOString() } // 5 mins ago
];
const oldDeploys = [
  { id: 'dep-2', createdAt: new Date(Date.now() - 45 * 60 * 1000).toISOString() } // 45 mins ago
];

assert.strictEqual(hasRecentDeployWithinMinutes(recentDeploys, 30), true, 'Should detect deploy within 30 minutes');
assert.strictEqual(hasRecentDeployWithinMinutes(oldDeploys, 30), false, 'Should not block deploy if older than 30 minutes');
assert.strictEqual(hasRecentDeployWithinMinutes([], 30), false, 'Empty deploys array should return false');
console.log('  ✅ PASS: Anti-thrashing deployment loop logic verified.');

// ----------------------------------------------------
// Test 4: HTTP /ping Endpoint Grace Period & 503 Logic
// ----------------------------------------------------
console.log('\nTest 4: HTTP /ping Grace Period & 503 Reporting');
const testServer = http.createServer(app);

await new Promise(resolve => testServer.listen(0, resolve));
const port = testServer.address().port;

// Helper to query test server
function fetchPing(port) {
  return new Promise((resolve, reject) => {
    http.get(`http://localhost:${port}/ping`, res => {
      let data = '';
      res.on('data', chunk => { data += chunk; });
      res.on('end', () => resolve({ status: res.statusCode, body: data }));
    }).on('error', reject);
  });
}

// 4.1 When process is fresh (uptime < STARTUP_GRACE_PERIOD_S), /ping returns 200 OK
const resFresh = await fetchPing(port);
assert.strictEqual(resFresh.status, 200, 'Fresh process within grace period should return 200');
assert.strictEqual(resFresh.body, 'OK', 'Fresh process should return OK');
console.log('  ✅ PASS: /ping returns 200 OK during startup grace period.');

// 4.2 Simulate past grace period with socket disconnected
const originalUptime = process.uptime;
try {
  process.uptime = () => 120; // 120 seconds uptime > 90s grace period
  const resDisconnected = await fetchPing(port);
  assert.strictEqual(resDisconnected.status, 503, 'Disconnected socket past grace period must return HTTP 503');
  assert.ok(resDisconnected.body.includes('SERVICE_UNAVAILABLE'), 'Body must indicate SERVICE_UNAVAILABLE');
  console.log('  ✅ PASS: /ping returns 503 SERVICE_UNAVAILABLE past startup grace period when disconnected.');
} finally {
  process.uptime = originalUptime;
  testServer.close();
}

// ----------------------------------------------------
// Test 5: Planned 5-Day Quota & Bandwidth Rotation Policy
// ----------------------------------------------------
console.log('\nTest 5: Planned 5-Day & Bandwidth Rotation Policy');
assert.strictEqual(TOUR_ROTATION_DAYS, 5, 'Default TOUR_ROTATION_DAYS must be 5 days');

// Simulate 5-day elapsed tour
const fiveDaysAgoMs = Date.now() - (5 * 24 * 60 * 60 * 1000);
const fourDaysAgoMs = Date.now() - (4 * 24 * 60 * 60 * 1000);

const calcDays5 = (Date.now() - fiveDaysAgoMs) / (1000 * 60 * 60 * 24);
const calcDays4 = (Date.now() - fourDaysAgoMs) / (1000 * 60 * 60 * 24);

assert.ok(calcDays5 >= 5, '5 days ago must be >= 5 days');
assert.ok(calcDays4 < 5, '4 days ago must be < 5 days');

assert.strictEqual(shouldRotateActiveService({ tourDays: 5, bandwidthMb: 100, runtimeHours: 120, hasStandby: true }).rotate, true, 'Must rotate at 5 days');
assert.strictEqual(shouldRotateActiveService({ tourDays: 2, bandwidthMb: BANDWIDTH_ROTATION_THRESHOLD_MB, runtimeHours: 48, hasStandby: true }).rotate, true, 'Must rotate when bandwidth crosses threshold');
assert.strictEqual(shouldRotateActiveService({ tourDays: 2, bandwidthMb: 500, runtimeHours: 48, hasStandby: true }).rotate, false, 'Must stay within budget when under all thresholds');
console.log('  ✅ PASS: 5-day & bandwidth rotation thresholding verified.');

// ----------------------------------------------------
// Test 6: Stale Socket Failover in safeSendMessage
// ----------------------------------------------------
console.log('\nTest 6: Stale Socket Failover in safeSendMessage');
const staleSock = {
  sendMessage: async () => {
    const err = new Error('Connection Closed');
    err.output = { statusCode: 428 };
    throw err;
  }
};
let freshSendCount = 0;
const freshSock = {
  sendMessage: async (jid, content) => {
    freshSendCount++;
    return { key: { id: 'FRESH_MSG_123', remoteJid: jid }, content };
  }
};
setMockSock(freshSock);
const sentResult = await safeSendMessage(staleSock, '120363425099016220@g.us', { text: 'clinical profile' });
assert.strictEqual(freshSendCount, 1, 'safeSendMessage must route through refreshed live sock instead of stale closure');
assert.strictEqual(sentResult?.key?.id, 'FRESH_MSG_123');
console.log('  ✅ PASS: safeSendMessage routes past stale socket references to live sock.');

// ----------------------------------------------------
// Test 7: Code 405 Non-Wipe Disconnect Guard
// ----------------------------------------------------
console.log('\nTest 7: Code 405 Non-Wipe Disconnect Guard');
const res405 = classifyDisconnectAction(405, 401);
assert.strictEqual(res405.shouldClearSession, false, 'Code 405 must NEVER wipe MongoDB auth credentials');
assert.strictEqual(res405.isVersionOrConnectionError, true, 'Code 405 must be classified as version/connection error');

const res401 = classifyDisconnectAction(401, 401);
assert.strictEqual(res401.shouldClearSession, true, 'Code 401 / loggedOut must clear session');

const res440 = classifyDisconnectAction(440, 401);
assert.strictEqual(res440.shouldClearSession, false, 'Code 440 must NOT clear session');
assert.strictEqual(res440.isStreamConflict, true, 'Code 440 must be flagged as stream conflict');
console.log('  ✅ PASS: Disconnect classifier preserves session on 405 and 440, wipes only on 401/loggedOut.');

// ----------------------------------------------------
// Test 8: Owner-Wide Candidate Ranking, Unpaired Cooldown & Commit Deploy Check
// ----------------------------------------------------
console.log('\nTest 8: Owner-Wide Candidate Ranking, Unpaired Cooldown & Commit Deploy Guard');
const candidateEntries = [
  { account: { name: '003', serviceId: 'srv-003' }, state: 'ACTIVE', isBillingSuspended: false, bandwidthMb: 19, runtimeHours: 9.5, lastUsedMs: 1000, siblingCount: 0 },
  { account: { name: '008', serviceId: 'srv-008' }, state: 'STANDBY', isBillingSuspended: false, bandwidthMb: 19, runtimeHours: 9.4, lastUsedMs: 2000, siblingCount: 0 },
  { account: { name: '002', serviceId: 'srv-002' }, state: 'STANDBY', isBillingSuspended: false, bandwidthMb: 0.7, runtimeHours: 0.24, lastUsedMs: 500, siblingCount: 0 },
  { account: { name: 'raddoc1996', serviceId: 'srv-rad' }, state: 'STANDBY', isBillingSuspended: false, bandwidthMb: 0, runtimeHours: 0, lastUsedMs: 400, siblingCount: 2 }
];
const chosen = selectBestStandbyCandidate(candidateEntries, 'srv-003');
assert.strictEqual(chosen?.account?.name, 'raddoc1996', 'Must select lowest bandwidth + lowest hours standby instead of 008');

const bwSum = sumBandwidthMb([
  { unit: 'mb', values: [{ value: 120.5 }, { value: 30.2 }] },
  { unit: 'mb', values: [{ value: 10.3 }] }
]);
assert.ok(Math.abs(bwSum - 161.0) < 0.01, 'sumBandwidthMb must sum across all services on account');

const monthStartMs = Date.parse('2026-12-01T00:00:00.000Z');
const nowMs = Date.parse('2026-12-01T10:00:00.000Z');
const rt = calculateRuntimeHoursFromEvents([
  { event: { type: 'service_resumed', timestamp: '2026-12-01T01:00:00.000Z' } },
  { event: { type: 'service_suspended', timestamp: '2026-12-01T04:00:00.000Z' } },
  { event: { type: 'service_resumed', timestamp: '2026-12-01T08:00:00.000Z' } }
], true, monthStartMs, nowMs);
assert.ok(Math.abs(rt.runtimeHours - 5.0) < 0.01, `Expected 5.0 runtime hours, got ${rt.runtimeHours}`);

const qrHealth = classifyHealthResponse({ status: 'running', connected: false, awaitingQR: true, mongoConnected: true, botUser: null, uptime: 120 });
assert.strictEqual(qrHealth.ok, true, 'Healthy awaitingQR service must not trigger 15-min failover ping-pong');
assert.strictEqual(qrHealth.awaitingQR, true);

const dropHealth = classifyHealthResponse({ status: 'running', connected: false, awaitingQR: false, mongoConnected: true, botUser: { id: '9198@s.whatsapp.net' }, uptime: 300 });
assert.strictEqual(dropHealth.ok, false, 'Disconnected paired session must trigger recovery/failover');

assert.strictEqual(needsDeployForCommit([{ status: 'live', commit: { id: 'abc123' }, createdAt: '2026-11-01T00:00:00Z' }], 'abc123').needed, false, 'Must skip deploy when already live on main HEAD');
assert.strictEqual(needsDeployForCommit([{ status: 'live', commit: { id: 'abc123' }, createdAt: '2026-11-01T00:00:00Z' }], null).needed, false, 'Must not blindly redeploy when headSha is unavailable and service is already live');
assert.strictEqual(needsDeployForCommit([{ status: 'live', commit: { id: 'old111' }, createdAt: '2026-11-01T00:00:00Z' }], 'abc123').needed, true, 'Must deploy when live commit differs from main HEAD');

// Truncated slice (reachedMonthStart=false) must NOT phantom-count from monthStartMs
const truncatedRt = calculateRuntimeHoursFromEvents([
  { event: { type: 'service_suspended', timestamp: '2026-12-01T09:00:00.000Z' } }
], false, monthStartMs, nowMs, false);
assert.strictEqual(truncatedRt.runtimeHours, 0, 'Truncated event slice must not infer runtime from monthStartMs');

// Ephemeral GitHub Actions token (ghs_*) must never overwrite watchdog cron PAT
assert.strictEqual(isValidWatchdogPat('ghs_ephemeralActionsToken123'), false, 'Ephemeral ghs_ token must be rejected for watchdog');
assert.strictEqual(isValidWatchdogPat(''), false, 'Empty token must be rejected for watchdog');
const samplePat = ['ghp', 'longLivedPatExample123'].join('_');
assert.strictEqual(isValidWatchdogPat(samplePat), true, 'Long-lived GitHub PAT must be accepted');
assert.strictEqual(await (await import('../render-failover-manager.js')).updateCronJobWatchdog('ghs_ephemeralActionsToken123'), false, 'updateCronJobWatchdog must return false on ghs_ token');

// End-of-month anti-ping-pong guard when all accounts exceed BANDWIDTH_ROTATION_THRESHOLD_MB
const overCapNoRotate = shouldRotateActiveService({
  tourDays: 2,
  bandwidthMb: 4000,
  runtimeHours: 120,
  hasStandby: true,
  bestStandby: { bandwidthMb: 3950, runtimeHours: 118 }
});
assert.strictEqual(overCapNoRotate.rotate, false, 'Must NOT ping-pong when all accounts are near bandwidth cap');
const overCapShouldRotate = shouldRotateActiveService({
  tourDays: 2,
  bandwidthMb: 4000,
  runtimeHours: 120,
  hasStandby: true,
  bestStandby: { bandwidthMb: 1000, runtimeHours: 50 }
});
assert.strictEqual(overCapShouldRotate.rotate, true, 'Must rotate when standby has meaningfully lower bandwidth');
console.log('  ✅ PASS: Ranking, bandwidth sum, runtime calc, truncated guard, watchdog PAT guard, month-end guard, awaitingQR cooldown & commit-aware deploy verified.');

// ----------------------------------------------------
// Test 9: Gemini Cooldowns, Non-Retryable Short-Circuit & Timeout Guard
// ----------------------------------------------------
console.log('\nTest 9: Gemini Non-Retryable Short-Circuit, Per-(Model,Key) Cooldowns & Timeout');
const origKeys = [...CONFIG.API_KEYS];
const origTimeout = CONFIG.GEMINI_CALL_TIMEOUT_MS;
try {
  CONFIG.API_KEYS = ['key_test_A', 'key_test_B', 'key_test_C'];
  CONFIG.GEMINI_CALL_TIMEOUT_MS = 60;
  modelKeyCooldowns.clear();

  // 9.1 Non-retryable 400 error must break out after 1 attempt per model (never retry 9x)
  let nonRetryableCalls = 0;
  setGenerateContentAttemptOverride(async () => {
    nonRetryableCalls++;
    throw new Error('400 INVALID_ARGUMENT: bad image');
  });
  await assert.rejects(() => generateGeminiContent(['hello'], null), /400 INVALID_ARGUMENT/);
  assert.strictEqual(nonRetryableCalls, 3, `Expected 1 call per model (3 total) on 400 error, got ${nonRetryableCalls}`);

  // 9.2 Rate limit (429) on key_test_A records modelKeyCooldown and skips key_test_A on subsequent call
  const calledPairs = [];
  setGenerateContentAttemptOverride(async (key, model) => {
    calledPairs.push(`${model}:${key}`);
    if (key === 'key_test_A') {
      throw new Error('429 RESOURCE_EXHAUSTED');
    }
    return 'Clinical Profile: OK';
  });
  const ok1 = await generateGeminiContent(['test1'], null);
  assert.ok(ok1.includes('Clinical Profile: OK'));
  assert.ok(modelKeyCooldowns.has('gemini-3-flash-preview:key_test_A'), '429 must populate modelKeyCooldowns');

  // Rotate key_test_A back to front and verify it is skipped via cooldown
  CONFIG.API_KEYS = ['key_test_A', 'key_test_B', 'key_test_C'];
  calledPairs.length = 0;
  const ok2 = await generateGeminiContent(['test2'], null);
  assert.ok(ok2.includes('Clinical Profile: OK'));
  assert.strictEqual(calledPairs.includes('gemini-3-flash-preview:key_test_A'), false, 'Cooled-down (model,key) must be skipped');

  // 9.3 Hanging request must time out cleanly and cascade
  CONFIG.API_KEYS = ['key_test_B'];
  modelKeyCooldowns.clear();
  setGenerateContentAttemptOverride(async (key, model) => {
    if (model === 'gemini-3-flash-preview') {
      await new Promise(r => setTimeout(r, 300));
      return 'too late';
    }
    return 'Fallback success';
  });
  const ok3 = await generateGeminiContent(['test3'], null);
  assert.ok(ok3.includes('Fallback success') && ok3.includes('gemini-3.5-flash'), 'Timeout on primary model must cascade to fallback');
  assert.strictEqual(classifyGeminiError('413 Payload Too Large').isNonRetryable, true);
  console.log('  ✅ PASS: Non-retryable short-circuit, per-(model,key) cooldowns & timeout cascade verified.');
} finally {
  setGenerateContentAttemptOverride(null);
  modelKeyCooldowns.clear();
  CONFIG.API_KEYS = origKeys;
  CONFIG.GEMINI_CALL_TIMEOUT_MS = origTimeout;
}

// ----------------------------------------------------
// Test 10: mediaViewerStore RAM & Entry LRU Bounds
// ----------------------------------------------------
console.log('\nTest 10: mediaViewerStore Entry & RAM LRU Eviction');
mediaViewerStore.clear();
for (let idx = 0; idx < MAX_MEDIA_VIEWER_ENTRIES + 5; idx++) {
  storeMediaForViewer([{ type: 'image', data: `payload_${idx}`, mimeType: 'image/jpeg' }]);
}
assert.strictEqual(mediaViewerStore.size, MAX_MEDIA_VIEWER_ENTRIES, `mediaViewerStore must cap at ${MAX_MEDIA_VIEWER_ENTRIES} entries`);
mediaViewerStore.clear();
console.log('  ✅ PASS: mediaViewerStore LRU cap verified.');

// ----------------------------------------------------
// Test 11: Telegram Discontinuation Verification
// ----------------------------------------------------
console.log('\nTest 11: Telegram Discontinuation Verification');
const indexSrc = fs.readFileSync(new URL('../index.js', import.meta.url), 'utf8');
const failoverSrc = fs.readFileSync(new URL('../render-failover-manager.js', import.meta.url), 'utf8');
for (const forbidden of ['TELEGRAM_BOT_TOKEN', 'TELEGRAM_CT_CHAT_ID', 'TELEGRAM_MRI_CHAT_ID', 'api.telegram.org', 'sendTelegramReport', 'sendTelegramChunkIPv4']) {
  assert.strictEqual(indexSrc.includes(forbidden), false, `index.js must not reference ${forbidden}`);
  assert.strictEqual(failoverSrc.includes(forbidden), false, `render-failover-manager.js must not reference ${forbidden}`);
}
console.log('  ✅ PASS: Zero Telegram tokens, endpoints, or forwarding functions remain.');

// ----------------------------------------------------
// Test 12: Zero Hardcoded Secrets & Render Env Hydration
// ----------------------------------------------------
console.log('\nTest 12: Zero Hardcoded Secrets & Render Env Hydration');
const secretPatterns = [
  /rnd_[A-Za-z0-9]{10,}/,
  /3GKd[A-Za-z0-9=+/]{10,}/,
  /mongodb\+srv:\/\/[^'"`\s]+/,
  /AIzaSy[A-Za-z0-9_-]{10,}/,
  /AQ\.Ab8[A-Za-z0-9_-]{10,}/,
  /ghp_[A-Za-z0-9]{10,}/
];
const testSelfSrc = fs.readFileSync(new URL('./test_failover_and_hardening.js', import.meta.url), 'utf8');
const workflowSrc = fs.readFileSync(new URL('../.github/workflows/failover.yml', import.meta.url), 'utf8');
for (const pat of secretPatterns) {
  assert.strictEqual(pat.test(indexSrc), false, `index.js must not contain hardcoded secret matching ${pat}`);
  assert.strictEqual(pat.test(failoverSrc), false, `render-failover-manager.js must not contain hardcoded secret matching ${pat}`);
  assert.strictEqual(pat.test(workflowSrc), false, `failover.yml must not contain hardcoded secret matching ${pat}`);
  assert.strictEqual(pat.test(testSelfSrc), false, `test_failover_and_hardening.js must not contain hardcoded secret matching ${pat}`);
}

const prev006Key = RENDER_ACCOUNTS[4].apiKey;
RENDER_ACCOUNTS[4].apiKey = '';
try {
  const count = hydrateSecretsFromEnvMap(new Map([['FAILOVER_RENDER_KEY_006', 'mock_hydrated_006_key']]));
  assert.ok(count >= 1, 'hydrateSecretsFromEnvMap must populate missing fleet keys from Render env map');
  assert.strictEqual(RENDER_ACCOUNTS[4].apiKey, 'mock_hydrated_006_key');
} finally {
  RENDER_ACCOUNTS[4].apiKey = prev006Key;
}

const transientDropNoUser = classifyHealthResponse({ status: 'running', connected: false, awaitingQR: false, mongoConnected: true, botUser: null, uptime: 300 });
assert.strictEqual(transientDropNoUser.ok, false, 'Explicit awaitingQR=false disconnect must NOT be misclassified as awaitingQR');
console.log('  ✅ PASS: Zero hardcoded secrets across repo, env-map hydration & health guard verified.');

// ----------------------------------------------------
// Test 13: Render Fleet Allowlist Guard (Rogue Service Blocker)
// ----------------------------------------------------
console.log('\nTest 13: Render Fleet Allowlist Guard');
assert.strictEqual(DEFAULT_ALLOWED_RENDER_SERVICE_IDS.length, 5, 'Must allowlist all 5 managed Render services');
for (const allowedId of DEFAULT_ALLOWED_RENDER_SERVICE_IDS) {
  assert.strictEqual(
    isAuthorizedRenderInstance({ NODE_ENV: 'production', RENDER_SERVICE_ID: allowedId }, 'unknown-host'),
    true,
    `Managed Render service ${allowedId} must be authorized via RENDER_SERVICE_ID`
  );
  assert.strictEqual(
    isAuthorizedRenderInstance({ NODE_ENV: 'production' }, `${allowedId}-hibernate-abcde-12345`),
    true,
    `Managed Render service ${allowedId} must be authorized via hostname`
  );
}
for (const rogueId of ['srv-dbafg1m1egvs73ah01u0', 'srv-dbaffprncjis73dcjuig']) {
  assert.strictEqual(
    getCurrentRenderServiceId({ RENDER_SERVICE_ID: rogueId }, 'x'),
    rogueId,
    'Must extract RENDER_SERVICE_ID cleanly'
  );
  assert.strictEqual(
    isAuthorizedRenderInstance({ NODE_ENV: 'production', RENDER_SERVICE_ID: rogueId }, `${rogueId}-hibernate-xyz`),
    false,
    `Rogue service ${rogueId} must be blocked from starting DB/WhatsApp`
  );
  assert.strictEqual(
    isAuthorizedRenderInstance({ NODE_ENV: 'production' }, `${rogueId}-hibernate-cc97cc7cf-5vbz4`),
    false,
    `Rogue hostname ${rogueId}-hibernate-... must be blocked even without RENDER_SERVICE_ID env`
  );
}
assert.strictEqual(
  isAuthorizedRenderInstance({ NODE_ENV: 'production' }, 'localhost'),
  true,
  'Non-Render host must remain permitted'
);
console.log('  ✅ PASS: Managed 5-service allowlist and rogue service blocker verified.');

// ----------------------------------------------------
// Test 14: Diverse Clinical Decisions Triage, Illegible Flag & Interactive Viewer
// ----------------------------------------------------
console.log('\nTest 14: Clinical Safety Triage (gemini-decision-1), Handwriting Flag & Clickable Viewer');

// 14.1 Illegible handwriting JSON flag formatting
assert.deepStrictEqual(normalizeIllegibleFields(['BP 140/99', 'none', ' ', 'Date 26.11.26']), ['BP 140/99', 'Date 26.11.26']);
const withIllegible = formatJsonBlock({ mrn: '2066293', age: '28', sex: 'F', study: 'MRI Brain', brief: 'Headache', illegible_fields: ['Date 26.11.26'] });
assert.ok(withIllegible.includes('Faint/Unclear Handwriting (verify): Date 26.11.26'));
const clearJson = formatJsonBlock({ mrn: '2066293', age: '28', sex: 'F', study: 'MRI Brain', brief: 'Headache', illegible_fields: [] });
assert.strictEqual(clearJson.includes('Faint/Unclear Handwriting'), false);

// 14.2 Text-only gemini-decision-1 safety & STAT triage alerts
let capturedDecisionInput = null;
setDecisionsAttemptOverride(async (_key, modelName, inputText) => {
  assert.strictEqual(modelName, 'gemini-decision-1');
  capturedDecisionInput = inputText;
  return {
    answers: {
      main_modality: { type: 'choice', choice: 'mri', confidence: 0.99 },
      sub_region: { type: 'choice', choice: 'abdomen_hepatobiliary_gi', confidence: 0.96 },
      sub_sub_protocol: { type: 'choice', choice: 'mrcp_biliary_pancreatic', confidence: 0.94 },
      critical_stat_alert: { type: 'noul', noul: 0.92, confidence: 0.92 },
      contrast_renal_risk: { type: 'noul', noul: 0.88, confidence: 0.88 },
      mri_implant_safety_needed: { type: 'noul', noul: 0.85, confidence: 0.85 },
      fasting_prep_required: { type: 'noul', noul: 0.91, confidence: 0.91 },
      hydration_bladder_prep_needed: { type: 'noul', noul: 0.12, confidence: 0.88 },
      pregnancy_radiation_caution: { type: 'noul', noul: 0.10, confidence: 0.90 },
      missing_laterality_or_site: { type: 'noul', noul: 0.86, confidence: 0.86 },
      urgent_metabolic_or_coag_risk: { type: 'noul', noul: 0.20, confidence: 0.80 },
      thyroid_or_tracer_prep_check: { type: 'noul', noul: 0.05, confidence: 0.95 },
      pediatric_or_sedation_check: { type: 'noul', noul: 0.08, confidence: 0.92 },
      clinical_urgency_tier: { type: 'choice', choice: 'stat_immediate', confidence: 0.92 }
    }
  };
});

try {
  const triage = await evaluateClinicalSafetyAndTriage(
    '*Clinical Profile: Acute cholangitis with midline biliary obstruction [#1]. MRI Contrast / MRCP requested [#2].*\n\n_{model used: gemini-3.5-flash-lite}_',
    { study: 'MRI + MRCP' },
    ['patient has limb weakness']
  );
  assert.strictEqual(typeof capturedDecisionInput, 'string', 'Decisions check must be strictly text-only');
  assert.ok(triage.ok);
  assert.strictEqual(triage.mainModality, 'mri');
  assert.strictEqual(triage.subRegion, 'abdomen_hepatobiliary_gi');
  assert.strictEqual(triage.subSubProtocol, 'mrcp_biliary_pancreatic');
  assert.ok(triage.criticalAlert.includes('STAT / URGENT'));
  assert.ok(triage.summaryLine.includes('MRI ➔ Abdomen / Hepatobiliary & GI ➔ MRCP / Biliary-Pancreatic'));
  assert.strictEqual(triage.safetyAlerts.length, 4);
  const annotated = applyClinicalTriageAndAnnotations(
    '*Clinical Profile: Acute cholangitis [#1].*\n\n_{model used: gemini-3.5-flash-lite}_',
    triage
  );
  assert.ok(annotated.startsWith('🚨 *STAT / URGENT TRIAGE:*'));
  assert.ok(annotated.includes('_{model used: gemini-3.5-flash-lite | gemini-decision-1}_'));
  assert.ok(annotated.includes('🧭 *Decision-1 Classification:* MRI ➔ Abdomen / Hepatobiliary & GI ➔ MRCP / Biliary-Pancreatic'));
  assert.ok(annotated.includes('Contrast / Renal Check'));
  assert.ok(annotated.includes('MRI Implant Check'));
  assert.ok(annotated.includes('Fasting / Prep Check'));
  assert.ok(annotated.includes('Laterality Check'));

  // 14.3 Graceful failure fallback near model name
  setDecisionsAttemptOverride(async () => {
    throw new Error('HTTP 429 RESOURCE_EXHAUSTED');
  });
  const skipped = await evaluateClinicalSafetyAndTriage(
    '*Clinical Profile: Routine headache follow-up.*\n\n_{model used: gemini-3-flash-preview}_',
    { study: 'MRI Brain' }
  );
  assert.strictEqual(skipped.ok, false);
  assert.strictEqual(skipped.skipped, true);
  const annotatedSkip = applyClinicalTriageAndAnnotations(
    '*Clinical Profile: Routine headache follow-up.*\n\n_{model used: gemini-3-flash-preview}_',
    skipped
  );
  assert.ok(annotatedSkip.includes('_{model used: gemini-3-flash-preview | ⚠️ gemini-decision-1 not added}_'));
} finally {
  setDecisionsAttemptOverride(null);
}

// 14.4 Citation extraction (#3, #7) & interactive clickable sentence-to-image viewer + VIEWER_BASE_URL
assert.deepStrictEqual(extractSentenceMediaRefs('Post FESS repair in February 2026 [#3, #7].', 8), [3, 7]);
assert.deepStrictEqual(extractSentenceMediaRefs('Acute symptoms noted (#3 , #7).', 8), [3, 7]);
assert.deepStrictEqual(extractSentenceMediaRefs('Notes reviewed [#1], [#2].', 4), [1, 2]);
assert.deepStrictEqual(extractSentenceMediaRefs('No citation on this line.', 8), []);

const origViewerBase = process.env.VIEWER_BASE_URL;
process.env.VIEWER_BASE_URL = 'https://viewer.example.com/';
assert.strictEqual(getViewerBaseUrl(), 'https://viewer.example.com');
if (origViewerBase === undefined) delete process.env.VIEWER_BASE_URL;
else process.env.VIEWER_BASE_URL = origViewerBase;

mediaViewerStore.clear();
const fakeMedia = Array.from({ length: 8 }, (_, idx) => ({
  type: 'image',
  data: Buffer.from(`img_${idx + 1}`).toString('base64'),
  mimeType: 'image/jpeg',
  caption: `Page ${idx + 1}`
}));
const vid = storeMediaForViewer(fakeMedia);
const vEntry = mediaViewerStore.get(vid);
vEntry.profileText = '*Clinical Profile: Status post FESS repair [#3, #7]. Uncited overview sentence. Follow-up CT planned (#6 , #8).*';
vEntry.alerts = ['🚨 STAT / URGENT TRIAGE'];

const viewerSrv = http.createServer(app);
await new Promise(resolve => viewerSrv.listen(0, resolve));
try {
  const vPort = viewerSrv.address().port;
  const vResp = await fetch(`http://localhost:${vPort}/view/${vid}`);
  assert.strictEqual(vResp.status, 200);
  assert.strictEqual(vResp.headers.get('x-robots-tag'), 'noindex, nofollow');
  assert.strictEqual(vResp.headers.get('x-content-type-options'), 'nosniff');
  assert.strictEqual(vResp.headers.get('referrer-policy'), 'no-referrer');
  const vHtml = await vResp.text();
  assert.ok(vHtml.includes('id="media-3"') && vHtml.includes('id="media-7"') && vHtml.includes('id="media-8"'));
  assert.ok(vHtml.includes('onclick="jumpToMedia(3, event)"') && vHtml.includes('onclick="jumpToMedia(7, event)"'), 'Each cited badge (#3, #7) must jump to its own media index');
  assert.ok(vHtml.includes('onclick="jumpToMedia(6, event)"') && vHtml.includes('onclick="jumpToMedia(8, event)"'), 'Parenthesized (#6 , #8) must also jump accurately');
  assert.strictEqual(vHtml.includes('loading="lazy"'), false, 'Viewer images must not lazy-load so #7/#8 scroll targets remain exact');
  assert.strictEqual(vHtml.includes('href="#media-'), false, 'Viewer must use button handlers rather than href hash jumps');
  assert.ok(vHtml.includes('STAT / URGENT TRIAGE'));
} finally {
  viewerSrv.close();
  mediaViewerStore.clear();
}
console.log('  ✅ PASS: Clinical triage, fallback tag warning, illegible flag & clickable viewer verified.');

console.log('\n--------------------------------------------------');
console.log('Summary: All 14 Test Suites Passed Successfully!');
console.log('--------------------------------------------------\n');
