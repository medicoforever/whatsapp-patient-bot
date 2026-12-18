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
  resolveWhatsAppWebVersion,
  saveLastKnownWaVersion,
  loadLastKnownWaVersion,
  SAFE_FALLBACK_WA_VERSION,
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
  formatVerificationBlock,
  formatInteractiveViewerBlock,
  buildWhatsappClinicalMessage,
  getViewerBaseUrl,
  extractSentenceMediaRefs,
  stripInlineCitations,
  normalizeIllegibleFields,
  MAX_MONGO_VIEWER_BYTES,
  getViewerEntry,
  saveViewerEntryToMongo,
  setGenerateGeminiContentMock,
  processMedia,
  handleMessage,
  clearUserTimeout,
  flushUserBufferAndProcess,
  isSourceGroupChat,
  chatMediaBuffers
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

// 7.2 WA Web version resolution must ignore 404/stale baileys-version (e.g. 1043857760) and self-learn from live/Mongo
const staleBypass = await resolveWhatsAppWebVersion({
  waWebFetcher: async () => ({ version: [2, 3000, 1057597896], isLatest: true }),
  directSwFetcher: async () => { throw new Error('unused'); },
  baileysFetcher: async () => ({ version: [2, 3000, 1043857760], isLatest: false, error: new Error('404') }),
  mongoVersionLoader: async () => null
});
assert.deepStrictEqual(staleBypass.version, [2, 3000, 1057597896]);
assert.strictEqual(staleBypass.source, 'web.whatsapp.com');

const directFallback = await resolveWhatsAppWebVersion({
  waWebFetcher: async () => { throw new Error('baileys helper failed'); },
  directSwFetcher: async () => ({ version: [2, 3000, 1060000123], isLatest: true }),
  baileysFetcher: async () => ({ version: [2, 3000, 1043857760], isLatest: false, error: new Error('404') }),
  mongoVersionLoader: async () => null
});
assert.deepStrictEqual(directFallback.version, [2, 3000, 1060000123]);
assert.strictEqual(directFallback.source, 'web.whatsapp.com-direct');

const mockSessionStore = new Map();
const mockSessionModel = {
  findOne: ({ key }) => ({ lean: async () => mockSessionStore.get(key) || null }),
  updateOne: async ({ key }, { $set }) => { mockSessionStore.set(key, $set); }
};
assert.strictEqual(await saveLastKnownWaVersion([2, 3000, 1061234567], mockSessionModel), true);
assert.strictEqual(await saveLastKnownWaVersion([2, 3000, 1057000000], mockSessionModel), false, 'Must never downgrade persisted WA Web build');

const mongoFallback = await resolveWhatsAppWebVersion({
  waWebFetcher: async () => { throw new Error('network down'); },
  directSwFetcher: async () => { throw new Error('network down'); },
  baileysFetcher: async () => ({ version: [2, 3000, 1043857760], isLatest: false, error: new Error('404') }),
  mongoVersionLoader: () => loadLastKnownWaVersion(mockSessionModel)
});
assert.deepStrictEqual(mongoFallback.version, [2, 3000, 1061234567]);
assert.strictEqual(mongoFallback.source, 'mongo-last-known');

const fallbackFloor = await resolveWhatsAppWebVersion({
  waWebFetcher: async () => { throw new Error('network down'); },
  directSwFetcher: async () => { throw new Error('network down'); },
  baileysFetcher: async () => ({ version: [2, 3000, 1043857760], isLatest: false, error: new Error('404') }),
  mongoVersionLoader: async () => null
});
assert.strictEqual(fallbackFloor.version[2] >= SAFE_FALLBACK_WA_VERSION[2], true);
console.log('  ✅ PASS: Disconnect classifier & self-learning WA Web version guard verified.');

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
// Test 14: Enhanced Illegible Handwriting, Citation Focus & Viewer Filtering
// ----------------------------------------------------
console.log('\nTest 14: Illegible Handwriting Normalization, Sentence Hyperlinks & Focused Viewer');

// 14.1 Illegible handwriting JSON normalization (strings, objects, deduplication, clear filter)
assert.deepStrictEqual(
  normalizeIllegibleFields([
    'BP 140/99 vs 140/80 [#2]',
    'none',
    ' ',
    'bp 140/99 vs 140/80 [#2]',
    { field: 'Se. Creatinine', alternatives: '1.2 vs 1.7', file: '3' },
    'Legible'
  ]),
  ['BP 140/99 vs 140/80 [#2]', 'Se. Creatinine (1.2 vs 1.7) [#3]']
);
assert.strictEqual(
  stripInlineCitations('H/o fever 4 days [#1, #2], K/c/o ILD [#4], r/o flare (#6 , #8).*'),
  'H/o fever 4 days, K/c/o ILD, r/o flare.*'
);
const jsonSample = {
  mrn: '2066293',
  age: '28',
  sex: 'F',
  study: 'MRI Brain',
  brief: 'H/o headache for 5 days [#1], r/o venous thrombosis [#2, #4]',
  illegible_fields: ['Unclear handwritten note line [#1]', 'Blurry photo region [#3]']
};
const withQuickRef = formatJsonBlock(jsonSample);
assert.ok(withQuickRef.includes('• *Brief:* H/o headache for 5 days, r/o venous thrombosis'), 'WhatsApp Quick Reference Brief must be stripped of [#N] citations');
assert.ok(withQuickRef.includes('• *Age:* 28  |  *Sex:* F'));
assert.strictEqual(withQuickRef.includes('days [#1]'), false, 'WhatsApp Brief must not leak [#N] citations');
const verifyBlock = formatVerificationBlock(jsonSample);
assert.ok(verifyBlock.includes('⚠️ *Needs Verification (Unclear Handwriting / Image Quality):*'));
assert.ok(verifyBlock.includes('• Unclear handwritten note line [#1]'));
assert.ok(verifyBlock.includes('• Blurry photo region [#3]'));
assert.strictEqual(formatVerificationBlock({ ...jsonSample, illegible_fields: [] }), '');
const composed = buildWhatsappClinicalMessage({
  cleanPrimaryText: stripInlineCitations('*Clinical Profile: Fever [#1].*'),
  jsonData: jsonSample,
  viewerUrl: 'https://viewer.example.com/view/abc123',
  mediaSummary: '📥 *Input Media:* 2 Images',
  senderContactText: '\n\n👤 *Sent by:* Sruthi',
  includeFooter: true
});
assert.strictEqual(composed.includes('Fever [#1]'), false);
assert.ok(composed.indexOf('📋 *Quick Reference:*') < composed.indexOf('For verifying the clinical profile manually'));
assert.ok(composed.indexOf('https://viewer.example.com/view/abc123') < composed.indexOf('📥 *Input Media:* 2 Images'));
assert.ok(composed.indexOf('📥 *Input Media:* 2 Images') < composed.indexOf('⚠️ *Needs Verification'));
assert.ok(composed.indexOf('⚠️ *Needs Verification') < composed.indexOf('👤 *Sent by:* Sruthi'));

// 14.2 Verify redundant gemini-decision-1 code is removed from runtime HTML/logic
const botSrc = fs.readFileSync(new URL('../index.js', import.meta.url), 'utf8');
assert.strictEqual(botSrc.includes('gemini-decision-1'), false, 'Redundant gemini-decision-1 references must be removed');

// 14.3 Citation extraction (#3, #7), clickable sentence hyperlinks -> ONLY cited images, and ?files=3,7 Render-egress saver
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
vEntry.brief = 'H/o nasal polyposis [#1, #2], S/p FESS [#3, #7]';
vEntry.alerts = ['✍️ Faint/Unclear Handwriting (verify): Se. Creatinine 1.2 vs 1.7 [#3]'];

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
  assert.ok(vHtml.includes('Clinical Brief'), 'Viewer must display interactive Clinical Brief section');
  assert.ok(vHtml.includes('href="?files=1,2"') && vHtml.includes('focusMedia([1,2], this, event)'), 'Cited brief clause must hyperlink independently to ONLY #1 and #2');
  assert.ok(vHtml.includes('href="?files=3,7"') && vHtml.includes('focusMedia([3,7], this, event)'), 'Sentence must hyperlink to isolate ONLY #3 and #7');
  assert.ok(vHtml.includes('focusMedia([3], this, event)') && vHtml.includes('focusMedia([7], this, event)'), 'Each individual cited badge (#3, #7) must isolate itself');
  assert.ok(vHtml.includes('focusMedia([6,8], this, event)'), 'Parenthesized (#6 , #8) must hyperlink to isolate ONLY #6 and #8');
  assert.ok(vHtml.includes('Verify #3 ↗'), 'Handwriting alert must offer 1-click file isolation button');
  assert.ok(vHtml.includes('onclick="scrollBackToClicked()"') && vHtml.includes('lastClickedTriggerEl') && vHtml.includes("block: 'center'"), 'Back button must return smoothly to exact clicked sentence');
  assert.strictEqual(vHtml.includes('loading="lazy"'), false, 'Default viewer images must not lazy-load');
  assert.strictEqual(vHtml.includes('href="#media-'), false, 'Viewer must not use broken href hash jumps');

  // Focused ?files=3,7 view must isolate ONLY #3 and #7 and defer uncited images to save Render egress
  const fResp = await fetch(`http://localhost:${vPort}/view/${vid}?files=3,7`);
  assert.strictEqual(fResp.status, 200);
  const fHtml = await fResp.text();
  assert.ok(fHtml.includes('Showing ONLY cited media: #3, #7 (2 of 8)'));
  assert.ok(fHtml.includes('↩ Back to Sentence'), 'Focused viewer must surface exact Back to Sentence return control');
  assert.ok(fHtml.includes(`<img src="/media/${vid}/2"`), 'Cited image #3 (index 2) must load eagerly');
  assert.ok(fHtml.includes(`<img src="/media/${vid}/6"`), 'Cited image #7 (index 6) must load eagerly');
  assert.ok(fHtml.includes(`data-defer-src="/media/${vid}/0"`), 'Uncited image #1 (index 0) must defer src until Show All');
} finally {
  viewerSrv.close();
  mediaViewerStore.clear();
}

// 14.4 Hybrid L1 RAM + L2 MongoDB 48h TTL fallback & size cap protection
const fakeMongoDocs = new Map();
const mockViewerModel = {
  updateOne: async ({ viewerId }, { $set }) => { fakeMongoDocs.set(viewerId, $set); },
  findOne: ({ viewerId }) => ({ lean: async () => fakeMongoDocs.get(viewerId) || null }),
  deleteOne: async ({ viewerId }) => { fakeMongoDocs.delete(viewerId); }
};
const l2Id = storeMediaForViewer([{ type: 'image', data: Buffer.from('l2_test').toString('base64'), mimeType: 'image/jpeg', caption: 'L2 Page' }]);
const l2Entry = mediaViewerStore.get(l2Id);
l2Entry.profileText = '*Clinical Profile: L2 restored [#1].*';
const savedOk = await saveViewerEntryToMongo(l2Id, l2Entry, mockViewerModel);
assert.strictEqual(savedOk, true, 'Under-cap viewer entry must persist to L2 MongoDB');
const oversizedSkipped = await saveViewerEntryToMongo('too_big_id', { ...l2Entry, byteSize: MAX_MONGO_VIEWER_BYTES + 1 }, mockViewerModel);
assert.strictEqual(oversizedSkipped, false, 'Oversized entry > MAX_MONGO_VIEWER_BYTES must skip MongoDB persistence cleanly');
mediaViewerStore.clear(); // Simulate restart / RAM LRU eviction
const restored = await getViewerEntry(l2Id, mockViewerModel);
assert.strictEqual(restored.status, 'ok');
assert.strictEqual(restored.entry.profileText, '*Clinical Profile: L2 restored [#1].*');
assert.ok(mediaViewerStore.has(l2Id), 'Reading from L2 MongoDB must warm entry back into L1 RAM cache');
mediaViewerStore.clear();

// 14.5 Single-page (1 file) viewer scroll-to-image & back-to-sentence regression check
const singleVid = storeMediaForViewer([{
  type: 'image',
  data: Buffer.from('single_page_img').toString('base64'),
  mimeType: 'image/jpeg',
  caption: 'Single Referral Sheet'
}]);
const singleEntry = mediaViewerStore.get(singleVid);
singleEntry.profileText = '*Clinical Profile: First sentence without tag. Second sentence describing seizure episode. Third sentence requesting MRI Brain.*';
singleEntry.brief = 'H/o seizure, r/o structural lesion';
singleEntry.alerts = ['✍️ Unclear handwriting: dose 500mg vs 250mg'];

const singleSrv = http.createServer(app);
await new Promise(resolve => singleSrv.listen(0, resolve));
try {
  const sPort = singleSrv.address().port;
  const sResp = await fetch(`http://localhost:${sPort}/view/${singleVid}`);
  assert.strictEqual(sResp.status, 200);
  const sHtml = await sResp.text();
  assert.ok(sHtml.includes('id="media-1"'), 'Single-page viewer must render #media-1');
  assert.ok(sHtml.includes('Verify #1 ↗'), 'Single-page handwriting alert must offer Verify #1 ↗ even without [#1] tag');
  assert.ok(sHtml.includes('href="#media-1"'), 'Single-page claim links should fall back directly to #media-1 without server reload');
  assert.ok(sHtml.includes("window.getComputedStyle(banner).display !== 'none'"), 'focusMedia must check banner visibility before scrolling to banner vs #media-1');
  assert.ok(sHtml.includes('TOTAL_MEDIA > 1') && sHtml.includes('sessionStorage'), 'Single-page viewer must skip ?files=1 URL pollution and remember exact clicked claim');
  assert.strictEqual(sHtml.includes('class="claim-link active-claim"'), false, 'Default single-page viewer must not pre-highlight all sentences as active-claim');

  // Even if opened with ?files=1, single-page viewer must not show redundant subset banner or mark every sentence active
  const sqResp = await fetch(`http://localhost:${sPort}/view/${singleVid}?files=1`);
  assert.strictEqual(sqResp.status, 200);
  const sqHtml = await sqResp.text();
  assert.strictEqual(sqHtml.includes('class="claim-link active-claim"'), false, 'Single-page ?files=1 must not pre-highlight every sentence as active-claim');
  assert.strictEqual(sqHtml.includes('Showing ONLY cited media: #1 (1 of 1)'), false, 'Single-page ?files=1 must not show redundant 1-of-1 subset banner');
  assert.ok(sqHtml.includes('id="backToSourceFab" onclick="scrollBackToClicked()">↑ Profile</button>'), 'Single-page ?files=1 must keep default ↑ Profile label until a sentence is clicked');
} finally {
  singleSrv.close();
  mediaViewerStore.clear();
}

console.log('  ✅ PASS: Clean uncited WhatsApp layout, clickable viewer citations, single-page scroll/back fix, 48h L2 Mongo fallback & size-cap verified.');

// ----------------------------------------------------
// Test 15: Command & Reply Removal + Source Group Silence + 60s DM Auto-Reply
// ----------------------------------------------------
console.log('\nTest 15: Legacy Commands Removed, Strict Source Silence & 60s DM Auto-Process');
const origGroupsT15 = { ...CONFIG.GROUPS };
CONFIG.GROUPS.CT_SOURCE = '120363000000000001@g.us';
CONFIG.GROUPS.CT_TARGET = '120363000000000002@g.us';
CONFIG.GROUPS.MRI_SOURCE = '120363000000000003@g.us';
CONFIG.GROUPS.MRI_TARGET = '120363000000000004@g.us';

assert.strictEqual(CONFIG.DM_PROCESS_DELAY_MS, 60000, 'DM auto-process debounce delay must be 60s');
assert.strictEqual(CONFIG.AUTO_PROCESS_DELAY_MS, 60000, 'Auto-group debounce delay must be 60s');
assert.strictEqual(CONFIG.COMMANDS, undefined, 'Legacy CONFIG.COMMANDS must be removed');
assert.strictEqual(isSourceGroupChat(CONFIG.GROUPS.CT_SOURCE), true);
assert.strictEqual(isSourceGroupChat(CONFIG.GROUPS.CT_TARGET), false);

const t15Sent = [];
const t15Sock = {
  user: { id: '910000000000:1@s.whatsapp.net' },
  sendMessage: async (jid, content) => {
    t15Sent.push({ jid, text: content?.text || '' });
    return { key: { id: `t15_msg_${t15Sent.length}` } };
  }
};
setMockSock(t15Sock);
setGenerateGeminiContentMock(async () => {
  return `*Clinical Profile: 45-year-old presenting with acute severe headache since morning.*\n\n<<JSON>>{"mrn":"NA","age":"45","sex":"M","study":"CT Brain","brief":"Acute headache","illegible_fields":[]}<<JSON>>`;
});

try {
  chatMediaBuffers.clear();

  // 15.1 Legacy commands & quoted replies in CT_SOURCE must produce ZERO replies to CT_SOURCE
  const sourceSender = '919111111111@s.whatsapp.net';
  for (const cmdText of ['help', '?', 'clear', 'status', 'ping', '.', '..', '.1', '..2']) {
    await handleMessage(t15Sock, {
      key: { remoteJid: CONFIG.GROUPS.CT_SOURCE, participant: sourceSender, id: `src_cmd_${cmdText}` },
      pushName: 'Source Tech',
      message: { conversation: cmdText }
    });
  }
  await handleMessage(t15Sock, {
    key: { remoteJid: CONFIG.GROUPS.CT_SOURCE, participant: sourceSender, id: 'src_reply_1' },
    pushName: 'Source Tech',
    message: {
      extendedTextMessage: {
        text: 'What does this scan show?',
        contextInfo: { stanzaId: 'any_bot_msg_id', participant: '910000000000@s.whatsapp.net' }
      }
    }
  });
  assert.strictEqual(t15Sent.length, 0, 'CT_SOURCE commands and replies must NEVER trigger immediate bot replies');
  assert.strictEqual(chatMediaBuffers.get(CONFIG.GROUPS.CT_SOURCE)?.get(sourceSender)?.length, 6, 'Dot triggers (. / .. / .1 / ..2) must be ignored silently while non-command notes buffer normally');
  clearUserTimeout(CONFIG.GROUPS.CT_SOURCE, sourceSender);
  chatMediaBuffers.clear();

  // 15.2 Clinical note in CT_SOURCE + flush forwards ONLY to CT_TARGET, NEVER CT_SOURCE
  clearUserTimeout(CONFIG.GROUPS.CT_SOURCE, sourceSender);
  await handleMessage(t15Sock, {
    key: { remoteJid: CONFIG.GROUPS.CT_SOURCE, participant: sourceSender, id: 'src_note_1' },
    pushName: 'Source Tech',
    message: { conversation: '45M headache for 6 hours, r/o SAH' }
  });
  clearUserTimeout(CONFIG.GROUPS.CT_SOURCE, sourceSender);
  await flushUserBufferAndProcess(CONFIG.GROUPS.CT_SOURCE, sourceSender, 'Source Tech');
  assert.strictEqual(t15Sent.some(m => m.jid === CONFIG.GROUPS.CT_SOURCE), false, 'Bot must NEVER send any message into CT_SOURCE');
  assert.strictEqual(t15Sent.filter(m => m.jid === CONFIG.GROUPS.CT_TARGET).length, 1, 'Buffered clinical note in CT_SOURCE must forward to CT_TARGET');

  // 15.3 Target Group plain text (help/chatter) must be ignored cleanly
  const targetSentBefore = t15Sent.length;
  await handleMessage(t15Sock, {
    key: { remoteJid: CONFIG.GROUPS.MRI_TARGET, participant: sourceSender, id: 'tgt_txt_1' },
    pushName: 'Doctor',
    message: { conversation: 'help check patient now' }
  });
  assert.strictEqual(t15Sent.length, targetSentBefore, 'MRI_TARGET plain text must never trigger bot messages');
  assert.strictEqual(chatMediaBuffers.get(CONFIG.GROUPS.MRI_TARGET)?.size || 0, 0, 'MRI_TARGET plain text must not buffer');

  // 15.4 Direct Message (DM) buffers text/commands with 60s wait (0 instant replies) & flushes Clinical Profile to DM
  t15Sent.length = 0;
  const dmJid = '919222222222@s.whatsapp.net';
  await handleMessage(t15Sock, {
    key: { remoteJid: dmJid, id: 'dm_msg_1' },
    pushName: 'Clinician DM',
    message: { conversation: 'help' }
  });
  await handleMessage(t15Sock, {
    key: { remoteJid: dmJid, id: 'dm_msg_2' },
    pushName: 'Clinician DM',
    message: { conversation: 'Patient has severe headache since morning.' }
  });
  assert.strictEqual(t15Sent.length, 0, 'DM must wait during 60s buffer window and never fire instant command replies');
  assert.strictEqual(chatMediaBuffers.get(dmJid)?.get(dmJid)?.length, 2, 'DM must buffer incoming messages before auto-processing');
  clearUserTimeout(dmJid, dmJid);
  await flushUserBufferAndProcess(dmJid, dmJid, 'Clinician DM');
  assert.strictEqual(t15Sent.length, 2, 'DM flush must send generated Clinical Profile batches back to sender');
  assert.ok(t15Sent.every(m => m.jid === dmJid), 'Every DM response must target the DM sender');
  assert.ok(t15Sent.every(m => m.text.includes('*Clinical Profile:')), 'Every DM response must contain Clinical Profile');

  // 15.5 processMedia hard safety guard blocks source group errors even on AI failure
  t15Sent.length = 0;
  setGenerateGeminiContentMock(async () => { throw new Error('Simulated overload'); });
  await processMedia(t15Sock, CONFIG.GROUPS.CT_SOURCE, [{ type: 'text', content: 'test', sender: 'Tech' }], sourceSender, 'Tech', 3, CONFIG.GROUPS.CT_SOURCE, 1);
  assert.strictEqual(t15Sent.length, 0, 'processMedia must NEVER send error messages into CT_SOURCE');
  console.log('  ✅ PASS: Legacy commands/replies removed, strict source-group silence verified, and 60s DM auto-processing verified.');
} finally {
  Object.assign(CONFIG.GROUPS, origGroupsT15);
  chatMediaBuffers.clear();
  setGenerateGeminiContentMock(null);
  setMockSock(null);
}

console.log('\n--------------------------------------------------');
console.log('Summary: All 15 Test Suites Passed Successfully!');
console.log('--------------------------------------------------\n');
