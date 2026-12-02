/**
 * 24/7 Render Failover & Uptime Manager (Self-Sustaining 5-Account Fleet)
 *
 * Logic:
 * 1. Checks all 5 Render accounts and ALL services on each owner account.
 * 2. Enforces single-bot mutual exclusivity AND keeps non-bot sibling services suspended.
 * 3. Measures owner-wide month-to-date outbound bandwidth (5 GB cap) & runtime hours (750h cap).
 * 4. Ranks standby candidates by lowest bandwidth + hours + least-recently-used (5-way round-robin).
 * 5. Rotates proactively at TOUR_ROTATION_DAYS (default 5d) or >= 3.8 GB bandwidth or >= 650h.
 * 6. Preserves unpaired awaitingQR services (Express + MongoDB healthy) without 15-min ping-pong builds.
 * 7. Skips triggerDeploy() when target already has the latest main commit live.
 * 8. Updates cron-job.org keep-alive (/health) & watchdog dispatchers only on diff.
 */

import path from 'path';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';

let CRON_JOB_API_KEY = (process.env.CRON_JOB_API_KEY || '').trim();
const CRON_JOB_ID = (process.env.CRON_JOB_ID || '').trim() || '7156467';
const CRON_JOB_WATCHDOG_ID = (process.env.CRON_JOB_WATCHDOG_ID || '').trim() || '8538883';
const GITHUB_TOKEN = (process.env.GITHUB_TOKEN || process.env.GH_TOKEN || '').trim();
const WATCHDOG_GITHUB_PAT = (process.env.WATCHDOG_GITHUB_PAT || process.env.GH_PAT || '').trim();
const GITHUB_REPO = (process.env.GITHUB_REPOSITORY || '').trim() || 'medicoforever/whatsapp-patient-bot';
const TOUR_ROTATION_DAYS = parseFloat(process.env.TOUR_ROTATION_DAYS || '5');
const BANDWIDTH_LIMIT_MB = parseFloat(process.env.RENDER_BANDWIDTH_LIMIT_MB || '5120');
const BANDWIDTH_ROTATION_THRESHOLD_MB = parseFloat(process.env.RENDER_BANDWIDTH_ROTATION_MB || '3891');
const BANDWIDTH_HARD_SKIP_MB = parseFloat(process.env.RENDER_BANDWIDTH_HARD_SKIP_MB || '4800');
const HOURS_ROTATION_THRESHOLD = parseFloat(process.env.RENDER_HOURS_ROTATION_THRESHOLD || '650');
const HOURS_HARD_SKIP = parseFloat(process.env.RENDER_HOURS_HARD_SKIP || '720');

const RENDER_ACCOUNTS = [
  {
    name: 'medicoforever003',
    envKey: 'FAILOVER_RENDER_KEY_003',
    apiKey: (process.env.RENDER_API_KEY_003 || process.env.FAILOVER_RENDER_KEY_003 || process.env.RENDER_API_KEY_4 || '').trim(),
    serviceId: (process.env.RENDER_SERVICE_ID_003 || process.env.RENDER_SERVICE_ID_4 || '').trim() || 'srv-da46e0fqj5pc73bdboqg',
    url: 'https://whatsapp-patient-bot-zcmf.onrender.com'
  },
  {
    name: 'medicoforever008',
    envKey: 'FAILOVER_RENDER_KEY_008',
    apiKey: (process.env.RENDER_API_KEY_008 || process.env.FAILOVER_RENDER_KEY_008 || process.env.RENDER_API_KEY_1 || '').trim(),
    serviceId: (process.env.RENDER_SERVICE_ID_008 || process.env.RENDER_SERVICE_ID_1 || '').trim() || 'srv-daa4ugpf2nfc739834v0',
    url: 'https://whatsapp-patient-bot-f9lc.onrender.com'
  },
  {
    name: 'medicoforever002',
    envKey: 'FAILOVER_RENDER_KEY_002',
    apiKey: (process.env.RENDER_API_KEY_002 || process.env.FAILOVER_RENDER_KEY_002 || process.env.RENDER_API_KEY_2 || '').trim(),
    serviceId: (process.env.RENDER_SERVICE_ID_002 || process.env.RENDER_SERVICE_ID_2 || '').trim() || 'srv-d5jatbq4d50c73fpbgcg',
    url: 'https://whatsapp-patient-bot.onrender.com'
  },
  {
    name: 'raddoc1996',
    envKey: 'FAILOVER_RENDER_KEY_RADDOC',
    apiKey: (process.env.RENDER_API_KEY_RADDOC || process.env.FAILOVER_RENDER_KEY_RADDOC || process.env.RENDER_API_KEY_3 || '').trim(),
    serviceId: (process.env.RENDER_SERVICE_ID_RADDOC || process.env.RENDER_SERVICE_ID_3 || '').trim() || 'srv-d9uvkuvavr4c73bljb10',
    url: 'https://whatsapp-patient-bot-b4tl.onrender.com'
  },
  {
    name: 'medicoforever006',
    envKey: 'FAILOVER_RENDER_KEY_006',
    apiKey: (process.env.RENDER_API_KEY_006 || process.env.FAILOVER_RENDER_KEY_006 || process.env.RENDER_API_KEY_5 || '').trim(),
    serviceId: (process.env.RENDER_SERVICE_ID_006 || process.env.RENDER_SERVICE_ID_5 || '').trim() || 'srv-dbafg0e1egvs73agvsk0',
    url: 'https://whatsapp-patient-bot-pmfg.onrender.com'
  }
];

const MASTER_ENV_CONFIG = {
  NODE_VERSION: '20.10.0',
  MONGODB_URI: (process.env.MONGODB_URI || '').trim(),
  GROUP_MRI_TARGET: (process.env.GROUP_MRI_TARGET || '').trim() || '120363424585068867@g.us',
  GROUP_MRI_SOURCE: (process.env.GROUP_MRI_SOURCE || '').trim() || '120363047547742844@g.us',
  GROUP_CT_TARGET: (process.env.GROUP_CT_TARGET || '').trim() || '120363425099016220@g.us',
  GROUP_CT_SOURCE: (process.env.GROUP_CT_SOURCE || '').trim() || '919442508568-1594612808@g.us',
  ALLOWED_GROUP_ID: (process.env.ALLOWED_GROUP_ID || '').trim() || '120363405051771143@g.us',
  GEMINI_API_KEYS: (process.env.GEMINI_API_KEYS || '').trim()
};

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function getMonthStartIso(now = new Date()) {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1, 0, 0, 0, 0)).toISOString();
}

function sumBandwidthMb(metricsArray) {
  if (!Array.isArray(metricsArray)) return 0;
  let totalMb = 0;
  for (const series of metricsArray) {
    const unit = (series?.unit || 'mb').toLowerCase();
    const values = Array.isArray(series?.values) ? series.values : [];
    for (const pt of values) {
      const val = Number(pt?.value);
      if (!Number.isFinite(val) || val <= 0) continue;
      if (unit === 'gb') totalMb += val * 1024;
      else if (unit === 'kb') totalMb += val / 1024;
      else if (unit === 'b' || unit === 'bytes') totalMb += val / (1024 * 1024);
      else totalMb += val;
    }
  }
  return totalMb;
}

function calculateRuntimeHoursFromEvents(events, isCurrentlyActive, monthStartMs, nowMs = Date.now(), reachedMonthStart = true) {
  const normalized = (Array.isArray(events) ? events : [])
    .map(item => item?.event || item)
    .filter(ev => ev && ev.timestamp && (ev.type === 'service_resumed' || ev.type === 'service_suspended'))
    .map(ev => ({ type: ev.type, ts: Date.parse(ev.timestamp) }))
    .filter(ev => !Number.isNaN(ev.ts))
    .sort((a, b) => a.ts - b.ts);

  let activeStart = null;
  let totalMs = 0;
  let currentRunStartMs = null;
  let lastSuspendedMs = 0;

  // Determine state entering monthStartMs using prior events before monthStartMs
  for (const ev of normalized) {
    if (ev.ts >= monthStartMs) break;
    if (ev.type === 'service_resumed') {
      activeStart = monthStartMs;
      currentRunStartMs = ev.ts;
    } else if (ev.type === 'service_suspended') {
      activeStart = null;
      lastSuspendedMs = ev.ts;
    }
  }

  const inMonth = normalized.filter(ev => ev.ts >= monthStartMs && ev.ts <= nowMs);

  // Only infer activeStart = monthStartMs when event history actually reached monthStartMs (never on truncated pages)
  if (reachedMonthStart && activeStart === null && inMonth.length > 0 && inMonth[0].type === 'service_suspended') {
    activeStart = monthStartMs;
    currentRunStartMs = monthStartMs;
  }

  for (const ev of inMonth) {
    if (ev.type === 'service_resumed') {
      if (activeStart === null) {
        activeStart = ev.ts;
      }
      currentRunStartMs = ev.ts;
    } else if (ev.type === 'service_suspended') {
      if (activeStart !== null && ev.ts > activeStart) {
        totalMs += (ev.ts - activeStart);
      }
      activeStart = null;
      lastSuspendedMs = ev.ts;
    }
  }

  if (isCurrentlyActive) {
    const start = activeStart !== null ? activeStart : (inMonth.length === 0 ? monthStartMs : null);
    if (start !== null && nowMs > start) {
      totalMs += (nowMs - start);
      if (!currentRunStartMs) currentRunStartMs = start;
    }
  } else {
    currentRunStartMs = null;
  }

  return {
    runtimeHours: totalMs / 3600000,
    currentRunStartMs,
    lastSuspendedMs
  };
}

function classifyHealthResponse(json) {
  if (!json || typeof json !== 'object') {
    return { ok: false, awaitingQR: false, reason: 'invalid_health_payload' };
  }
  if (json.connected === true) {
    return { ok: true, awaitingQR: false, reason: 'healthy' };
  }
  const hasMongo = json.mongoConnected === true;
  const isRunning = json.status === 'running';
  const explicitQr = json.awaitingQR === true;
  const inferredQr = json.awaitingQR === undefined && !json.botUser && (json.uptime || 0) >= 60;
  if (isRunning && hasMongo && (explicitQr || inferredQr)) {
    return { ok: true, awaitingQR: true, reason: 'awaiting_qr_scan' };
  }
  return { ok: false, awaitingQR: false, reason: 'socket_disconnected' };
}

function shouldRotateActiveService({ tourDays = 0, bandwidthMb = 0, runtimeHours = 0, hasStandby = false, bestStandby = null }) {
  if (!hasStandby) {
    return { rotate: false, reason: 'no_standby_available' };
  }
  if (bandwidthMb >= BANDWIDTH_ROTATION_THRESHOLD_MB) {
    if (bestStandby) {
      const standbyBw = bestStandby.bandwidthMb ?? 0;
      const meaningfullyLower = standbyBw < BANDWIDTH_ROTATION_THRESHOLD_MB - 300 || (bandwidthMb - standbyBw) >= 400;
      if (!meaningfullyLower) {
        return { rotate: false, reason: 'all_accounts_near_bandwidth_cap' };
      }
    }
    return { rotate: true, reason: `bandwidth_threshold (${bandwidthMb.toFixed(1)} MB >= ${BANDWIDTH_ROTATION_THRESHOLD_MB} MB)` };
  }
  if (runtimeHours >= HOURS_ROTATION_THRESHOLD) {
    if (bestStandby && (runtimeHours - (bestStandby.runtimeHours ?? 0)) < 24) {
      return { rotate: false, reason: 'all_accounts_near_hours_cap' };
    }
    return { rotate: true, reason: `hours_threshold (${runtimeHours.toFixed(1)}h >= ${HOURS_ROTATION_THRESHOLD}h)` };
  }
  if (tourDays >= TOUR_ROTATION_DAYS) {
    if (bestStandby && (bestStandby.bandwidthMb ?? 0) >= BANDWIDTH_HARD_SKIP_MB) {
      return { rotate: false, reason: 'standby_near_hard_bandwidth_cap' };
    }
    return { rotate: true, reason: `tour_days_elapsed (${tourDays.toFixed(2)}d >= ${TOUR_ROTATION_DAYS}d)` };
  }
  return { rotate: false, reason: 'within_budget' };
}

function selectBestStandbyCandidate(entries, activeServiceId = null) {
  const candidates = (Array.isArray(entries) ? entries : []).filter(e =>
    e &&
    !e.isBillingSuspended &&
    e.state !== 'UNREACHABLE' &&
    (!activeServiceId || e.account?.serviceId !== activeServiceId)
  );
  if (candidates.length === 0) return null;

  const safePool = candidates.filter(e =>
    (e.bandwidthMb ?? 0) < BANDWIDTH_HARD_SKIP_MB &&
    (e.runtimeHours ?? 0) < HOURS_HARD_SKIP
  );
  const pool = safePool.length > 0 ? safePool : candidates;

  const sorted = [...pool].sort((a, b) => {
    const bwBucketA = Math.floor((a.bandwidthMb ?? 0) / 25);
    const bwBucketB = Math.floor((b.bandwidthMb ?? 0) / 25);
    if (bwBucketA !== bwBucketB) return bwBucketA - bwBucketB;

    const hrsA = a.runtimeHours ?? 0;
    const hrsB = b.runtimeHours ?? 0;
    if (Math.abs(hrsA - hrsB) >= 0.25) return hrsA - hrsB;

    const lastA = a.lastUsedMs ?? 0;
    const lastB = b.lastUsedMs ?? 0;
    if (lastA !== lastB) return lastA - lastB;

    return (a.siblingCount ?? 0) - (b.siblingCount ?? 0);
  });

  return sorted[0];
}

function needsDeployForCommit(recentDeploys, headSha) {
  if (!Array.isArray(recentDeploys) || recentDeploys.length === 0) {
    return { needed: true, reason: 'no_deploys_found' };
  }
  const latest = recentDeploys[0];
  const inProgressStatuses = new Set(['created', 'build_in_progress', 'update_in_progress', 'pre_deploy_in_progress']);
  const latestCommit = latest?.commit?.id || null;

  if (inProgressStatuses.has(latest?.status) && (!headSha || !latestCommit || latestCommit === headSha)) {
    return { needed: false, reason: 'deploy_already_in_progress' };
  }
  if (headSha && latest?.status === 'live' && latestCommit === headSha) {
    return { needed: false, reason: 'already_on_latest_commit' };
  }
  if (!headSha && latest?.status === 'live') {
    return { needed: false, reason: 'already_live_head_unavailable' };
  }
  if (hasRecentDeployWithinMinutes(recentDeploys, 30) && (!headSha || latestCommit === headSha)) {
    return { needed: false, reason: 'recent_deploy_cooldown' };
  }
  return { needed: true, reason: headSha ? 'commit_mismatch_or_not_live' : 'latest_deploy_not_live' };
}

async function getAccountEnvVars(account) {
  if (!account.apiKey || !account.serviceId) return null;
  try {
    const res = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}/env-vars`, {
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Accept': 'application/json'
      }
    });
    if (res.ok) {
      const data = await res.json();
      const map = new Map();
      if (Array.isArray(data)) {
        for (const item of data) {
          const k = item.envVar?.key || item.key;
          const v = item.envVar?.value ?? item.value ?? '';
          if (k) map.set(k, v);
        }
      }
      return map;
    }
  } catch (err) {
    console.warn(`[Failover] Failed fetching env vars for ${account.name}: ${err.message}`);
  }
  return null;
}

async function prepareAccountEnvVars(account, masterConfig = null, tourStartIso = null, existingMapOverride = null) {
  if (!account.apiKey || !account.serviceId) {
    return { synced: false, updated: false, reason: 'missing_credentials' };
  }

  const existingMap = existingMapOverride || await getAccountEnvVars(account);
  if (!existingMap) {
    return { synced: false, updated: false, reason: 'failed_to_fetch_existing_vars' };
  }

  const missingOrEmpty = [];
  if (masterConfig) {
    for (const key of Object.keys(masterConfig)) {
      const existingVal = existingMap.get(key);
      if (existingVal === undefined || existingVal === null || existingVal === '') {
        if (masterConfig[key]) {
          missingOrEmpty.push(key);
        }
      }
    }
  }

  const needsTourUpdate = Boolean(tourStartIso && existingMap.get('ACTIVE_TOUR_START') !== tourStartIso);
  if (missingOrEmpty.length === 0 && !needsTourUpdate) {
    return { synced: true, updated: false, missingCount: 0, envMap: existingMap };
  }

  const nextMap = new Map(existingMap);
  for (const key of missingOrEmpty) {
    nextMap.set(key, masterConfig[key] || '');
  }
  if (needsTourUpdate) {
    nextMap.set('ACTIVE_TOUR_START', tourStartIso);
  }

  const mergedPayload = Array.from(nextMap.entries()).map(([key, value]) => ({ key, value }));

  try {
    const putRes = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}/env-vars`, {
      method: 'PUT',
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Accept': 'application/json',
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(mergedPayload)
    });

    if (putRes.ok) {
      if (missingOrEmpty.length > 0) {
        console.log(`[Failover] ✅ Injected ${missingOrEmpty.length} missing environment variable(s) into ${account.name}.`);
      }
      return { synced: true, updated: true, missingCount: missingOrEmpty.length, injected: missingOrEmpty, envMap: nextMap };
    }
    const errText = await putRes.text();
    console.error(`[Failover] ❌ Failed updating env vars on ${account.name}: HTTP ${putRes.status} - ${errText}`);
    return { synced: false, updated: false, reason: `put_error_${putRes.status}` };
  } catch (err) {
    console.error(`[Failover] Error pushing env vars to ${account.name}:`, err.message);
    return { synced: false, updated: false, reason: err.message };
  }
}

async function setAccountTourStart(account, isoTimestamp) {
  const res = await prepareAccountEnvVars(account, null, isoTimestamp);
  return res.synced;
}

async function getActiveTourDays(account, service, uptimeSeconds = 0, currentRunStartMs = null, existingEnvMap = null) {
  try {
    const envMap = existingEnvMap || await getAccountEnvVars(account);
    const tourStartStr = envMap?.get('ACTIVE_TOUR_START');
    if (tourStartStr) {
      const tourStartMs = Date.parse(tourStartStr);
      if (!isNaN(tourStartMs) && tourStartMs > 0 && tourStartMs <= Date.now()) {
        return (Date.now() - tourStartMs) / (1000 * 60 * 60 * 24);
      }
    }

    if (currentRunStartMs && currentRunStartMs > 0 && currentRunStartMs <= Date.now()) {
      return (Date.now() - currentRunStartMs) / (1000 * 60 * 60 * 24);
    }

    return (uptimeSeconds || 0) / (60 * 60 * 24);
  } catch (err) {
    console.warn(`[Failover] Warning: could not parse tour start for ${account.name}: ${err.message}`);
    return (uptimeSeconds || 0) / (60 * 60 * 24);
  }
}

function hydrateSecretsFromEnvMap(envMap) {
  if (!envMap || typeof envMap.get !== 'function') return 0;
  let hydrated = 0;
  if (!CRON_JOB_API_KEY) {
    const val = (envMap.get('CRON_JOB_API_KEY') || '').trim();
    if (val) {
      CRON_JOB_API_KEY = val;
      hydrated++;
    }
  }
  for (const acc of RENDER_ACCOUNTS) {
    if (!acc.apiKey && acc.envKey) {
      const val = (envMap.get(acc.envKey) || '').trim();
      if (val) {
        acc.apiKey = val;
        hydrated++;
      }
    }
  }
  return hydrated;
}

async function resolveFleetSecrets(prefetchedEnvMaps = new Map()) {
  if (CRON_JOB_API_KEY && RENDER_ACCOUNTS.every(a => Boolean(a.apiKey))) {
    return prefetchedEnvMaps;
  }
  for (const acc of RENDER_ACCOUNTS) {
    if (!acc.apiKey || !acc.serviceId) continue;
    try {
      const map = prefetchedEnvMaps.get(acc.serviceId) || await getAccountEnvVars(acc);
      if (map && map.size >= 1) {
        prefetchedEnvMaps.set(acc.serviceId, map);
        hydrateSecretsFromEnvMap(map);
        if (CRON_JOB_API_KEY && RENDER_ACCOUNTS.every(a => Boolean(a.apiKey))) break;
      }
    } catch (_) {}
  }
  return prefetchedEnvMaps;
}

async function resolveMasterEnvConfig(prefetchedEnvMaps = null) {
  const master = { ...MASTER_ENV_CONFIG };

  for (const key of Object.keys(master)) {
    if (process.env[key] && process.env[key].trim()) {
      master[key] = process.env[key].trim();
    }
  }

  const missingKeys = Object.keys(master).filter(k => !master[k]);
  if (missingKeys.length === 0) {
    return master;
  }

  for (const acc of RENDER_ACCOUNTS) {
    if (!acc.apiKey || !acc.serviceId) continue;
    try {
      const map = prefetchedEnvMaps?.get(acc.serviceId) || await getAccountEnvVars(acc);
      if (map && map.size >= 1) {
        if (prefetchedEnvMaps) prefetchedEnvMaps.set(acc.serviceId, map);
        hydrateSecretsFromEnvMap(map);
        for (const k of missingKeys) {
          const val = map.get(k);
          if (val && !master[k]) {
            master[k] = val;
          }
        }
        if (Object.keys(master).every(k => Boolean(master[k]))) break;
      }
    } catch (_) {}
  }

  return master;
}

async function syncAccountEnvVars(account, masterConfig) {
  return await prepareAccountEnvVars(account, masterConfig, null);
}

async function getRecentDeploys(account, limit = 5) {
  if (!account.apiKey || !account.serviceId) return [];
  try {
    const res = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}/deploys?limit=${limit}`, {
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Accept': 'application/json'
      }
    });
    if (res.ok) {
      const data = await res.json();
      return Array.isArray(data) ? data.map(item => item.deploy || item) : [];
    }
  } catch (err) {
    console.warn(`[Failover] Failed fetching deploys for ${account.name}: ${err.message}`);
  }
  return [];
}

function hasRecentDeployWithinMinutes(deploys, minutes = 30) {
  if (!Array.isArray(deploys) || deploys.length === 0) return false;
  const cutoff = Date.now() - (minutes * 60 * 1000);
  for (const dep of deploys) {
    const timestampStr = dep.createdAt || dep.startedAt;
    if (timestampStr) {
      const t = new Date(timestampStr).getTime();
      if (!isNaN(t) && t > cutoff) {
        return true;
      }
    }
  }
  return false;
}

async function getMainHeadSha(githubToken = GITHUB_TOKEN) {
  if (process.env.GITHUB_SHA && process.env.GITHUB_REF === 'refs/heads/main') {
    return process.env.GITHUB_SHA;
  }
  try {
    const headers = {
      'Accept': 'application/vnd.github.v3+json',
      'User-Agent': 'render-failover-manager'
    };
    if (githubToken) {
      headers['Authorization'] = `Bearer ${githubToken}`;
    }
    const res = await fetchWithTimeout(`https://api.github.com/repos/${GITHUB_REPO}/commits/main`, { headers }, 10000);
    if (res.ok) {
      const data = await res.json();
      if (data?.sha) return data.sha;
    }
  } catch (err) {
    console.warn(`[Failover] Could not fetch main HEAD SHA via GitHub API: ${err.message}`);
  }
  try {
    const sha = execSync('git rev-parse HEAD', { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    if (/^[0-9a-f]{40}$/i.test(sha)) return sha;
  } catch (_) {}
  return null;
}

async function getAccountFleetStatus(account) {
  if (!account.apiKey) {
    console.warn(`[Failover] Warning: No API key provided for ${account.name}.`);
    return { botService: null, allServices: [] };
  }

  try {
    const res = await fetchWithTimeout(`https://api.render.com/v1/services?limit=50`, {
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Accept': 'application/json'
      }
    });
    if (res.ok) {
      const raw = await res.json();
      const allServices = (Array.isArray(raw) ? raw : []).map(item => item.service || item);
      const botService =
        allServices.find(s => s.id === account.serviceId) ||
        allServices.find(s =>
          (s.name && s.name.toLowerCase().includes('whatsapp-patient-bot')) ||
          (s.serviceDetails?.url && s.serviceDetails.url.toLowerCase().includes('whatsapp-patient-bot'))
        ) ||
        allServices[0] ||
        null;

      if (botService) {
        account.serviceId = botService.id;
        if (botService.serviceDetails?.url) {
          account.url = botService.serviceDetails.url;
        }
      }
      return { botService, allServices };
    }
  } catch (err) {
    console.warn(`[Failover] Fleet listing failed for ${account.name}: ${err.message}. Falling back to direct ID check...`);
  }

  if (account.serviceId) {
    try {
      const res = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}`, {
        headers: {
          'Authorization': `Bearer ${account.apiKey}`,
          'Accept': 'application/json'
        }
      });
      if (res.ok) {
        const data = await res.json();
        if (data.serviceDetails?.url) {
          account.url = data.serviceDetails.url;
        }
        return { botService: data, allServices: [data] };
      }
    } catch (err) {
      console.warn(`[Failover] Direct service check failed for ${account.name}: ${err.message}`);
    }
  }

  return { botService: null, allServices: [] };
}

async function getServiceStatus(account) {
  const { botService } = await getAccountFleetStatus(account);
  return botService;
}

async function suspendServiceById(apiKey, serviceId, label) {
  if (!apiKey || !serviceId) return false;
  try {
    console.log(`[Failover] 💤 Suspending service ${label} (${serviceId})...`);
    const res = await fetchWithTimeout(`https://api.render.com/v1/services/${serviceId}/suspend`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Accept': 'application/json'
      }
    });
    return res.ok;
  } catch (err) {
    console.error(`[Failover] Error suspending ${label}:`, err.message);
    return false;
  }
}

async function suspendSiblingServices(account, allServices, botServiceId) {
  const siblings = (Array.isArray(allServices) ? allServices : []).filter(s => s.id && s.id !== botServiceId);
  let suspendedCount = 0;
  for (const sibling of siblings) {
    if (sibling.suspended !== 'suspended') {
      const ok = await suspendServiceById(account.apiKey, sibling.id, `${account.name}/${sibling.name || sibling.id}`);
      if (ok) suspendedCount++;
    }
  }
  return { siblingCount: siblings.length, suspendedCount };
}

async function getAccountMonthlyUsage(account, allServices, botServiceId, now = new Date()) {
  const services = Array.isArray(allServices) && allServices.length > 0
    ? allServices
    : (botServiceId ? [{ id: botServiceId, suspended: 'suspended' }] : []);
  const monthStartIso = getMonthStartIso(now);
  const monthStartMs = Date.parse(monthStartIso);
  const nowIso = now.toISOString();
  const nowMs = now.getTime();
  const headers = {
    'Authorization': `Bearer ${account.apiKey}`,
    'Accept': 'application/json'
  };

  let bandwidthMb = 0;
  const serviceIds = services.map(s => s.id).filter(Boolean);
  if (serviceIds.length > 0) {
    try {
      const bwUrl = `https://api.render.com/v1/metrics/bandwidth?resource=${encodeURIComponent(serviceIds.join(','))}&startTime=${encodeURIComponent(monthStartIso)}&endTime=${encodeURIComponent(nowIso)}`;
      const bwRes = await fetchWithTimeout(bwUrl, { headers });
      if (bwRes.ok) {
        const bwJson = await bwRes.json();
        bandwidthMb = sumBandwidthMb(bwJson);
      }
    } catch (err) {
      console.warn(`[Failover] Failed fetching bandwidth for ${account.name}: ${err.message}`);
    }
  }

  let runtimeHours = 0;
  let currentRunStartMs = null;
  let lastSuspendedMs = 0;

  for (const svc of services) {
    try {
      const evAll = [];
      let cursor = '';
      let reachedMonthStart = false;
      const maxPages = 25;

      for (let page = 0; page < maxPages; page++) {
        const url = `https://api.render.com/v1/services/${svc.id}/events?limit=100` + (cursor ? `&cursor=${encodeURIComponent(cursor)}` : '');
        const evRes = await fetchWithTimeout(url, { headers });
        if (!evRes.ok) break;
        const pageData = await evRes.json();
        if (!Array.isArray(pageData) || pageData.length === 0) {
          reachedMonthStart = true;
          break;
        }
        evAll.push(...pageData);
        const last = pageData[pageData.length - 1];
        const oldestTs = Date.parse((last?.event || last)?.timestamp || '');
        cursor = last?.cursor || '';
        if ((!Number.isNaN(oldestTs) && oldestTs < monthStartMs) || !cursor || pageData.length < 100) {
          reachedMonthStart = true;
          break;
        }
      }

      if (evAll.length > 0) {
        const isSvcActive = svc.suspended !== 'suspended';
        const calc = calculateRuntimeHoursFromEvents(evAll, isSvcActive, monthStartMs, nowMs, reachedMonthStart);
        runtimeHours += calc.runtimeHours;
        if (svc.id === botServiceId) {
          currentRunStartMs = calc.currentRunStartMs;
          lastSuspendedMs = calc.lastSuspendedMs;
        }
      }
    } catch (err) {
      console.warn(`[Failover] Failed fetching events for ${account.name}/${svc.name || svc.id}: ${err.message}`);
    }
  }

  return { bandwidthMb, runtimeHours, currentRunStartMs, lastSuspendedMs };
}

async function resumeService(account) {
  if (!account.apiKey || !account.serviceId) return false;
  try {
    console.log(`[Failover] Resuming service ${account.serviceId} on ${account.name}...`);
    const res = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}/resume`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Accept': 'application/json'
      }
    });
    if (res.ok) {
      console.log(`[Failover] ✅ Resume accepted for ${account.name}`);
      return true;
    }
    const errText = await res.text();
    console.warn(`[Failover] Resume failed for ${account.name}: HTTP ${res.status} - ${errText}`);
    return false;
  } catch (err) {
    console.error(`[Failover] Error resuming ${account.name}:`, err.message);
    return false;
  }
}

async function suspendService(account) {
  return await suspendServiceById(account.apiKey, account.serviceId, account.name);
}

async function triggerDeploy(account) {
  if (!account.apiKey || !account.serviceId) return false;
  try {
    console.log(`[Failover] 🚀 Triggering deployment on ${account.name} (${account.serviceId}) to apply latest main commit...`);
    const res = await fetchWithTimeout(`https://api.render.com/v1/services/${account.serviceId}/deploys`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${account.apiKey}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ clearCache: 'do_not_clear' })
    });
    if (res.ok) {
      const data = await res.json();
      console.log(`[Failover] ✅ Deploy triggered successfully: ID=${data.id}, status=${data.status}`);
      return true;
    }
    const errText = await res.text();
    console.error(`[Failover] Failed to trigger deploy on ${account.name}: HTTP ${res.status} - ${errText}`);
    return false;
  } catch (err) {
    console.error(`[Failover] Error triggering deploy on ${account.name}:`, err.message);
    return false;
  }
}

async function deployIfNeeded(account, headSha, recentDeploysOverride = null) {
  const recentDeploys = recentDeploysOverride || await getRecentDeploys(account, 3);
  const check = needsDeployForCommit(recentDeploys, headSha);
  if (!check.needed) {
    console.log(`[Failover] ⏭️ Skipping deploy on ${account.name}: ${check.reason}`);
    return false;
  }
  return await triggerDeploy(account);
}

async function updateCronJobUrl(newUrl) {
  if (!CRON_JOB_API_KEY) {
    console.warn(`[Failover] Warning: CRON_JOB_API_KEY is not set. Cannot update cron-job.org.`);
    return false;
  }
  try {
    const targetHealthUrl = newUrl.endsWith('/health') ? newUrl : `${newUrl.replace(/\/$/, '').replace(/\/ping$/, '')}/health`;
    const headers = {
      'Authorization': `Bearer ${CRON_JOB_API_KEY}`,
      'Content-Type': 'application/json'
    };

    try {
      const getRes = await fetchWithTimeout(`https://api.cron-job.org/jobs/${CRON_JOB_ID}`, { headers }, 10000);
      if (getRes.ok) {
        const existing = await getRes.json();
        const job = existing?.jobDetails || existing?.job || existing;
        if (
          job?.url === targetHealthUrl &&
          job?.enabled === true &&
          job?.requestTimeout === 60 &&
          job?.saveResponses === false
        ) {
          return true;
        }
      }
    } catch (_) {}

    console.log(`[Failover] Updating cron-job.org (${CRON_JOB_ID}) to: ${targetHealthUrl}`);
    const res = await fetchWithTimeout(`https://api.cron-job.org/jobs/${CRON_JOB_ID}`, {
      method: 'PATCH',
      headers,
      body: JSON.stringify({
        job: {
          url: targetHealthUrl,
          saveResponses: false,
          enabled: true,
          requestTimeout: 60
        }
      })
    }, 10000);
    if (res.ok) {
      console.log(`[Failover] 🔄 cron-job.org updated successfully to ${targetHealthUrl} (timeout: 60s)`);
      return true;
    }
    const errText = await res.text();
    console.warn(`[Failover] Failed to update cron-job.org: HTTP ${res.status} - ${errText}`);
    return false;
  } catch (err) {
    console.error(`[Failover] Error updating cron-job.org:`, err.message);
    return false;
  }
}

function isValidWatchdogPat(token) {
  if (!token || typeof token !== 'string') return false;
  const trimmed = token.trim();
  if (!trimmed || trimmed.startsWith('ghs_')) return false;
  return true;
}

async function updateCronJobWatchdog(githubToken) {
  if (!CRON_JOB_API_KEY || !isValidWatchdogPat(githubToken)) return false;
  try {
    const headers = {
      'Authorization': `Bearer ${CRON_JOB_API_KEY}`,
      'Content-Type': 'application/json'
    };
    const expectedAuth = `Bearer ${githubToken}`;
    const expectedBody = JSON.stringify({ ref: 'main' });

    try {
      const getRes = await fetchWithTimeout(`https://api.cron-job.org/jobs/${CRON_JOB_WATCHDOG_ID}`, { headers }, 10000);
      if (getRes.ok) {
        const existing = await getRes.json();
        const job = existing?.jobDetails || existing?.job || existing;
        const extHeaders = job?.extendedData?.headers || {};
        if (
          job?.enabled === true &&
          extHeaders?.Authorization === expectedAuth &&
          job?.extendedData?.body === expectedBody
        ) {
          return true;
        }
      }
    } catch (_) {}

    const res = await fetchWithTimeout(`https://api.cron-job.org/jobs/${CRON_JOB_WATCHDOG_ID}`, {
      method: 'PATCH',
      headers,
      body: JSON.stringify({
        job: {
          enabled: true,
          extendedData: {
            headers: {
              'Accept': 'application/vnd.github.v3+json',
              'Authorization': expectedAuth,
              'User-Agent': 'cron-job.org-watchdog'
            },
            body: expectedBody
          }
        }
      })
    }, 10000);
    if (res.ok) {
      console.log(`[Failover] 🔄 Watchdog cron-job (${CRON_JOB_WATCHDOG_ID}) token verified & refreshed.`);
      return true;
    }
  } catch (_) {}
  return false;
}

async function checkAccountHealth(account, headSha = null) {
  if (!account.url) return { ok: false, reason: 'no_url' };
  try {
    const res = await fetchWithTimeout(`${account.url}/health`, {}, 35000);
    if (!res.ok) {
      return { ok: false, status: res.status, reason: `HTTP_${res.status}` };
    }

    let json = await res.json();
    console.log(`[Failover] 🩺 HTTP Health for ${account.name}: connected=${json.connected}, awaitingQR=${Boolean(json.awaitingQR)}, mongo=${json.mongoConnected}, uptime=${Math.round(json.uptime || 0)}s, botUser=${json.botUser?.id || 'none'}`);

    // Fresh cold start grace period (Baileys socket handshake takes 20-60s)
    if (!json.connected && !json.awaitingQR && (json.uptime || 0) < 90) {
      const bootWaitMs = Math.min(55000, Math.max(25000, Math.round((85 - (json.uptime || 0)) * 1000)));
      console.log(`[Failover] ⏳ Service ${account.name} recently booted (uptime: ${Math.round(json.uptime || 0)}s). Waiting ${Math.round(bootWaitMs / 1000)}s for initial socket handshake...`);
      await new Promise(r => setTimeout(r, bootWaitMs));
      try {
        const bootRes = await fetchWithTimeout(`${account.url}/health`, {}, 15000);
        if (bootRes.ok) {
          json = await bootRes.json();
          console.log(`[Failover] 🩺 Fresh boot re-check: connected=${json.connected}, awaitingQR=${Boolean(json.awaitingQR)}, uptime=${Math.round(json.uptime || 0)}s`);
        }
      } catch (_) {}
    }

    let classified = classifyHealthResponse(json);

    // If paired socket is temporarily disconnected on an established server, wait 12s and try /reconnect before escalating
    if (!classified.ok && (json.uptime || 0) >= 90) {
      console.log(`[Failover] ⏳ Socket not connected on ${account.name}, waiting 12s for routine reconnect...`);
      await new Promise(r => setTimeout(r, 12000));
      try {
        const retryRes = await fetchWithTimeout(`${account.url}/health`, {}, 15000);
        if (retryRes.ok) {
          json = await retryRes.json();
          classified = classifyHealthResponse(json);
          console.log(`[Failover] 🩺 Re-check result: connected=${json.connected}, awaitingQR=${Boolean(json.awaitingQR)}`);
        }
      } catch (_) {}
    }

    if (!classified.ok && (json.uptime || 0) >= 90) {
      console.warn(`[Failover] 🔄 Socket still disconnected. Requesting in-memory /reconnect on ${account.name}...`);
      try {
        const recRes = await fetchWithTimeout(`${account.url}/reconnect`, {}, 15000);
        if (recRes.ok) {
          const recJson = await recRes.json();
          console.log(`[Failover] In-memory reconnect result:`, recJson);
        }
        await new Promise(r => setTimeout(r, 10000));
        const finalRes = await fetchWithTimeout(`${account.url}/health`, {}, 15000);
        if (finalRes.ok) {
          json = await finalRes.json();
          classified = classifyHealthResponse(json);
        }
      } catch (rErr) {
        console.error(`[Failover] Failed calling /reconnect:`, rErr.message);
      }
    }

    return {
      ok: classified.ok,
      awaitingQR: classified.awaitingQR,
      data: json,
      reason: classified.reason
    };
  } catch (err) {
    return { ok: false, awaitingQR: false, reason: err.message };
  }
}

async function checkAndFailover() {
  console.log(`\n=============================================================`);
  console.log(`[Failover] 🔍 Scanning Render Accounts & Services (${new Date().toISOString()})`);
  console.log(`=============================================================`);

  const prefetchedEnvMaps = new Map();
  await resolveFleetSecrets(prefetchedEnvMaps);
  const [masterConfig, headSha] = await Promise.all([
    resolveMasterEnvConfig(prefetchedEnvMaps),
    getMainHeadSha(GITHUB_TOKEN)
  ]);

  const accountsStatus = [];

  for (const acc of RENDER_ACCOUNTS) {
    const { botService: srv, allServices } = await getAccountFleetStatus(acc);
    if (!srv) {
      accountsStatus.push({
        account: acc,
        state: 'UNREACHABLE',
        suspenders: [],
        isSuspended: true,
        isBillingSuspended: false,
        bandwidthMb: Infinity,
        runtimeHours: Infinity,
        siblingCount: 0,
        lastUsedMs: 0
      });
      continue;
    }

    const { siblingCount } = await suspendSiblingServices(acc, allServices, srv.id);
    const usage = await getAccountMonthlyUsage(acc, allServices, srv.id);

    const isSuspended = srv.suspended === 'suspended';
    const suspenders = Array.isArray(srv.suspenders) ? srv.suspenders : [];
    const isBillingSuspended = isSuspended && suspenders.includes('billing');

    let state = 'STANDBY';
    if (!isSuspended) {
      state = 'ACTIVE';
    } else if (isBillingSuspended) {
      state = 'BILLING_EXHAUSTED';
    }

    const lastUsedMs = usage.lastSuspendedMs || (srv.updatedAt ? Date.parse(srv.updatedAt) || 0 : 0);
    console.log(
      `[Failover] ${acc.name} (${acc.serviceId}): state=${state}, bw=${usage.bandwidthMb.toFixed(1)}MB/${BANDWIDTH_LIMIT_MB}MB, hrs=${usage.runtimeHours.toFixed(2)}h, siblings=${siblingCount}, suspenders=${JSON.stringify(suspenders)}`
    );

    accountsStatus.push({
      account: acc,
      service: srv,
      allServices,
      state,
      isSuspended,
      isBillingSuspended,
      suspenders,
      bandwidthMb: usage.bandwidthMb,
      runtimeHours: usage.runtimeHours,
      currentRunStartMs: usage.currentRunStartMs,
      lastUsedMs,
      siblingCount
    });
  }

  // Enforce single-container multi-device mutual exclusivity
  const activeEntries = accountsStatus.filter(e => e.state === 'ACTIVE');
  let activeEntry = null;
  let activeHealthy = false;
  let activeAwaitingQR = false;

  if (activeEntries.length > 1) {
    console.warn(`\n[Failover] ⚠️ CONFLICT HAZARD: Detected ${activeEntries.length} simultaneous active services!`);
    for (const entry of activeEntries) {
      const health = await checkAccountHealth(entry.account, headSha);
      entry.uptime = health.data?.uptime || 0;
      if (health.ok && !activeEntry) {
        activeEntry = entry;
        activeHealthy = true;
        activeAwaitingQR = Boolean(health.awaitingQR);
        console.log(`[Failover] 🎯 Preserving primary healthy service: ${entry.account.name}`);
      } else {
        console.log(`[Failover] 🛑 Suspending competing active service: ${entry.account.name}...`);
        await suspendService(entry.account);
        entry.state = 'STANDBY';
        entry.isSuspended = true;
      }
    }
  } else if (activeEntries.length === 1) {
    activeEntry = activeEntries[0];
    console.log(`\n[Failover] 🟢 Found ACTIVE service: ${activeEntry.account.name} (${activeEntry.account.url})`);
    const health = await checkAccountHealth(activeEntry.account, headSha);
    activeEntry.uptime = health.data?.uptime || 0;
    if (health.ok) {
      activeHealthy = true;
      activeAwaitingQR = Boolean(health.awaitingQR);
      if (activeAwaitingQR) {
        console.log(`[Failover] 📱 Active service ${activeEntry.account.name} is healthy & awaiting QR scan (skipping swap/redeploy thrash).`);
      } else {
        console.log(`[Failover] ✅ Active service ${activeEntry.account.name} is 100% HEALTHY.`);
      }
    } else {
      console.warn(`[Failover] ⚠️ Active service ${activeEntry.account.name} failed health check: ${health.reason}`);
    }
  }

  // Case 1: Active service is verified healthy (connected OR healthy awaitingQR)
  if (activeHealthy && activeEntry) {
    await updateCronJobUrl(activeEntry.account.url);
    await updateCronJobWatchdog(WATCHDOG_GITHUB_PAT);

    const existingEnvMap = prefetchedEnvMaps.get(activeEntry.account.serviceId) || await getAccountEnvVars(activeEntry.account);
    const missingTourStart = existingEnvMap && !existingEnvMap.get('ACTIVE_TOUR_START')
      ? new Date(activeEntry.currentRunStartMs || Date.now()).toISOString()
      : null;
    await prepareAccountEnvVars(activeEntry.account, masterConfig, missingTourStart, existingEnvMap);

    // Put any awake standby services to sleep to conserve free hours & bandwidth
    for (const entry of accountsStatus) {
      if (entry.account.serviceId !== activeEntry.account.serviceId && !entry.isSuspended) {
        console.log(`[Failover] 💤 Standby account ${entry.account.name} was awake. Suspending...`);
        await suspendService(entry.account);
      }
    }

    const tourDays = await getActiveTourDays(
      activeEntry.account,
      activeEntry.service,
      activeEntry.uptime,
      activeEntry.currentRunStartMs,
      existingEnvMap
    );

    const nextStandby = selectBestStandbyCandidate(accountsStatus, activeEntry.account.serviceId);
    const rotationDecision = shouldRotateActiveService({
      tourDays,
      bandwidthMb: activeEntry.bandwidthMb,
      runtimeHours: activeEntry.runtimeHours,
      hasStandby: Boolean(nextStandby),
      bestStandby: nextStandby
    });

    console.log(
      `[Failover] ⏱️ Budget status for ${activeEntry.account.name}: tour=${tourDays.toFixed(2)}d/${TOUR_ROTATION_DAYS}d, bw=${activeEntry.bandwidthMb.toFixed(1)}MB/${BANDWIDTH_ROTATION_THRESHOLD_MB}MB, hrs=${activeEntry.runtimeHours.toFixed(2)}h/${HOURS_ROTATION_THRESHOLD}h`
    );

    if (rotationDecision.rotate && nextStandby) {
      console.log(`\n[Failover] 🔄 PLANNED QUOTA ROTATION TRIGGERED (${rotationDecision.reason})!`);
      console.log(`[Failover] Rotating active duty: ${activeEntry.account.name} -> ${nextStandby.account.name} (bw=${nextStandby.bandwidthMb.toFixed(1)}MB, hrs=${nextStandby.runtimeHours.toFixed(2)}h)`);

      await prepareAccountEnvVars(nextStandby.account, masterConfig, new Date().toISOString());

      console.log(`[Failover] 💤 Suspending current active service ${activeEntry.account.name}...`);
      await suspendService(activeEntry.account);

      const resumed = await resumeService(nextStandby.account);
      if (resumed) {
        await deployIfNeeded(nextStandby.account, headSha);
        await updateCronJobUrl(nextStandby.account.url);
        await updateCronJobWatchdog(WATCHDOG_GITHUB_PAT);
        console.log(`[Failover] 🎉 PLANNED ROTATION COMPLETED! Activated ${nextStandby.account.name} at ${nextStandby.account.url}.\n`);
        return { success: true, rotated: true, reason: rotationDecision.reason, from: activeEntry.account.name, to: nextStandby.account.name };
      } else {
        console.error(`[Failover] ❌ Target resume failed on ${nextStandby.account.name}. Re-activating fallback ${activeEntry.account.name}...`);
        await resumeService(activeEntry.account);
      }
    }

    console.log(`[Failover] ✅ Failover scan complete. System stable on ${activeEntry.account.name}.\n`);
    return { success: true, active: activeEntry.account.name, awaitingQR: activeAwaitingQR, tourDays };
  }

  // Case 2: Active service is UNHEALTHY or ALL accounts are suspended -> INITIATE FAILOVER
  console.log(`\n[Failover] 🚨 Failover REQUIRED! Selecting best standby candidate...`);

  const target = selectBestStandbyCandidate(accountsStatus, activeEntry?.account?.serviceId || null);

  if (!target) {
    console.warn(`[Failover] ℹ️ Notice: No other standby accounts available without billing exhaustion.`);
    if (activeEntry) {
      const currentUptime = activeEntry.uptime || 0;
      const syncRes = await prepareAccountEnvVars(activeEntry.account, masterConfig, null);
      if (syncRes.updated) {
        console.log(`[Failover] 🚀 Missing configuration injected into ${activeEntry.account.name}. Checking deploy...`);
        await deployIfNeeded(activeEntry.account, headSha);
        await updateCronJobUrl(activeEntry.account.url);
        return { success: true, healed: 'env_vars_injected', active: activeEntry.account.name };
      }

      const envMap = syncRes.envMap || await getAccountEnvVars(activeEntry.account);
      if (!envMap || !envMap.get('MONGODB_URI')) {
        console.error(`[Failover] 🛑 Breaking redeploy loop: MONGODB_URI is missing on ${activeEntry.account.name}.`);
        await updateCronJobUrl(activeEntry.account.url);
        return { success: false, error: 'missing_database_credentials' };
      }

      const recentDeploys = await getRecentDeploys(activeEntry.account, 3);
      const recentlyDeployed = hasRecentDeployWithinMinutes(recentDeploys, 30);

      if (recentlyDeployed) {
        console.warn(`[Failover] 🛑 Breaking redeploy loop: Service ${activeEntry.account.name} was redeployed within the last 30 minutes.`);
      } else if (currentUptime >= 180) {
        console.warn(`[Failover] Active service has persistent disconnect (uptime: ${Math.round(currentUptime)}s). Checking deploy on ${activeEntry.account.name}...`);
        await deployIfNeeded(activeEntry.account, headSha, recentDeploys);
      }
      await updateCronJobUrl(activeEntry.account.url);
    }
    return { success: false, error: 'all_other_accounts_exhausted' };
  }

  // Try candidates in ranked order
  const triedIds = new Set();
  let candidate = target;
  while (candidate) {
    triedIds.add(candidate.account.serviceId);
    console.log(`[Failover] 🎯 Selected failover target: ${candidate.account.name} (bw=${candidate.bandwidthMb.toFixed(1)}MB, hrs=${candidate.runtimeHours.toFixed(2)}h)`);

    await prepareAccountEnvVars(candidate.account, masterConfig, new Date().toISOString());

    if (activeEntry && activeEntry.account.serviceId !== candidate.account.serviceId && !activeEntry.isSuspended) {
      await suspendService(activeEntry.account);
      activeEntry.isSuspended = true;
    }

    const resumed = await resumeService(candidate.account);
    if (resumed) {
      await deployIfNeeded(candidate.account, headSha);
      await updateCronJobUrl(candidate.account.url);
      await updateCronJobWatchdog(WATCHDOG_GITHUB_PAT);

      for (const entry of accountsStatus) {
        if (entry.account.serviceId !== candidate.account.serviceId && !entry.isSuspended && !entry.isBillingSuspended) {
          await suspendService(entry.account);
        }
      }

      console.log(`[Failover] 🎉 FAILOVER SUCCESSFUL! Activated ${candidate.account.name} at ${candidate.account.url}\n`);
      return { success: true, active: candidate.account.name };
    }

    console.error(`[Failover] ❌ Failed to resume ${candidate.account.name}! Trying next ranked standby...`);
    const remaining = accountsStatus.filter(e => !triedIds.has(e.account.serviceId));
    candidate = selectBestStandbyCandidate(remaining, activeEntry?.account?.serviceId || null);
  }

  return { success: false, error: 'resume_failed' };
}

if (process.argv[1] && path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1])) {
  checkAndFailover().catch(err => {
    console.error('[Failover] Fatal execution error:', err);
    process.exit(1);
  });
}

export {
  checkAndFailover,
  RENDER_ACCOUNTS,
  updateCronJobUrl,
  updateCronJobWatchdog,
  MASTER_ENV_CONFIG,
  resolveMasterEnvConfig,
  getAccountEnvVars,
  syncAccountEnvVars,
  prepareAccountEnvVars,
  getRecentDeploys,
  hasRecentDeployWithinMinutes,
  TOUR_ROTATION_DAYS,
  BANDWIDTH_LIMIT_MB,
  BANDWIDTH_ROTATION_THRESHOLD_MB,
  BANDWIDTH_HARD_SKIP_MB,
  HOURS_ROTATION_THRESHOLD,
  getActiveTourDays,
  setAccountTourStart,
  getMonthStartIso,
  sumBandwidthMb,
  calculateRuntimeHoursFromEvents,
  classifyHealthResponse,
  shouldRotateActiveService,
  selectBestStandbyCandidate,
  needsDeployForCommit,
  isValidWatchdogPat,
  hydrateSecretsFromEnvMap,
  resolveFleetSecrets
};
