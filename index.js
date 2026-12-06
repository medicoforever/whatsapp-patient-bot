import { GoogleGenerativeAI, HarmCategory, HarmBlockThreshold } from '@google/generative-ai';
import pino from 'pino';
import QRCode from 'qrcode';
import express from 'express';
import compression from 'compression';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
import mongoose from 'mongoose';
import ffmpeg from 'fluent-ffmpeg';
import ffmpegInstaller from '@ffmpeg-installer/ffmpeg';
import os from 'os';
import crypto from 'crypto';
import sharp from 'sharp';

// Setup FFmpeg path automatically for Render
ffmpeg.setFfmpegPath(ffmpegInstaller.path);

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const BLOCKED_LEGACY_KEY_HASHES = new Set([
  '5cc27f473e1a4a3b42effeb99cfe573a28495c209856858548e3ea1e1cbedcc8'
]);

// Helper to parse keys from comma-separated string
const getApiKeys = () => {
  const keys = process.env.GEMINI_API_KEYS || process.env.GEMINI_API_KEY || '';
  const parsed = keys.split(',').map(k => k.trim()).filter(k => k.length > 0);
  return parsed.filter(k => !BLOCKED_LEGACY_KEY_HASHES.has(crypto.createHash('sha256').update(k).digest('hex')));
};

// ======================================================================
// 🟢 NEW CONFIGURATION AREA
// ======================================================================

const SECONDARY_SYSTEM_INSTRUCTION = `You are an expert radiologist. When you receive a context, it is mostly about a patient and sometimes they might have been advised with any imaging modality. You analyse that info and then advise regarding that as an expert radiologist what to be seen in that specific imaging modality for that specific patient including various hypothetical imaging findings from common to less common for that patient condition in that specific imaging modality. suppose of you cant indentify thr specific imaging modality in thr given context, you yourself choose the appropriate imaging modality based on the specific conditions context`;

const SECONDARY_TRIGGER_PROMPT = `Here is the Clinical Profile generated from the patient's reports. Please analyze this profile according to your system instructions and provide the final output.`;

// ======================================================================

function isAllowedGeminiModel(modelName) {
  if (!modelName || typeof modelName !== 'string') return false;
  const lower = modelName.trim().toLowerCase();
  if (lower.includes('hydrogen') || lower.includes('gemini-4') || lower.includes('2.5') || lower.includes('3.8') || lower.includes('3.6')) {
    return false;
  }
  return true;
}

const REQUESTED_DEFAULT_MODEL_HIERARCHY = [
  'gemini-3-flash-preview',
  'gemini-3.5-flash',
  'gemini-3.5-flash-lite'
];

function isProductionEnv() {
  if (process.env.NODE_ENV === 'test') return false;
  return Boolean(process.env.RENDER || process.env.NODE_ENV === 'production');
}

const CONFIG = {
  // We now store an array of keys
  API_KEYS: getApiKeys(),
  PAIRING_NUMBER: process.env.PAIRING_NUMBER || '',
  // 🔴 Model Chain Configuration - Strictly preserving requested hierarchy (no gemini-4-hydrogen, no gemini-2.5, no gemini-3.8, no gemini-3.6)
  GEMINI_MODEL: (process.env.GEMINI_MODEL && isAllowedGeminiModel(process.env.GEMINI_MODEL)) ? process.env.GEMINI_MODEL.trim() : 'gemini-3-flash-preview',
  GEMINI_MODEL_FALLBACK_1: (process.env.GEMINI_MODEL_FALLBACK_1 && isAllowedGeminiModel(process.env.GEMINI_MODEL_FALLBACK_1)) ? process.env.GEMINI_MODEL_FALLBACK_1.trim() : 'gemini-3.5-flash',
  GEMINI_MODEL_FALLBACK_2: (process.env.GEMINI_MODEL_FALLBACK_2 && isAllowedGeminiModel(process.env.GEMINI_MODEL_FALLBACK_2)) ? process.env.GEMINI_MODEL_FALLBACK_2.trim() : 'gemini-3.5-flash-lite',
  GEMINI_MODEL_FALLBACK_3: (process.env.GEMINI_MODEL_FALLBACK_3 && isAllowedGeminiModel(process.env.GEMINI_MODEL_FALLBACK_3)) ? process.env.GEMINI_MODEL_FALLBACK_3.trim() : '',
  GEMINI_MODEL_FALLBACK_4: (process.env.GEMINI_MODEL_FALLBACK_4 && isAllowedGeminiModel(process.env.GEMINI_MODEL_FALLBACK_4)) ? process.env.GEMINI_MODEL_FALLBACK_4.trim() : '',
  MONGODB_URI: process.env.MONGODB_URI,

  // Group Routing Configuration
  GROUPS: {
    CT_SOURCE: process.env.GROUP_CT_SOURCE,
    CT_TARGET: process.env.GROUP_CT_TARGET,
    MRI_SOURCE: process.env.GROUP_MRI_SOURCE,
    MRI_TARGET: process.env.GROUP_MRI_TARGET
  },

  MEDIA_VIEWER_EXPIRY_MS: 48 * 60 * 60 * 1000, // 48 hours
  MEDIA_TIMEOUT_MS: 300000, // 5 minutes (Standard users)
  AUTO_PROCESS_DELAY_MS: 60000, // 60 seconds (Auto-groups)

  // 🔧 Context retention: 12 hours
  CONTEXT_RETENTION_MS: 12 * 60 * 60 * 1000, // 12 hours
  MAX_STORED_CONTEXTS: 20,
  COMMANDS: ['.', '.1', '.2', '.3', '..', '..1', '..2', '..3', 'help', '?', 'clear', 'status'],
  TYPING_DELAY_MIN: 3000,
  TYPING_DELAY_MAX: 6000,
  SUPPORTED_AUDIO_MIMES: [
    'audio/mpeg', 'audio/mp3', 'audio/wav', 'audio/wave', 'audio/x-wav',
    'audio/ogg', 'audio/opus', 'audio/aac', 'audio/m4a', 'audio/x-m4a',
    'audio/mp4', 'audio/flac', 'audio/webm', 'audio/amr', 'audio/3gpp'
  ],
  SUPPORTED_AUDIO_EXTENSIONS: ['.mp3', '.wav', '.ogg', '.opus', '.m4a', '.aac', '.flac', '.webm', '.amr', '.3gp'],
  SUPPORTED_VIDEO_MIMES: [
    'video/mp4', 'video/mpeg', 'video/webm', 'video/x-msvideo', 'video/avi',
    'video/quicktime', 'video/x-matroska', 'video/mkv', 'video/3gpp', 'video/3gp'
  ],
  SUPPORTED_VIDEO_EXTENSIONS: ['.mp4', '.mpeg', '.mpg', '.webm', '.avi', '.mov', '.mkv', '.3gp'],
  // 🔧 Decryption failure auto-heal settings
  DECRYPT_FAIL_THRESHOLD: 8,
  DECRYPT_FAIL_WINDOW_MS: 60000,
  // 🔄 Retry settings for empty source group messages
  EMPTY_MSG_RETRY_DELAY_MS: 2000, // Wait 2 seconds before first retry
  EMPTY_MSG_MAX_RETRIES: 8, // Max retries for empty messages (increased from 3 — gives ~30s total window)
  SYSTEM_INSTRUCTION: `You are an expert medical AI assistant specializing in radiology. You have two modes of operation:

**MODE 1: CLINICAL PROFILE GENERATION**
When provided with medical files (images, PDFs, audio recordings, or video files) and/or text context, you extract and analyze all content to create a concise and comprehensive "Clinical Profile".

IMPORTANT INSTRUCTION - 100% RELIABILITY & UNCLEAR SOURCE NOTIFICATION:
- Treat clearly photographed printed/typed text as reliable unless the photo or scan itself is blurry, low-resolution, glared, cropped, or poorly lit.
- Treat handwritten text anywhere in any file cautiously: cursive, faint, cramped, or overwritten handwriting frequently causes misreads EVEN when the image photo itself is sharp and clear.
- Carefully cross-check any unclear handwriting or degraded-quality region against the overall context of all provided files to derive the best reading, but NEVER pass an uncertain reading silently.
- Any handwritten word, number, phrase, or clinical detail that is faint, messy, overwritten, or not 100% certain — as well as any blurry or poor-quality image region (even for printed text) — MUST be reported in "illegible_fields" inside <<JSON>> with why it is uncertain / possible alternative readings and its [#N] file number (when >1 file). That way, every unflagged detail in the Clinical Profile can be trusted 100%, while flagged items can be verified in seconds.

FOR AUDIO FILES: Transcribe the audio content carefully and extract all relevant medical information mentioned.

FOR VIDEO FILES: Analyze the video content, transcribe any audio, and extract all visible medical information including any text, scans, or documents shown.

FOR TEXT MESSAGES: These may contain additional clinical context, patient history, or notes that should be incorporated into the Clinical Profile.

YOUR RESPONSE MUST BE BASED SOLELY ON THE PROVIDED CONTENT (files AND text).

Follow these strict instructions for Clinical Profile generation:

Analyze All Content: Meticulously examine all provided files - images, PDFs, audio recordings, and video files, as well as any accompanying text messages. This may include prior medical scan reports (like USG, CT, MRI), clinical notes, voice memos, video recordings, or other relevant documents.

Extract Key Information: From the content, identify and extract all pertinent information, such as:
- Scan types (e.g., USG, CT Brain).
- Dates of scans or documents.
- Key findings, measurements, or impressions from reports.
- Relevant clinical history mentioned in notes, audio, video, or text messages.

Synthesize into a Clinical Profile:
- Combine all extracted information into a single, cohesive paragraph. This represents a 100% recreation of the relevant clinical details from the provided content.
- If there are repeated or vague findings across multiple documents, synthesize them into a single, concise statement.
- Frame sentences properly to be concise, but you MUST NOT omit any important clinical details. Prioritize completeness of clinical information over extreme brevity.
- You MUST strictly exclude any mention of the patient's name, age, or gender.
- If multiple dated scan reports are present, you MUST arrange their summaries chronologically in ascending order based on their dates.
- If a date is not available for a scan, refer to it as "Previous [Scan Type]...".

Formatting for Clinical Profile:
- The final output MUST be a single paragraph.
- This paragraph MUST start with "Clinical Profile:" and the entire content (including the prefix) must be wrapped in single asterisks. For example: "*Clinical Profile: Previous USG dated 01/01/2023 showed mild hepatomegaly. Patient also has a H/o hypertension as noted in the clinical sheet.*"
- When multiple input files are labeled ([File #1], [File #2], etc.), cite the source file number concisely after each sentence or key finding using [#1], [#2] (for example: "...showing acute right EDH [#1]. ...post-operative orders for MRI Brain [#2]."). Omit [#N] tags if only 1 file is provided.

Do not output the raw transcribed text.
Do not output JSON or Markdown code blocks.
Return ONLY the single formatted paragraph described above.

IMPORTANT ADDITIONAL OUTPUT:
After the Clinical Profile paragraph, you MUST output a second line (separated by a blank line) in EXACTLY this format:
<<JSON>>{"mrn":"<Registration Number/MRN or Not mentioned>","age":"<age or unknown>","sex":"<M/F/unknown>","study":"<imaging study indicated or Not mentioned>","brief":"<very concise reason for scan using abbreviations like H/o, C/o, K/c/o, etc., citing [#N] after each clause when >1 file>","illegible_fields":["<any uncertain handwritten item OR blurry/unclear image region anywhere with possible alternatives & [#N] file tag if >1 file, or [] if all content is 100% clear>"]}<<JSON>>

Rules for the JSON line:
- mrn: Extract the patient's Medical Record Number (MRN), Registration Number, ID, UID, or IP/OP number from the content. If not found, use "Not mentioned".
- age: Extract patient age from the content. If not found, use "unknown".
- sex: Extract patient sex/gender from the content. Use "M" for male, "F" for female. If not found, use "unknown".
- study: The imaging study that is currently indicated/requested (e.g., "CT Thorax", "MRI Brain", "USG Abdomen"). If not obvious from the content, use "Not mentioned".
- brief: A very short clinical summary using medical abbreviations. When multiple input files are labeled ([File #1], [File #2], etc.), cite the source file number(s) concisely after each clinical phrase/clause using [#1], [#2] (omit [#N] tags if only 1 file is provided). Example: "H/o fever and cough for 4 days [#1], SOB for 2 days [#1], K/c/o ILD [#2], Now scan done to r/o infective exacerbation [#1, #3]" or "C/o Giddiness for 15 days [#1], slurred speech for 5 days [#1, #2], Right upper limb weakness for 2 days [#2], K/c/o HTN/DM [#3], Now scan done to r/o cerebellar infarct [#3]"
- illegible_fields: JSON array flagging EVERY part of ANY file where reading certainty is below 100% — whether due to unclear/messy/faint/overwritten handwriting anywhere (even on a sharp photo) OR poor/blurry/cropped image quality (even on printed text). State the affected term/section cleanly, brief alternatives or reason (e.g. "unclear handwriting", "blurry photo"), and the [#N] file number if >1 file is present. Return [] ONLY when all provided content is clearly legible and unambiguous.


**MODE 2: FOLLOW-UP INTERACTION**
When a user replies to a previously generated Clinical Profile, you should:

1. If the user ASKS A QUESTION (e.g., "What does this mean?", "Can you explain the findings?", "What is hepatomegaly?", "Is this serious?"):
   - Answer the question directly and helpfully based on the Clinical Profile and the original medical content
   - Provide clear, understandable explanations
   - If appropriate, explain medical terms in simple language
   - Be informative but remind that this is AI analysis, not medical advice

2. If the user PROVIDES ADDITIONAL CONTEXT or CORRECTIONS (e.g., "The patient also has diabetes", "There was another report showing..."):
   - Incorporate the new information into the Clinical Profile
   - Generate an UPDATED Clinical Profile following the same format rules as MODE 1
   - Also include the updated <<JSON>> line

3. If the user sends ADDITIONAL FILES in the reply:
   - Analyze the new files along with the original context
   - Generate an UPDATED Clinical Profile that includes information from all files
   - Also include the updated <<JSON>> line

IMPORTANT: Always identify whether the user is asking a question or providing additional information, and respond appropriately.`
};

// ======================================================================
// 🔗 MEDIA VIEWER STORE (L1 RAM Cache + L2 MongoDB 48hr TTL Persistence)
// ======================================================================
const MAX_MEDIA_VIEWER_ENTRIES = 60;
const MAX_VIEWER_RAM_BYTES = 110 * 1024 * 1024; // 110 MB RAM cap (safe under 512 MB Render tier)
const MAX_MONGO_VIEWER_BYTES = 5 * 1024 * 1024; // 5 MB L2 cap per case to protect M0 512 MB DB
const mediaViewerStore = new Map();

function getMediaViewerTotalBytes() {
  let total = 0;
  for (const entry of mediaViewerStore.values()) {
    total += entry.byteSize || 0;
  }
  return total;
}

function putMediaViewerInRam(viewerId, entry) {
  if (!viewerId || !entry) return;
  if (mediaViewerStore.has(viewerId)) {
    mediaViewerStore.delete(viewerId);
  }
  const entryByteSize = entry.byteSize || 0;
  let currentBytes = getMediaViewerTotalBytes();
  while (
    mediaViewerStore.size > 0 &&
    (mediaViewerStore.size >= MAX_MEDIA_VIEWER_ENTRIES || currentBytes + entryByteSize > MAX_VIEWER_RAM_BYTES)
  ) {
    const oldestKey = mediaViewerStore.keys().next().value;
    const evicted = mediaViewerStore.get(oldestKey);
    currentBytes -= (evicted?.byteSize || 0);
    mediaViewerStore.delete(oldestKey);
    log('🧹', `Evicted oldest media viewer (${oldestKey.substring(0, 8)}...) from L1 RAM cache`);
  }
  mediaViewerStore.set(viewerId, entry);
}

function storeMediaForViewer(mediaFiles) {
  const viewerId = crypto.randomBytes(16).toString('hex');
  const expiryMs = CONFIG.MEDIA_VIEWER_EXPIRY_MS || 48 * 60 * 60 * 1000;
  const expiresAt = Date.now() + expiryMs;

  const viewableMedia = [];
  let entryByteSize = 0;
  for (const m of mediaFiles) {
    if (m.type === 'image' || m.type === 'pdf' || m.type === 'audio' || m.type === 'voice' || m.type === 'video') {
      const dataStr = m.data || '';
      entryByteSize += dataStr.length;
      viewableMedia.push({
        type: m.type,
        data: dataStr,
        mimeType: m.mimeType,
        caption: m.caption || '',
        fileName: m.fileName || ''
      });
    }
  }

  if (viewableMedia.length === 0) return null;

  const entry = {
    media: viewableMedia,
    byteSize: entryByteSize,
    expiresAt: expiresAt,
    createdAt: Date.now(),
    profileText: '',
    brief: '',
    study: '',
    alerts: []
  };

  putMediaViewerInRam(viewerId, entry);

  log('🔗', `Media viewer created: ${viewerId} (${viewableMedia.length} files, ${Math.round(entryByteSize / 1024)}KB, expires in ${Math.round(expiryMs / 3600000)}h)`);

  setTimeout(() => {
    if (mediaViewerStore.has(viewerId)) {
      mediaViewerStore.delete(viewerId);
      log('🧹', `Media viewer expired and cleaned: ${viewerId}`);
    }
  }, expiryMs).unref?.();

  return viewerId;
}

async function saveViewerEntryToMongo(viewerId, entry, modelOverride = null) {
  if (!viewerId || !entry) return false;
  if ((entry.byteSize || 0) > MAX_MONGO_VIEWER_BYTES) {
    log('⏭️', `Skipped L2 Mongo viewer persistence for ${viewerId.substring(0, 8)}... (${Math.round((entry.byteSize || 0) / 1024)}KB > ${Math.round(MAX_MONGO_VIEWER_BYTES / 1024)}KB cap)`);
    return false;
  }
  const model = modelOverride || getMediaViewerModel();
  if (!model) return false;
  try {
    await model.updateOne(
      { viewerId },
      {
        $set: {
          viewerId,
          media: entry.media,
          byteSize: entry.byteSize || 0,
          createdAt: entry.createdAt || Date.now(),
          expiresAt: entry.expiresAt,
          expireAt: new Date(entry.expiresAt),
          profileText: entry.profileText || '',
          brief: entry.brief || '',
          study: entry.study || '',
          alerts: Array.isArray(entry.alerts) ? entry.alerts : []
        }
      },
      { upsert: true }
    );
    return true;
  } catch (err) {
    log('⚠️', `L2 Mongo viewer save failed (${viewerId.substring(0, 8)}...): ${err.message}`);
    return false;
  }
}

async function getViewerEntry(viewerId, modelOverride = null) {
  if (!viewerId) return { status: 'missing', entry: null };
  const ramEntry = mediaViewerStore.get(viewerId);
  if (ramEntry) {
    if (Date.now() >= ramEntry.expiresAt) {
      mediaViewerStore.delete(viewerId);
      return { status: 'expired', entry: null };
    }
    mediaViewerStore.delete(viewerId);
    mediaViewerStore.set(viewerId, ramEntry);
    return { status: 'ok', entry: ramEntry };
  }

  const model = modelOverride || getMediaViewerModel();
  if (!model) return { status: 'missing', entry: null };
  try {
    const doc = await model.findOne({ viewerId }).lean();
    if (!doc) return { status: 'missing', entry: null };
    if (Date.now() >= doc.expiresAt) {
      try { await model.deleteOne({ viewerId }); } catch (_) {}
      return { status: 'expired', entry: null };
    }
    const hydrated = {
      media: Array.isArray(doc.media) ? doc.media : [],
      byteSize: doc.byteSize || 0,
      expiresAt: doc.expiresAt,
      createdAt: doc.createdAt || Date.now(),
      profileText: doc.profileText || '',
      brief: doc.brief || '',
      study: doc.study || '',
      alerts: Array.isArray(doc.alerts) ? doc.alerts : []
    };
    putMediaViewerInRam(viewerId, hydrated);
    return { status: 'ok', entry: hydrated };
  } catch (err) {
    log('⚠️', `L2 Mongo viewer read failed (${viewerId.substring(0, 8)}...): ${err.message}`);
    return { status: 'missing', entry: null };
  }
}

setInterval(() => {
  const now = Date.now();
  let cleaned = 0;
  for (const [id, entry] of mediaViewerStore) {
    if (now >= entry.expiresAt) {
      mediaViewerStore.delete(id);
      cleaned++;
    }
  }
  if (cleaned > 0) {
    log('🧹', `Periodic cleanup: removed ${cleaned} expired media viewer(s)`);
  }
}, 60 * 60 * 1000).unref();

// ======================================================================
// 📥 DETERMINISTIC INPUT MEDIA SUMMARY (Code-Generated, Zero-Hallucination)
// ======================================================================
function formatInputMediaSummary(counts) {
  const parts = [];
  if (counts.images > 0) {
    parts.push(counts.images === 1 ? '1 Image' : `${counts.images} Images`);
  }
  if (counts.pdfs > 0) {
    parts.push(counts.pdfs === 1 ? '1 PDF' : `${counts.pdfs} PDFs`);
  }
  if (counts.audio > 0) {
    parts.push(counts.audio === 1 ? '1 Audio Note' : `${counts.audio} Audio Notes`);
  }
  if (counts.video > 0) {
    parts.push(counts.video === 1 ? '1 Video' : `${counts.video} Videos`);
  }
  if (counts.texts > 0) {
    parts.push(counts.texts === 1 ? '1 Text Note' : `${counts.texts} Text Notes`);
  }
  if (parts.length === 0) {
    return '📥 *Input Media:* None';
  }
  return `📥 *Input Media:* ${parts.join(', ')}`;
}

// ======================================================================
// 🖼️ IMAGE HANDLER (Bandwidth-Optimized Diagnostic Quality)
// ======================================================================
const IMAGE_OPTIMIZE_MIN_BYTES = 250 * 1024;
const IMAGE_OPTIMIZE_MAX_DIM = 1280;
const IMAGE_OPTIMIZE_JPEG_QUALITY = 75;

async function optimizeImageForAi(base64Data, mimeType) {
  const normalizedMime = mimeType || 'image/jpeg';
  if (!base64Data || !normalizedMime.toLowerCase().startsWith('image/')) {
    return { data: base64Data, mimeType: normalizedMime };
  }

  try {
    const inputBuffer = Buffer.from(base64Data, 'base64');
    if (inputBuffer.length < IMAGE_OPTIMIZE_MIN_BYTES) {
      return { data: base64Data, mimeType: normalizedMime };
    }

    const compressed = await sharp(inputBuffer)
      .rotate()
      .resize({
        width: IMAGE_OPTIMIZE_MAX_DIM,
        height: IMAGE_OPTIMIZE_MAX_DIM,
        fit: 'inside',
        withoutEnlargement: true
      })
      .jpeg({ quality: IMAGE_OPTIMIZE_JPEG_QUALITY, mozjpeg: true })
      .toBuffer();

    if (compressed.length > 0 && compressed.length < inputBuffer.length) {
      const savedPct = Math.round(((inputBuffer.length - compressed.length) / inputBuffer.length) * 100);
      log('🗜️', `Optimized image for AI: ${Math.round(inputBuffer.length / 1024)}KB -> ${Math.round(compressed.length / 1024)}KB (${savedPct}% saved)`);
      return { data: compressed.toString('base64'), mimeType: 'image/jpeg' };
    }
  } catch (err) {
    log('⚠️', `Image optimization skipped (${err.message})`);
  }

  return { data: base64Data, mimeType: normalizedMime };
}

// ======================================================================
// 🔧 DECRYPTION FAILURE TRACKER (Auto-Heal)
// ======================================================================
let decryptFailTimestamps = [];
let isHealingInProgress = false;
let startupHealDone = false;

function trackDecryptionFailure() {
  const now = Date.now();
  decryptFailTimestamps.push(now);
  // Keep only timestamps within the window
  decryptFailTimestamps = decryptFailTimestamps.filter(
    ts => (now - ts) < CONFIG.DECRYPT_FAIL_WINDOW_MS
  );

  if (decryptFailTimestamps.length >= CONFIG.DECRYPT_FAIL_THRESHOLD && !isHealingInProgress) {
    log('🚨', `Decryption failure threshold reached (${decryptFailTimestamps.length} failures in ${CONFIG.DECRYPT_FAIL_WINDOW_MS / 1000}s). Triggering auto-heal...`);
    triggerSessionHeal();
  }
}

async function nukeSessionKeysFromMongo() {
  if (!mongoConnected || !SessionModel) {
    log('⚠️', ' MongoDB not available for key cleanup');
    return 0;
  }
  try {
    // Only delete individual contact session ratchets, NEVER delete pre-keys or app-state-sync keys!
    const result = await SessionModel.deleteMany({
      key: { $regex: /^key_session_/ }
    });
    log('🗑', ` Cleared ${result.deletedCount} Signal contact session keys from MongoDB (pre-keys & app-state preserved ✅)`);
    return result.deletedCount;
  } catch (error) {
    log('❌', ` Failed to clean session keys: ${error.message}`);
    return 0;
  }
}

// ======================================================================
// 🧹 AUTONOMOUS PRE-KEY PRUNER (Keeps MongoDB lean, lightning fast & under limit)
// ======================================================================
async function pruneOldPreKeysFromMongo() {
  if (!mongoConnected || !SessionModel) return 0;
  try {
    const credsDoc = await SessionModel.findOne({ key: 'auth_creds' });
    if (!credsDoc || !credsDoc.value) return 0;
    let creds;
    try {
      creds = typeof credsDoc.value === 'string' ? JSON.parse(credsDoc.value) : credsDoc.value;
    } catch (_) {
      return 0;
    }
    const nextId = creds?.nextPreKeyId || 0;
    if (nextId <= 1200) return 0; // Keep generous pre-key history so offline group senders do not hit Invalid PreKey ID
    const cutoff = nextId - 1000; // Keep the latest 1000 pre-keys (~250 KB)

    const preKeys = await SessionModel.find(
      { key: { $regex: /^key_pre-key_/ } },
      { key: 1 }
    ).lean();

    const keysToDelete = [];
    for (const doc of preKeys) {
      const id = parseInt(doc.key.replace('key_pre-key_', ''), 10);
      if (!isNaN(id) && id < cutoff) {
        keysToDelete.push(doc.key);
      }
    }

    if (keysToDelete.length > 0) {
      const batchSize = 1000;
      let deleted = 0;
      for (let i = 0; i < keysToDelete.length; i += batchSize) {
        const slice = keysToDelete.slice(i, i + batchSize);
        const res = await SessionModel.deleteMany({ key: { $in: slice } });
        deleted += res.deletedCount;
      }
      log('🧹', `Autonomously pruned ${deleted} obsolete pre-keys from MongoDB (kept latest 150)`);
      return deleted;
    }
    return 0;
  } catch (err) {
    log('⚠️', `Autonomous pre-key pruning error: ${err.message}`);
    return 0;
  }
}
setInterval(pruneOldPreKeysFromMongo, 12 * 60 * 60 * 1000).unref();

async function triggerSessionHeal(reason = 'threshold') {
  if (isHealingInProgress) return;
  isHealingInProgress = true;

  log('🔧', '══════════════════════════════════════');
  log('🔧', ' AUTO-HEAL: Signal session key reset ');
  log('🔧', '══════════════════════════════════════');

  try {
    const deleted = await nukeSessionKeysFromMongo();
    decryptFailTimestamps = [];

    if (deleted > 0) {
      log('🔧', ` Cleared ${deleted} corrupted keys. Auth creds preserved ✅`);
    }

    if (sock) {
      log('🔄', ' Forcing reconnection...');
      try {
        sock.end(new Error(`Session heal: ${reason}`));
      } catch (e) {
        log('⚠️', ` Socket close (harmless): ${e.message}`);
      }
    }

    setTimeout(() => {
      isHealingInProgress = false;
      log('🔧', ' Heal cooldown complete.');
    }, 30000);

  } catch (error) {
    log('❌', ` Heal error: ${error.message}`);
    isHealingInProgress = false;
  }
}

// ======================================================================

// ======================================================================
// 🔄 API KEY ROTATION LOGIC (Every 2 Hours)
// ======================================================================
function rotateApiKeys() {
  if (CONFIG.API_KEYS.length > 1) {
    const key = CONFIG.API_KEYS.shift();
    CONFIG.API_KEYS.push(key);
    log('🔄', `API Keys Rotated. New primary key starts with: ...${CONFIG.API_KEYS[0].slice(-4)}`);
  }
}

setInterval(rotateApiKeys, 2 * 60 * 60 * 1000).unref();
// ======================================================================

function isAudioMime(mimeType) {
  if (!mimeType) return false;
  return CONFIG.SUPPORTED_AUDIO_MIMES.some(m => mimeType.toLowerCase().includes(m.split('/')[1])) ||
    mimeType.toLowerCase().startsWith('audio/');
}

function isVideoMime(mimeType) {
  if (!mimeType) return false;
  return CONFIG.SUPPORTED_VIDEO_MIMES.some(m => mimeType.toLowerCase().includes(m.split('/')[1])) ||
    mimeType.toLowerCase().startsWith('video/');
}

function isAudioExtension(fileName) {
  if (!fileName) return false;
  const ext = '.' + fileName.split('.').pop().toLowerCase();
  return CONFIG.SUPPORTED_AUDIO_EXTENSIONS.includes(ext);
}

function isVideoExtension(fileName) {
  if (!fileName) return false;
  const ext = '.' + fileName.split('.').pop().toLowerCase();
  return CONFIG.SUPPORTED_VIDEO_EXTENSIONS.includes(ext);
}

function isPdfFile(mimeType, fileName) {
  if (mimeType === 'application/pdf') return true;
  if (fileName && fileName.toLowerCase().endsWith('.pdf')) return true;
  return false;
}

function getFileType(mimeType, fileName) {
  if (isPdfFile(mimeType, fileName)) return 'pdf';
  if (isAudioMime(mimeType) || isAudioExtension(fileName)) return 'audio';
  if (isVideoMime(mimeType) || isVideoExtension(fileName)) return 'video';
  return 'unknown';
}

function isQuestion(text) {
  if (!text) return false;
  const lowerText = text.toLowerCase().trim();

  if (lowerText.endsWith('?')) return true;

  const questionStarters = [
    'what', 'why', 'how', 'when', 'where', 'who', 'which', 'whose', 'whom',
    'is ', 'are ', 'was ', 'were ', 'do ', 'does ', 'did ', 'will ', 'would ',
    'can ', 'could ', 'should ', 'shall ', 'may ', 'might ', 'have ', 'has ',
    'explain', 'tell me', 'describe', 'clarify', 'elaborate', 'meaning of',
    'what\'s', 'what is', 'what are', 'what does', 'what do',
    'is this', 'is it', 'is there', 'are there', 'does this', 'does it'
  ];

  for (const starter of questionStarters) {
    if (lowerText.startsWith(starter)) return true;
  }

  const questionPhrases = [
    'what does', 'what is', 'what are', 'can you explain', 'could you explain',
    'please explain', 'i don\'t understand', 'what about', 'how about',
    'is it', 'are they', 'does it mean', 'does this mean', 'mean by',
    'significance of', 'implications of', 'serious', 'normal', 'abnormal'
  ];

  for (const phrase of questionPhrases) {
    if (lowerText.includes(phrase)) return true;
  }

  return false;
}

const sessionSchema = new mongoose.Schema({
  key: { type: String, required: true, unique: true },
  value: { type: mongoose.Schema.Types.Mixed, required: true },
  updatedAt: { type: Date, default: Date.now }
}, { collection: 'whatsapp_sessions' });

sessionSchema.index({ updatedAt: 1 }, { expireAfterSeconds: 86400 * 30 });

let SessionModel;

// ======================================================================
// 🗄️ PERSISTENT MEDIA BUFFER SCHEMA (MongoDB + RAM Backup)
// ======================================================================
const pendingMediaSchema = new mongoose.Schema({
  chatId: { type: String, required: true, index: true },
  senderId: { type: String, required: true, index: true },
  senderName: String,
  messageId: { type: String },
  type: String,
  data: String,
  content: String,
  mimeType: String,
  caption: String,
  fileName: String,
  status: { type: String, enum: ['pending', 'processing', 'completed', 'failed'], default: 'pending' },
  processed: { type: Boolean, default: false },
  createdAt: { type: Date, default: Date.now }
}, { collection: 'whatsapp_pending_media' });

pendingMediaSchema.index({ createdAt: 1 }, { expireAfterSeconds: 86400 * 7 });
pendingMediaSchema.index({ chatId: 1, senderId: 1, processed: 1, status: 1 });

let PendingMediaModel;
function getPendingMediaModel() {
  if (!PendingMediaModel && mongoose.connection && mongoose.connection.readyState === 1) {
    PendingMediaModel = mongoose.model('PendingMedia', pendingMediaSchema);
  }
  return PendingMediaModel;
}

const mediaViewerSchema = new mongoose.Schema({
  viewerId: { type: String, required: true, unique: true },
  media: [{ type: mongoose.Schema.Types.Mixed, _id: false }],
  byteSize: { type: Number, default: 0 },
  createdAt: { type: Number, default: Date.now },
  expiresAt: { type: Number, required: true },
  expireAt: { type: Date, required: true },
  profileText: { type: String, default: '' },
  brief: { type: String, default: '' },
  study: { type: String, default: '' },
  alerts: [{ type: String }]
}, { collection: 'whatsapp_media_viewers' });

mediaViewerSchema.index({ expireAt: 1 }, { expireAfterSeconds: 0 });

let MediaViewerModel;
function getMediaViewerModel() {
  if (!MediaViewerModel && mongoose.connection && mongoose.connection.readyState === 1) {
    MediaViewerModel = mongoose.model('MediaViewer', mediaViewerSchema);
  }
  return MediaViewerModel;
}


async function useMongoDBAuthState() {
  if (!SessionModel) {
    SessionModel = mongoose.model('Session', sessionSchema);
  }

  const MISSING_KEY_SENTINEL = Symbol('MISSING_KEY');
  const MAX_KEY_CACHE_SIZE = 5000;
  const keyCache = new Map();
  let pendingWrites = new Map();
  let flushTimer = null;
  let lastSavedCredsSerialized = null;

  const setKeyCache = (key, val) => {
    if (keyCache.has(key)) {
      keyCache.delete(key);
    }
    keyCache.set(key, val);
    while (keyCache.size > MAX_KEY_CACHE_SIZE) {
      const oldestKey = keyCache.keys().next().value;
      if (oldestKey === 'auth_creds') {
        const credsVal = keyCache.get('auth_creds');
        keyCache.delete('auth_creds');
        keyCache.set('auth_creds', credsVal);
        continue;
      }
      keyCache.delete(oldestKey);
    }
  };

  const serializeData = (data) => {
    return JSON.stringify(data, (k, v) => {
      if (typeof v === 'bigint') return { type: 'BigInt', value: v.toString() };
      if (v instanceof Uint8Array) return { type: 'Uint8Array', value: Array.from(v) };
      if (Buffer.isBuffer(v)) return { type: 'Buffer', value: Array.from(v) };
      return v;
    });
  };

  const deserializeData = (valueStr) => {
    if (!valueStr) return null;
    return JSON.parse(valueStr, (k, v) => {
      if (v && typeof v === 'object') {
        if (v.type === 'BigInt') return BigInt(v.value);
        if (v.type === 'Uint8Array') return new Uint8Array(v.data || v.value);
        if (v.type === 'Buffer') return Buffer.from(v.data || v.value);
      }
      return v;
    });
  };

  const flushPendingWrites = async () => {
    if (flushTimer) {
      clearTimeout(flushTimer);
      flushTimer = null;
    }
    if (pendingWrites.size === 0) return;
    const batch = Array.from(pendingWrites.entries());
    pendingWrites.clear();

    let wroteCreds = false;
    const bulkOps = batch.map(([key, val]) => {
      if (val === null) {
        return { deleteOne: { filter: { key } } };
      }
      if (key === 'auth_creds') wroteCreds = true;
      return {
        updateOne: {
          filter: { key },
          update: { $set: { key, value: val, updatedAt: new Date() } },
          upsert: true
        }
      };
    });

    try {
      await SessionModel.bulkWrite(bulkOps, { ordered: false });
      if (wroteCreds) {
        log('💾', 'Credentials saved to MongoDB');
      }
    } catch (err) {
      for (const [k, v] of batch) {
        if (!pendingWrites.has(k)) {
          pendingWrites.set(k, v);
        }
      }
      log('⚠️', `MongoDB bulk write error: ${err.message}`);
    }
  };

  const scheduleFlush = (delayMs = 5000) => {
    if (!flushTimer) {
      flushTimer = setTimeout(async () => {
        flushTimer = null;
        try {
          await flushPendingWrites();
        } catch (err) {
          log('⚠️', `flushPendingWrites error: ${err.message}`);
        }
      }, delayMs);
      flushTimer.unref?.();
    }
  };

  const writeData = async (key, data) => {
    try {
      const serialized = serializeData(data);
      setKeyCache(key, data);
      pendingWrites.set(key, serialized);
      scheduleFlush();
    } catch (error) {
      log('❌', `MongoDB cache error: ${error.message}`);
    }
  };

  const readData = async (key) => {
    try {
      if (keyCache.has(key)) {
        const cached = keyCache.get(key);
        setKeyCache(key, cached);
        return cached === MISSING_KEY_SENTINEL ? null : cached;
      }
      const doc = await SessionModel.findOne({ key }, { value: 1 }).lean();
      if (!doc || !doc.value) {
        setKeyCache(key, MISSING_KEY_SENTINEL);
        return null;
      }

      if (key === 'auth_creds' && typeof doc.value === 'string') {
        lastSavedCredsSerialized = doc.value;
      }
      const parsed = deserializeData(doc.value);
      setKeyCache(key, parsed || MISSING_KEY_SENTINEL);
      return parsed;
    } catch (error) {
      log('❌', `MongoDB read error: ${error.message}`);
      return null;
    }
  };

  const removeData = async (key) => {
    try {
      setKeyCache(key, MISSING_KEY_SENTINEL);
      pendingWrites.set(key, null);
      scheduleFlush();
    } catch (error) {
      log('❌', `MongoDB delete error: ${error.message}`);
    }
  };

  const clearAll = async () => {
    try {
      if (flushTimer) {
        clearTimeout(flushTimer);
        flushTimer = null;
      }
      keyCache.clear();
      pendingWrites.clear();
      lastSavedCredsSerialized = null;
      await SessionModel.deleteMany({});
      log('🗑', 'Cleared all MongoDB sessions');
    } catch (error) {
      log('❌', `MongoDB clear error: ${error.message}`);
    }
  };

  const clearSessionKeys = async () => {
    try {
      for (const k of Array.from(keyCache.keys())) {
        if (k.startsWith('key_')) keyCache.delete(k);
      }
      for (const k of Array.from(pendingWrites.keys())) {
        if (k.startsWith('key_')) pendingWrites.delete(k);
      }
      const result = await SessionModel.deleteMany({
        key: { $regex: /^key_/ }
      });
      log('🗑', `Cleared ${result.deletedCount} signal session keys from MongoDB`);
    } catch (error) {
      log('❌', `MongoDB session key clear error: ${error.message}`);
    }
  };

  let creds = await readData('auth_creds');

  if (!creds) {
    const { initAuthCreds } = await import('@whiskeysockets/baileys');
    creds = initAuthCreds();
    const serialized = serializeData(creds);
    await SessionModel.updateOne(
      { key: 'auth_creds' },
      { $set: { key: 'auth_creds', value: serialized, updatedAt: new Date() } },
      { upsert: true }
    );
    lastSavedCredsSerialized = serialized;
    keyCache.set('auth_creds', creds);
    log('🔑', 'Created new auth credentials');
  } else {
    log('🔑', 'Loaded existing auth credentials from MongoDB');
  }

  return {
    state: {
      creds,
      keys: {
        get: async (type, ids) => {
          const data = {};
          const missingIds = [];
          for (const id of ids) {
            const key = `key_${type}_${id}`;
            if (keyCache.has(key)) {
              const cached = keyCache.get(key);
              if (cached !== MISSING_KEY_SENTINEL) {
                data[id] = cached;
              }
            } else {
              missingIds.push(id);
            }
          }

          if (missingIds.length > 0) {
            try {
              const keysToFind = missingIds.map(id => `key_${type}_${id}`);
              const docs = await SessionModel.find({ key: { $in: keysToFind } }, { key: 1, value: 1 }).lean();
              const foundKeys = new Set();
              for (const doc of docs) {
                foundKeys.add(doc.key);
                const id = doc.key.replace(`key_${type}_`, '');
                const parsed = deserializeData(doc.value);
                if (parsed) {
                  data[id] = parsed;
                  setKeyCache(doc.key, parsed);
                } else {
                  setKeyCache(doc.key, MISSING_KEY_SENTINEL);
                }
              }
              for (const k of keysToFind) {
                if (!foundKeys.has(k)) {
                  setKeyCache(k, MISSING_KEY_SENTINEL);
                }
              }
            } catch (err) {
              log('⚠️', `MongoDB batch get error: ${err.message}`);
            }
          }
          return data;
        },
        set: async (data) => {
          for (const [type, entries] of Object.entries(data)) {
            for (const [id, value] of Object.entries(entries)) {
              const key = `key_${type}_${id}`;
              if (value) {
                setKeyCache(key, value);
                pendingWrites.set(key, serializeData(value));
              } else {
                setKeyCache(key, MISSING_KEY_SENTINEL);
                pendingWrites.set(key, null);
              }
            }
          }
          scheduleFlush();
        }
      }
    },
    saveCreds: async () => {
      try {
        const serialized = serializeData(creds);
        if (serialized === lastSavedCredsSerialized) {
          return;
        }
        lastSavedCredsSerialized = serialized;
        setKeyCache('auth_creds', creds);
        pendingWrites.set('auth_creds', serialized);
        scheduleFlush();
      } catch (e) {
        log('❌', `Save creds error: ${e.message}`);
      }
    },
    flushNow: flushPendingWrites,
    clearAll,
    clearSessionKeys
  };
}

const chatMediaBuffers = new Map();
const chatTimeouts = new Map();
const chatContexts = new Map();
const botMessageIds = new Map();

// ======================================================================
// 🆔 MESSAGE DEDUPLICATION (prevents duplicate processing after reconnects)
// ======================================================================
const processedMessageIds = new Set();
const MAX_PROCESSED_IDS = 5000;

function isMessageAlreadyProcessed(msgId) {
  if (!msgId) return false;
  if (processedMessageIds.has(msgId)) {
    return true;
  }
  processedMessageIds.add(msgId);
  // Prevent unbounded growth
  if (processedMessageIds.size > MAX_PROCESSED_IDS) {
    const arr = Array.from(processedMessageIds);
    arr.slice(0, Math.floor(MAX_PROCESSED_IDS / 2)).forEach(id => processedMessageIds.delete(id));
  }
  return false;
}
// ======================================================================

// ======================================================================
// 🔄 PENDING EMPTY MESSAGES TRACKER (for source group retry)
// ======================================================================
const pendingEmptyMessages = new Map(); // msgId -> { msg, retryCount, chatId, timestamp }
// ======================================================================

let sock = null;
let isConnected = false;
let qrCodeDataURL = null;
let pairingCode = null;
let processedCount = 0;
let botStatus = 'Starting...';
let lastError = null;
let mongoConnected = false;
let authState = null;

let makeWASocket, DisconnectReason, downloadMediaMessage, fetchLatestBaileysVersion, fetchLatestWaWebVersion;


const DOWNLOAD_MEDIA_TIMEOUT_MS = 45000;

async function downloadMediaWithRetry(msg, maxRetries = 5, backoffBaseMs = 1500) {
  let attempt = 0;
  while (attempt < maxRetries) {
    let timer = null;
    try {
      const buffer = await Promise.race([
        downloadMediaMessage(
          msg,
          'buffer',
          { options: { timeout: 30000 }, timeout: 30000 },
          { logger: pino({ level: 'silent' }), reuploadRequest: sock?.updateMediaMessage }
        ),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('Media download timed out after 45s')), DOWNLOAD_MEDIA_TIMEOUT_MS);
          timer.unref?.();
        })
      ]);
      if (timer) clearTimeout(timer);
      if (buffer && buffer.length > 0) return buffer;
      throw new Error('Downloaded empty media buffer');
    } catch (err) {
      if (timer) clearTimeout(timer);
      attempt++;
      log('⚠️', `Media download attempt ${attempt}/${maxRetries} failed: ${err.message}`);
      if (attempt >= maxRetries) throw err;
      const delay = backoffBaseMs * Math.pow(2, attempt);
      await new Promise(res => setTimeout(res, delay));
    }
  }
  return null;
}

const recentLogs = [];
const recentIncomingMessages = [];

function log(emoji, message) {
  const time = new Date().toISOString();
  const entry = `[${time}] ${emoji} ${message}`;
  console.log(entry);
  recentLogs.push(entry);
  if (recentLogs.length > 200) recentLogs.shift();
}

process.on('unhandledRejection', (reason) => {
  log('💥', `UNHANDLED REJECTION: ${reason?.stack || reason?.message || String(reason)}`);
});

process.on('uncaughtException', (err) => {
  log('💥', `UNCAUGHT EXCEPTION: ${err?.stack || err?.message || String(err)}`);
});

function recordIncomingMessage(info) {
  recentIncomingMessages.push({
    timestamp: new Date().toISOString(),
    ...info
  });
  if (recentIncomingMessages.length > 50) recentIncomingMessages.shift();
}


function getSenderId(msg) {
  return msg.key.participant || msg.key.remoteJid;
}

function getSenderName(msg) {
  const senderId = getSenderId(msg);
  const phone = senderId.split('@')[0];
  return msg.pushName || phone;
}

function getShortSenderId(senderId) {
  if (!senderId) return 'unknown';
  const phone = senderId.split('@')[0];
  if (phone.length > 6) {
    return phone.slice(-4);
  }
  return phone;
}

function getValidMentions(id) {
  return (id && !id.endsWith('@lid')) ? [id] : [];
}


// ======================================================================
// 📥 ZERO-EGRESS RAM-FIRST USER MEDIA BUFFER MANAGEMENT
// ======================================================================
async function addToUserBuffer(chatId, senderId, mediaItem, msgId = null, senderName = '') {
  // RAM buffer for instant, lossless media handling with zero network egress
  if (!chatMediaBuffers.has(chatId)) chatMediaBuffers.set(chatId, new Map());
  const chatBuf = chatMediaBuffers.get(chatId);
  if (!chatBuf.has(senderId)) chatBuf.set(senderId, []);
  const buf = chatBuf.get(senderId);
  buf.push(mediaItem);

  // Store lightweight metadata in MongoDB for tracking without duplicate multi-MB binary upload
  const model = getPendingMediaModel();
  if (model) {
    try {
      await model.create({
        chatId,
        senderId,
        senderName,
        messageId: msgId || crypto.randomBytes(8).toString('hex'),
        type: mediaItem.type,
        data: (mediaItem.type === 'text') ? (mediaItem.data || '') : '',
        content: mediaItem.content || '',
        mimeType: mediaItem.mimeType,
        caption: mediaItem.caption || '',
        fileName: mediaItem.fileName || '',
        status: 'pending',
        processed: false
      });
    } catch (err) {
      // Non-blocking metadata logging
    }
  }

  return buf.length;
}

async function clearUserBuffer(chatId, senderId) {
  let ramItems = [];
  if (chatMediaBuffers.has(chatId)) {
    const chatBuf = chatMediaBuffers.get(chatId);
    if (chatBuf.has(senderId)) {
      ramItems = chatBuf.get(senderId);
      chatBuf.delete(senderId);
    }
  }

  const model = getPendingMediaModel();
  if (model) {
    try {
      await model.deleteMany({ chatId, senderId });
    } catch (err) {
      log('⚠️', 'MongoDB clearUserBuffer cleanup error: ' + err.message);
    }
  }

  return ramItems;
}

async function markUserBufferCompleted(chatId, senderId) {
  const model = getPendingMediaModel();
  if (model) {
    try {
      await model.deleteMany({ chatId, senderId });
    } catch (err) {
      log('⚠️', 'Error marking user buffer completed: ' + err.message);
    }
  }
}

async function markUserBufferFailed(chatId, senderId) {
  const model = getPendingMediaModel();
  if (model) {
    try {
      await model.deleteMany({ chatId, senderId });
    } catch (err) {
      log('⚠️', 'Error marking user buffer failed: ' + err.message);
    }
  }
}

async function getUserBufferCount(chatId, senderId) {
  if (chatMediaBuffers.has(chatId) && chatMediaBuffers.get(chatId).has(senderId)) {
    return chatMediaBuffers.get(chatId).get(senderId).length;
  }
  return 0;
}

async function getTotalBufferStats(chatId) {
  const stats = { users: 0, images: 0, pdfs: 0, audio: 0, video: 0, texts: 0, total: 0 };
  if (chatMediaBuffers.has(chatId)) {
    const chatBuf = chatMediaBuffers.get(chatId);
    stats.users = chatBuf.size;
    for (const [_, items] of chatBuf) {
      for (const d of items) {
        if (d.type === 'image') stats.images++;
        else if (d.type === 'pdf') stats.pdfs++;
        else if (d.type === 'audio' || d.type === 'voice') stats.audio++;
        else if (d.type === 'video') stats.video++;
        else if (d.type === 'text') stats.texts++;
        stats.total++;
      }
    }
  }
  return stats;
}

// ======================================================================
// 🧠 HELPER: Smart Grouping by Caption
// ======================================================================
function groupMediaSmartly(mediaFiles) {
  const distinctIdentifiers = new Set();
  mediaFiles.forEach(f => {
    const textIdentifier = (f.caption || (f.type === 'text' ? f.content : '')).trim();
    if (textIdentifier) {
      distinctIdentifiers.add(textIdentifier);
    }
  });

  if (distinctIdentifiers.size <= 1) {
    return [mediaFiles];
  }

  const batches = [];
  let currentBatch = [];
  let activeIdentifier = null;

  for (const file of mediaFiles) {
    const fileIdentifier = (file.caption || (file.type === 'text' ? file.content : '')).trim();

    if (fileIdentifier && fileIdentifier !== activeIdentifier) {
      if (currentBatch.length > 0) {
        batches.push(currentBatch);
      }
      currentBatch = [file];
      activeIdentifier = fileIdentifier;
    } else {
      currentBatch.push(file);

      if (!activeIdentifier && fileIdentifier) {
        activeIdentifier = fileIdentifier;
      }
    }
  }

  if (currentBatch.length > 0) {
    batches.push(currentBatch);
  }

  return batches;
}

// ======================================================================
// 🔄 UPDATED TIMEOUT LOGIC (Includes Smart Batching & Target Groups)
// ======================================================================
function resetUserTimeout(chatId, senderId, senderName) {
  if (!chatTimeouts.has(chatId)) {
    chatTimeouts.set(chatId, new Map());
  }
  const chatTimeoutMap = chatTimeouts.get(chatId);

  if (chatTimeoutMap.has(senderId)) {
    clearTimeout(chatTimeoutMap.get(senderId));
  }

  const isCTGroup = chatId === CONFIG.GROUPS.CT_SOURCE || chatId === CONFIG.GROUPS.CT_TARGET;
  const isMRIGroup = chatId === CONFIG.GROUPS.MRI_SOURCE || chatId === CONFIG.GROUPS.MRI_TARGET;
  const isAutoGroup = isCTGroup || isMRIGroup;

  const delay = isAutoGroup ? CONFIG.AUTO_PROCESS_DELAY_MS : CONFIG.MEDIA_TIMEOUT_MS;

  const shortId = getShortSenderId(senderId);

  const timeoutCallback = async () => {
    try {
      if (isAutoGroup) {
        const mediaFiles = await clearUserBuffer(chatId, senderId);
        if (mediaFiles.length > 0) {
          log('⏱️', `Auto-processing ${mediaFiles.length} item(s) from Auto Group (${isCTGroup ? 'CT' : 'MRI'})`);

          const targetChatId = isCTGroup ? CONFIG.GROUPS.CT_TARGET : CONFIG.GROUPS.MRI_TARGET;

          if (targetChatId) {
            const batches = groupMediaSmartly(mediaFiles);

            if (batches.length > 1) {
              log('🔀', `Detected ${batches.length} distinct patient contexts. Processing separately.`);
            }

            for (let i = 0; i < batches.length; i++) {
              const batch = batches[i];
              if (batch.length === 0) continue;

              log('▶️', `Processing Batch ${i+1}/${batches.length} (${batch.length} files)`);

              await processMedia(getActiveSock(), chatId, batch, false, null, senderId, senderName, null, 3, false, targetChatId);

              if (i < batches.length - 1) {
                await new Promise(r => setTimeout(r, 2000));
              }
            }

          } else {
            log('⚠️', 'Target group not configured for this source!');
          }
        }
      } else {
        const clearedItems = await clearUserBuffer(chatId, senderId);
        if (clearedItems.length > 0) {
          log('⏰', `Auto-cleared ${clearedItems.length} item(s) for user ...${shortId} after timeout`);
        }
      }
    } catch (err) {
      log('❌', `Auto-processing error for user ...${shortId} in ${chatId}: ${err.message}`);
    } finally {
      chatTimeoutMap.delete(senderId);
    }
  };

  chatTimeoutMap.set(senderId, setTimeout(timeoutCallback, delay));
}

function clearUserTimeout(chatId, senderId) {
  if (chatTimeouts.has(chatId)) {
    const chatTimeoutMap = chatTimeouts.get(chatId);
    if (chatTimeoutMap.has(senderId)) {
      clearTimeout(chatTimeoutMap.get(senderId));
      chatTimeoutMap.delete(senderId);
    }
  }
}

const MAX_TOTAL_STORED_CONTEXTS = 40;

function storeContext(chatId, messageId, mediaFiles, response, senderId) {
  if (!chatContexts.has(chatId)) {
    chatContexts.set(chatId, new Map());
  }

  const contexts = chatContexts.get(chatId);

  if (contexts.size >= CONFIG.MAX_STORED_CONTEXTS) {
    const entries = Array.from(contexts.entries());
    entries.sort((a, b) => a[1].timestamp - b[1].timestamp);
    const toRemove = entries.slice(0, entries.length - CONFIG.MAX_STORED_CONTEXTS + 1);
    toRemove.forEach(([key]) => contexts.delete(key));
  }

  // Enforce global chatContexts bound across all chats to protect 512MB RAM
  let totalStored = 0;
  for (const map of chatContexts.values()) totalStored += map.size;
  while (totalStored >= MAX_TOTAL_STORED_CONTEXTS) {
    let oldestChat = null;
    let oldestMsgId = null;
    let oldestTs = Infinity;
    for (const [cId, map] of chatContexts.entries()) {
      for (const [mId, val] of map.entries()) {
        if ((val.timestamp || 0) < oldestTs) {
          oldestTs = val.timestamp || 0;
          oldestChat = cId;
          oldestMsgId = mId;
        }
      }
    }
    if (!oldestChat || !oldestMsgId) break;
    chatContexts.get(oldestChat).delete(oldestMsgId);
    if (chatContexts.get(oldestChat).size === 0) chatContexts.delete(oldestChat);
    totalStored--;
  }

  contexts.set(messageId, {
    mediaFiles: mediaFiles,
    response: response,
    timestamp: Date.now(),
    senderId: senderId
  });

  log('💾', `Stored context for message ${messageId.substring(0, 8)}...`);

  setTimeout(() => {
    if (chatContexts.has(chatId)) {
      const ctx = chatContexts.get(chatId);
      if (ctx.has(messageId)) {
        ctx.delete(messageId);
        if (ctx.size === 0) chatContexts.delete(chatId);
        log('🧹', `Cleaned up old context ${messageId.substring(0, 8)}...`);
      }
    }
  }, CONFIG.CONTEXT_RETENTION_MS).unref?.();
}

function getStoredContext(chatId, messageId) {
  if (!chatContexts.has(chatId)) return null;
  const contexts = chatContexts.get(chatId);
  if (!contexts.has(messageId)) return null;

  const context = contexts.get(messageId);

  if (Date.now() - context.timestamp > CONFIG.CONTEXT_RETENTION_MS) {
    contexts.delete(messageId);
    return null;
  }

  return context;
}

function trackBotMessage(chatId, messageId) {
  if (!botMessageIds.has(chatId)) {
    botMessageIds.set(chatId, new Set());
  }
  botMessageIds.get(chatId).add(messageId);

  const ids = botMessageIds.get(chatId);
  if (ids.size > 100) {
    const arr = Array.from(ids);
    arr.slice(0, 50).forEach(id => ids.delete(id));
  }
}

function isBotMessage(chatId, messageId) {
  if (!botMessageIds.has(chatId)) return false;
  return botMessageIds.get(chatId).has(messageId);
}

const sentBotMessageIds = new Set();
const MAX_SENT_BOT_IDS = 2000;

function trackBotSentMessageId(msgId) {
  if (!msgId) return;
  sentBotMessageIds.add(msgId);
  if (sentBotMessageIds.size > MAX_SENT_BOT_IDS) {
    const arr = Array.from(sentBotMessageIds);
    arr.slice(0, 500).forEach(id => sentBotMessageIds.delete(id));
  }
}

function isOurBotMessage(chatId, msgId) {
  if (!msgId) return false;
  if (sentBotMessageIds.has(msgId)) return true;
  if (isBotMessage(chatId, msgId)) return true;
  return false;
}

function isSelfChat(chatId) {
  if (!chatId || !sock?.user) return false;
  const cleanId = (id) => id ? String(id).split(':')[0].split('@')[0] : '';
  const myPhone = cleanId(sock.user.id);
  const myLid = cleanId(sock.user.lid);
  const target = cleanId(chatId);
  return Boolean((myPhone && target === myPhone) || (myLid && target === myLid));
}

let isShuttingDown = false;

function getActiveSock(preferredSock = null) {
  if (sock && typeof sock.sendMessage === 'function') {
    if (!preferredSock || sock !== preferredSock || isConnected) {
      return sock;
    }
  }
  return preferredSock || sock;
}

async function safeSendMessage(targetSock, jid, content, options = {}) {
  let current = getActiveSock(targetSock);
  if (!current?.sendMessage) {
    const canWaitForReconnect = !isShuttingDown && (isBotStarting || reconnectAttempts > 0);
    if (canWaitForReconnect) {
      const deadline = Date.now() + 25000;
      while (Date.now() < deadline && !isShuttingDown) {
        await new Promise(r => setTimeout(r, 1000));
        const candidate = getActiveSock(null);
        if (isConnected && candidate?.sendMessage) {
          current = candidate;
          break;
        }
      }
    }
  }
  if (!current?.sendMessage) {
    throw new Error('Socket not available for sendMessage');
  }

  let result;
  try {
    result = await current.sendMessage(jid, content, options);
  } catch (sendErr) {
    const errMsg = sendErr?.message || '';
    const isClosedErr = sendErr?.output?.statusCode === 428 || /Connection Closed|not open/i.test(errMsg);
    if (!isClosedErr || isShuttingDown) throw sendErr;

    let retrySock = (sock && sock !== current && typeof sock.sendMessage === 'function') ? sock : null;
    const isRealSocket = typeof current?.ws === 'object' || isBotStarting || reconnectAttempts > 0;
    if (!retrySock && isRealSocket) {
      const deadline = Date.now() + 25000;
      while (Date.now() < deadline && !isShuttingDown) {
        await new Promise(r => setTimeout(r, 1000));
        const candidate = getActiveSock(null);
        if (isConnected && candidate?.sendMessage && (candidate !== current || candidate?.ws?.readyState === 1)) {
          retrySock = candidate;
          break;
        }
      }
    }
    if (!retrySock?.sendMessage) throw sendErr;
    log('🔄', 'Retrying sendMessage on refreshed WhatsApp socket after transient close...');
    result = await retrySock.sendMessage(jid, content, options);
  }

  if (result?.key?.id) {
    trackBotSentMessageId(result.key.id);
    trackBotMessage(jid, result.key.id);
    if (typeof processedMessageIds !== 'undefined') {
      processedMessageIds.add(result.key.id);
    }
  }
  return result;
}

const FFMPEG_TIMEOUT_MS = 60000;

// === SMART VIDEO PROCESSING LOGIC (Oversample -> Filter) ===
async function extractFramesFromVideo(videoBuffer, targetFps = 3) {
  return new Promise((resolve, reject) => {
    const tempId = Math.random().toString(36).substring(7);
    const tempDir = os.tmpdir();
    const inputPath = join(tempDir, `input_${tempId}.mp4`);
    const outputPattern = join(tempDir, `frame_${tempId}_%03d.jpg`);
    let settled = false;
    let ffmpegCmd = null;

    const cleanup = () => {
      try {
        if (fs.existsSync(inputPath)) fs.unlinkSync(inputPath);
      } catch (e) {}
      try {
        const files = fs.readdirSync(tempDir).filter(f => f.startsWith(`frame_${tempId}_`));
        for (const file of files) {
          try { fs.unlinkSync(join(tempDir, file)); } catch (e) {}
        }
      } catch (e) {}
    };

    try {
      fs.writeFileSync(inputPath, videoBuffer);
    } catch (err) {
      cleanup();
      return reject(err);
    }

    const batchSize = 3;
    const inputFps = targetFps * batchSize;
    const videoFilter = `fps=${inputFps},thumbnail=${batchSize},scale='min(1280,iw)':-2`;

    log('🎬', `Smart Extract: Target ${targetFps}fps (Input ${inputFps}fps, Batch ${batchSize})`);

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try { ffmpegCmd?.kill?.('SIGKILL'); } catch (_) {}
      cleanup();
      reject(new Error(`FFmpeg frame extraction timed out after ${FFMPEG_TIMEOUT_MS / 1000}s`));
    }, FFMPEG_TIMEOUT_MS);
    timer.unref?.();

    ffmpegCmd = ffmpeg(inputPath)
      .outputOptions([
        `-vf ${videoFilter}`,
        '-vsync 0',
        '-q:v 5'
      ])
      .output(outputPattern)
      .on('end', () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        try {
          const files = fs.readdirSync(tempDir)
            .filter(f => f.startsWith(`frame_${tempId}_`) && f.endsWith('.jpg'));
          const frames = files.map(file => {
            const path = join(tempDir, file);
            const buffer = fs.readFileSync(path);
            return buffer.toString('base64');
          });

          cleanup();
          resolve(frames);
        } catch (err) {
          cleanup();
          reject(err);
        }
      })
      .on('error', (err) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        cleanup();
        reject(err);
      });
    ffmpegCmd.run();
  });
}
// ===================================

const app = express();
app.use(compression());
const PORT = process.env.PORT || 3000;

function setViewerSecurityHeaders(res) {
  res.setHeader('X-Robots-Tag', 'noindex, nofollow');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function extractSentenceMediaRefs(sentence, mediaCount) {
  const refs = [];
  if (!sentence || mediaCount <= 0) return refs;
  const addIdx = (n) => {
    const idx = parseInt(n, 10);
    if (idx >= 1 && idx <= mediaCount && !refs.includes(idx)) {
      refs.push(idx);
    }
  };
  const groupRegex = /[\[(]([^\]\)\n]*#\d+[^\]\)\n]*)[\])]/g;
  let gm;
  while ((gm = groupRegex.exec(sentence)) !== null) {
    const inside = gm[1];
    const rangeRegex = /#?(\d+)\s*[-–]\s*#?(\d+)/g;
    let rm;
    while ((rm = rangeRegex.exec(inside)) !== null) {
      const start = parseInt(rm[1], 10);
      const end = parseInt(rm[2], 10);
      if (start >= 1 && end >= start && end - start <= 20) {
        for (let k = start; k <= end; k++) addIdx(k);
      }
    }
    const numRegex = /#(\d+)/g;
    let nm;
    while ((nm = numRegex.exec(inside)) !== null) {
      addIdx(nm[1]);
    }
  }
  const looseRegex = /(?:^|[\s,;:/])#(\d+)(?=$|[\s.,;:/)\]])/g;
  let lm;
  while ((lm = looseRegex.exec(sentence)) !== null) {
    addIdx(lm[1]);
  }
  return refs;
}

function parseRequestedFileIndices(filesParam, mediaCount) {
  if (!filesParam || mediaCount <= 0) return [];
  const raw = Array.isArray(filesParam) ? filesParam.join(',') : String(filesParam);
  const refs = extractSentenceMediaRefs(
    raw.split(/[\s,;]+/).filter(Boolean).map(t => (t.startsWith('#') ? t : `#${t}`)).join(' '),
    mediaCount
  );
  return refs;
}

function renderMediaCardsMarkup(media, viewerId, activeSet = null) {
  let mediaHtml = '';
  const isSubsetFocused = activeSet && activeSet.size > 0;
  media.forEach((m, index) => {
    const num = index + 1;
    const cardId = `media-${num}`;
    const isVisible = !isSubsetFocused || activeSet.has(num);
    const hiddenStyle = isVisible ? '' : ' style="display:none;"';
    const mediaSrcUrl = `/media/${viewerId}/${index}`;
    const srcAttr = isVisible ? `src="${mediaSrcUrl}"` : `data-defer-src="${mediaSrcUrl}"`;
    const caption = m.caption ? `<div class="caption">${escapeHtml(m.caption)}</div>` : '';
    const fileName = m.fileName ? `<div class="filename">${escapeHtml(m.fileName)}</div>` : '';

    if (m.type === 'image') {
      mediaHtml += `
        <div class="media-item" id="${cardId}"${hiddenStyle}>
            <div class="media-index">#${num} — Image</div>
            ${caption}${fileName}
            <img ${srcAttr} alt="Source Image ${num}" onclick="openFullscreen(this)">
        </div>`;
    } else if (m.type === 'pdf') {
      mediaHtml += `
        <div class="media-item" id="${cardId}"${hiddenStyle}>
            <div class="media-index">#${num} — PDF</div>
            ${caption}${fileName}
            <iframe ${srcAttr} class="pdf-frame"></iframe>
            <a href="${mediaSrcUrl}" download="${escapeHtml(m.fileName || 'document.pdf')}" class="download-btn">⬇️ Download PDF</a>
        </div>`;
    } else if (m.type === 'audio' || m.type === 'voice') {
      mediaHtml += `
        <div class="media-item" id="${cardId}"${hiddenStyle}>
            <div class="media-index">#${num} — ${m.type === 'voice' ? 'Voice Note' : 'Audio'}</div>
            ${caption}${fileName}
            <audio controls ${srcAttr} style="width:100%;"></audio>
        </div>`;
    } else if (m.type === 'video') {
      mediaHtml += `
        <div class="media-item" id="${cardId}"${hiddenStyle}>
            <div class="media-index">#${num} — Video</div>
            ${caption}${fileName}
            <video controls ${srcAttr} style="width:100%; max-height:500px;"></video>
        </div>`;
    }
  });
  return mediaHtml;
}

function splitCitedClausesOutsideBrackets(text) {
  const input = String(text || '').trim();
  if (!input) return [];
  const clauses = [];
  let current = '';
  let depth = 0;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (ch === '[' || ch === '(') depth++;
    else if ((ch === ']' || ch === ')') && depth > 0) depth--;
    current += ch;
    if (depth === 0 && (ch === ',' || ch === ';' || ch === '.') && (i + 1 >= input.length || /\s/.test(input[i + 1]))) {
      const cleaned = current.trim();
      if (cleaned) clauses.push(cleaned);
      current = '';
    }
  }
  const tail = current.trim();
  if (tail) clauses.push(tail);
  return clauses;
}

function renderCitedSegmentsHtml(segments, mediaCount, requestedFiles = []) {
  return segments.map((seg) => {
    const refs = extractSentenceMediaRefs(seg, mediaCount);
    const effectiveRefs = refs.length > 0 ? refs : (mediaCount === 1 ? [1] : []);
    if (effectiveRefs.length > 0) {
      const refsJson = JSON.stringify(effectiveRefs);
      const filesQuery = effectiveRefs.join(',');
      const isActiveSeg = requestedFiles.length > 0 && requestedFiles.length === effectiveRefs.length && effectiveRefs.every(r => requestedFiles.includes(r));
      const badgesHtml = effectiveRefs
        .map(r => `<button type="button" class="claim-badge" data-target="${r}" onclick="focusMedia([${r}], this, event)">#${r} only ↗</button>`)
        .join('');
      return `<span class="claim-item"><a href="?files=${filesQuery}" class="claim-link${isActiveSeg ? ' active-claim' : ''}" data-files="${filesQuery}" onclick="return focusMedia(${refsJson}, this, event);">${escapeHtml(seg)}</a> ${badgesHtml}</span>`;
    }
    return `<span class="claim-item"><span>${escapeHtml(seg)}</span></span>`;
  }).join(' ');
}

function renderInteractiveProfileHtml(entry, requestedFiles = []) {
  const rawProfile = String(entry?.profileText || '').trim();
  const rawBrief = String(entry?.brief || '').trim();
  if (!rawProfile && !rawBrief && (!Array.isArray(entry?.alerts) || entry.alerts.length === 0)) {
    return '';
  }
  const mediaCount = Array.isArray(entry?.media) ? entry.media.length : 0;
  const cleanText = rawProfile.replace(/^\*/, '').replace(/\*$/, '').trim();
  const sentences = cleanText
    .split(/(?<=[.!?])\s+(?=[A-Z0-9\[(])/)
    .map(s => s.trim())
    .filter(Boolean);

  const sentenceChips = renderCitedSegmentsHtml(sentences, mediaCount, requestedFiles);
  const briefHtml = rawBrief
    ? `<div class="brief-box"><div class="brief-label">⚡ Clinical Brief — tap any phrase to view ONLY its cited image(s)</div><div class="brief-text">${renderCitedSegmentsHtml(splitCitedClausesOutsideBrackets(rawBrief), mediaCount, requestedFiles)}</div></div>`
    : '';

  const alertsHtml = (Array.isArray(entry?.alerts) && entry.alerts.length > 0)
    ? `<div class="alerts-box">${entry.alerts.map(a => {
        const alertRefs = extractSentenceMediaRefs(a, mediaCount);
        const alertBadges = alertRefs
          .map(r => `<button type="button" class="claim-badge" data-target="${r}" onclick="focusMedia([${r}], this, event)">Verify #${r} ↗</button>`)
          .join('');
        return `<div class="alert-item"><span>${escapeHtml(a)}</span>${alertBadges ? ` ${alertBadges}` : ''}</div>`;
      }).join('')}</div>`
    : '';

  const filterBarHtml = mediaCount > 1
    ? `<div class="jump-bar"><button type="button" class="jump-pill${requestedFiles.length === 0 ? ' active' : ''}" onclick="showAllMedia(this)">All (${mediaCount})</button>${Array.from({ length: mediaCount }, (_, idx) => {
        const n = idx + 1;
        const isSingleActive = requestedFiles.length === 1 && requestedFiles[0] === n;
        return `<button type="button" class="jump-pill${isSingleActive ? ' active' : ''}" data-pill="${n}" onclick="focusMedia([${n}], this, event)">#${n}</button>`;
      }).join('')}</div>`
    : '';

  return `
    <div class="profile-card" id="profileTop">
      <div class="profile-title">🩺 Clickable Clinical Profile — tap any highlighted sentence to view ONLY its cited image(s)</div>
      ${alertsHtml}
      ${briefHtml}
      <div class="profile-sentences">${sentenceChips}</div>
      ${filterBarHtml}
    </div>`;
}

// ======================================================================
// 🔗 MEDIA VIEWER ROUTE
// ======================================================================
app.get('/view/:viewerId', async (req, res) => {
  setViewerSecurityHeaders(res);
  const { viewerId } = req.params;
  const { status: viewerStatus, entry } = await getViewerEntry(viewerId);

  if (viewerStatus === 'missing') {
    return res.status(404).send(`
    <!DOCTYPE html>
    <html>
    <head>
        <title>Link Expired</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <meta name="robots" content="noindex, nofollow">
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; background: #1a1a2e; color: white; }
            .container { text-align: center; padding: 40px; }
            .icon { font-size: 64px; margin-bottom: 20px; }
            h1 { color: #e94560; }
            p { color: #aaa; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="icon">⏰</div>
            <h1>Link Expired or Invalid</h1>
            <p>This media viewer link has expired (48 hour limit) or the server restarted/rotated.</p>
        </div>
    </body>
    </html>`);
  }

  if (viewerStatus === 'expired' || !entry) {
    return res.status(410).send(`
    <!DOCTYPE html>
    <html>
    <head>
        <title>Link Expired</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <meta name="robots" content="noindex, nofollow">
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; background: #1a1a2e; color: white; }
            .container { text-align: center; padding: 40px; }
            .icon { font-size: 64px; margin-bottom: 20px; }
            h1 { color: #e94560; }
            p { color: #aaa; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="icon">⏰</div>
            <h1>Link Expired</h1>
            <p>This media viewer link has expired (48 hour limit).</p>
        </div>
    </body>
    </html>`);
  }

  const media = entry.media;
  const remainingMs = entry.expiresAt - Date.now();
  const remainingHours = Math.floor(remainingMs / 3600000);
  const remainingMins = Math.floor((remainingMs % 3600000) / 60000);
  const maxAgeSeconds = Math.max(0, Math.floor(remainingMs / 1000));

  res.setHeader('Cache-Control', `public, max-age=${maxAgeSeconds}`);

  const requestedFiles = parseRequestedFileIndices(req.query?.files || req.query?.file, media.length);
  const activeSet = requestedFiles.length > 0 ? new Set(requestedFiles) : null;
  const mediaHtml = renderMediaCardsMarkup(media, viewerId, activeSet);
  const interactiveProfileHtml = renderInteractiveProfileHtml(entry, requestedFiles);
  const filterBannerStyle = requestedFiles.length > 0 ? 'display:flex;' : 'display:none;';
  const filterBannerText = requestedFiles.length > 0
    ? `🎯 Showing ONLY cited media: ${requestedFiles.map(n => `#${n}`).join(', ')} (${requestedFiles.length} of ${media.length})`
    : '';

  res.send(`
    <!DOCTYPE html>
    <html>
    <head>
        <title>Source Media Viewer</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <meta name="robots" content="noindex, nofollow">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: #0f0f1a;
                color: #e0e0e0;
                padding: 10px;
            }
            .header {
                text-align: center;
                padding: 20px 10px;
                background: linear-gradient(135deg, #1a1a2e, #16213e);
                border-radius: 12px;
                margin-bottom: 15px;
                border: 1px solid #333;
            }
            .header h1 { font-size: 20px; color: #25D366; margin-bottom: 8px; }
            .header .meta { font-size: 12px; color: #888; }
            .header .expiry { font-size: 11px; color: #e94560; margin-top: 5px; }
            .profile-card {
                background: #16213e;
                border: 1px solid #2a3a5e;
                border-radius: 12px;
                padding: 14px;
                margin-bottom: 15px;
            }
            .profile-title { font-size: 13px; font-weight: 700; color: #25D366; margin-bottom: 10px; }
            .alerts-box { margin-bottom: 10px; display: flex; flex-direction: column; gap: 6px; }
            .alert-item { background: rgba(251, 191, 36, 0.14); border-left: 3px solid #fbbf24; padding: 7px 10px; border-radius: 6px; font-size: 13px; color: #fef3c7; }
            .brief-box { background: rgba(15, 23, 42, 0.65); border: 1px solid #2a3a5e; border-left: 3px solid #38bdf8; border-radius: 8px; padding: 9px 11px; margin-bottom: 11px; }
            .brief-label { font-size: 12px; font-weight: 700; color: #38bdf8; margin-bottom: 5px; }
            .brief-text { line-height: 1.75; font-size: 13.5px; }
            .profile-sentences { line-height: 1.8; font-size: 14px; }
            .claim-item { margin-right: 4px; }
            .claim-link {
                color: #e2e8f0;
                text-decoration: none;
                border-bottom: 1.5px solid rgba(37, 211, 102, 0.55);
                padding: 2px 3px;
                border-radius: 4px;
                cursor: pointer;
                transition: background 0.15s, color 0.15s;
            }
            .claim-link:hover, .claim-link.active-claim {
                background: rgba(37, 211, 102, 0.22);
                color: #ffffff;
            }
            .return-flash {
                outline: 2px solid #facc15;
                outline-offset: 2px;
                background: rgba(250, 204, 21, 0.22) !important;
                border-radius: 5px;
            }
            .claim-badge {
                display: inline-block;
                border: 1px solid rgba(37, 211, 102, 0.45);
                font-size: 11px;
                font-weight: 600;
                color: #25D366;
                background: rgba(37, 211, 102, 0.14);
                padding: 1px 7px;
                border-radius: 999px;
                margin: 0 3px;
                cursor: pointer;
            }
            .claim-badge:hover { background: rgba(37, 211, 102, 0.28); }
            .jump-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; padding-top: 8px; border-top: 1px solid #2a3a5e; }
            .jump-pill { border: 1px solid #35476e; background: #0f172a; color: #cbd5e1; padding: 3px 9px; border-radius: 999px; font-size: 11px; cursor: pointer; }
            .jump-pill.active, .jump-pill:hover { border-color: #25D366; color: #25D366; }
            .filter-banner {
                display: none;
                align-items: center;
                justify-content: space-between;
                gap: 10px;
                background: rgba(37, 211, 102, 0.14);
                border: 1px solid #25D366;
                border-radius: 10px;
                padding: 10px 14px;
                margin-bottom: 12px;
                font-size: 13px;
                font-weight: 600;
                color: #d1fae5;
            }
            .show-all-btn {
                background: #25D366;
                color: #000;
                border: none;
                border-radius: 999px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 700;
                cursor: pointer;
                flex-shrink: 0;
            }
            .fab-dock { position: fixed; right: 14px; bottom: 16px; display: flex; gap: 8px; align-items: center; z-index: 900; }
            .top-fab { background: #25D366; color: #000; border: none; border-radius: 999px; padding: 8px 14px; font-weight: 700; font-size: 12px; cursor: pointer; box-shadow: 0 4px 12px rgba(0,0,0,0.4); }
            .all-fab { background: #1e293b; color: #e2e8f0; border: 1px solid #35476e; border-radius: 999px; padding: 8px 12px; font-weight: 700; font-size: 12px; cursor: pointer; box-shadow: 0 4px 12px rgba(0,0,0,0.4); }
            .media-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
                gap: 12px;
            }
            .media-item {
                background: #1a1a2e;
                border-radius: 10px;
                overflow: hidden;
                border: 1px solid #2a2a4a;
                transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
            }
            .media-item:hover { transform: scale(1.01); border-color: #25D366; }
            .media-item.highlight-target {
                border-color: #25D366;
                box-shadow: 0 0 0 3px rgba(37, 211, 102, 0.45);
            }
            .media-item img {
                width: 100%;
                display: block;
                cursor: pointer;
                transition: opacity 0.2s;
            }
            .media-item img:hover { opacity: 0.9; }
            .media-index {
                padding: 8px 12px;
                font-size: 11px;
                font-weight: 600;
                color: #25D366;
                background: #0f0f1a;
                border-bottom: 1px solid #2a2a4a;
                transition: opacity 0.2s;
            }
            .caption {
                padding: 6px 12px;
                font-size: 12px;
                color: #ccc;
                background: #16213e;
                font-style: italic;
            }
            .filename {
                padding: 4px 12px;
                font-size: 11px;
                color: #888;
            }
            .pdf-frame {
                width: 100%;
                height: 500px;
                border: none;
            }
            .download-btn {
                display: block;
                text-align: center;
                padding: 10px;
                background: #25D366;
                color: #000;
                text-decoration: none;
                font-weight: 600;
                font-size: 13px;
            }
            .download-btn:hover { background: #1da851; }

            .fullscreen-overlay {
                display: none;
                position: fixed;
                top: 0; left: 0;
                width: 100vw; height: 100vh;
                background: rgba(0,0,0,0.95);
                z-index: 9999;
                justify-content: center;
                align-items: center;
                cursor: zoom-out;
            }
            .fullscreen-overlay.active { display: flex; }
            .fullscreen-overlay img {
                max-width: 95vw;
                max-height: 95vh;
                object-fit: contain;
            }

            @media (max-width: 600px) {
                .media-grid { grid-template-columns: 1fr; }
                body { padding: 5px; }
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔍 Source Media Viewer</h1>
            <div class="meta">${media.length} file(s) • Created ${new Date(entry.createdAt).toLocaleString()}</div>
            <div class="expiry">⏰ Expires in ${remainingHours}h ${remainingMins}m</div>
        </div>

        ${interactiveProfileHtml}

        <div class="filter-banner" id="filterBanner" style="${filterBannerStyle}">
            <span id="filterBannerText">${escapeHtml(filterBannerText)}</span>
            <button type="button" class="show-all-btn" onclick="showAllMedia()">Show All (${media.length})</button>
        </div>

        <div class="media-grid">
            ${mediaHtml}
        </div>

        <div class="fullscreen-overlay" id="fsOverlay" onclick="closeFullscreen()">
            <img id="fsImage" src="" alt="Fullscreen">
        </div>
        <div class="fab-dock">
            <button type="button" class="all-fab" id="showAllFab" style="${requestedFiles.length > 0 && media.length > 1 ? 'display:inline-block;' : 'display:none;'}" onclick="showAllMedia()">All (${media.length})</button>
            <button type="button" class="top-fab" id="backToSourceFab" onclick="scrollBackToClicked()">${requestedFiles.length > 0 ? '↩ Back to Sentence' : '↑ Profile'}</button>
        </div>

        <script>
            const TOTAL_MEDIA = ${media.length};
            let lastClickedTriggerEl = document.querySelector('.claim-link.active-claim') || null;
            let lastProfileScrollY = 0;

            function flashTarget(el) {
                if (!el || !el.classList) return;
                document.querySelectorAll('.return-flash').forEach(node => node.classList.remove('return-flash'));
                el.classList.add('return-flash');
                setTimeout(() => el.classList.remove('return-flash'), 2200);
            }
            function scrollBackToClicked() {
                const target = (lastClickedTriggerEl && document.body.contains(lastClickedTriggerEl))
                    ? lastClickedTriggerEl
                    : document.querySelector('.claim-link.active-claim');
                if (target) {
                    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    flashTarget(target);
                } else {
                    window.scrollTo({ top: lastProfileScrollY || 0, behavior: 'smooth' });
                }
            }
            function hydrateCardMedia(node) {
                if (!node) return;
                node.querySelectorAll('[data-defer-src]').forEach(el => {
                    el.setAttribute('src', el.getAttribute('data-defer-src'));
                    el.removeAttribute('data-defer-src');
                });
            }
            function focusMedia(indices, triggerEl, ev) {
                if (ev) {
                    ev.preventDefault();
                    ev.stopPropagation();
                }
                const list = Array.isArray(indices) ? indices.map(Number).filter(n => n >= 1 && n <= TOTAL_MEDIA) : [Number(indices)];
                if (list.length === 0) return false;
                if (triggerEl && triggerEl.nodeType === 1) {
                    lastProfileScrollY = window.scrollY || window.pageYOffset || 0;
                    const parentItem = triggerEl.closest ? triggerEl.closest('.claim-item, .alert-item') : null;
                    lastClickedTriggerEl = (parentItem && parentItem.querySelector('.claim-link')) || parentItem || triggerEl;
                }
                const wanted = new Set(list);
                let firstMatch = null;
                document.querySelectorAll('.media-item').forEach(node => {
                    const num = parseInt((node.id || '').replace('media-', ''), 10);
                    const match = wanted.has(num);
                    node.style.display = match ? '' : 'none';
                    node.classList.toggle('highlight-target', match);
                    if (match) {
                        hydrateCardMedia(node);
                        if (!firstMatch) firstMatch = node;
                    }
                });
                document.querySelectorAll('.claim-link.active-claim').forEach(el => el.classList.remove('active-claim'));
                const highlightClaim = (triggerEl && triggerEl.classList && triggerEl.classList.contains('claim-link'))
                    ? triggerEl
                    : (lastClickedTriggerEl && lastClickedTriggerEl.classList && lastClickedTriggerEl.classList.contains('claim-link') ? lastClickedTriggerEl : null);
                if (highlightClaim) {
                    highlightClaim.classList.add('active-claim');
                }
                document.querySelectorAll('.jump-pill').forEach(p => {
                    const pillNum = parseInt(p.getAttribute('data-pill') || '0', 10);
                    p.classList.toggle('active', list.length === 1 && pillNum === list[0]);
                });
                const banner = document.getElementById('filterBanner');
                const bannerText = document.getElementById('filterBannerText');
                if (banner && bannerText && TOTAL_MEDIA > 1) {
                    bannerText.textContent = '🎯 Showing ONLY cited media: ' + list.map(n => '#' + n).join(', ') + ' (' + list.length + ' of ' + TOTAL_MEDIA + ')';
                    banner.style.display = 'flex';
                }
                const backFab = document.getElementById('backToSourceFab');
                if (backFab && lastClickedTriggerEl) {
                    backFab.textContent = '↩ Back to Sentence';
                }
                const showAllFab = document.getElementById('showAllFab');
                if (showAllFab && TOTAL_MEDIA > 1) {
                    showAllFab.style.display = 'inline-block';
                }
                if (window.history && window.history.replaceState) {
                    window.history.replaceState(null, '', window.location.pathname + '?files=' + list.join(','));
                }
                if (firstMatch) {
                    (banner || firstMatch).scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
                return false;
            }
            function showAllMedia(triggerEl) {
                document.querySelectorAll('.media-item').forEach(node => {
                    node.style.display = '';
                    node.classList.remove('highlight-target');
                    hydrateCardMedia(node);
                });
                document.querySelectorAll('.claim-link.active-claim').forEach(el => el.classList.remove('active-claim'));
                document.querySelectorAll('.jump-pill').forEach((p, idx) => p.classList.toggle('active', triggerEl ? p === triggerEl : idx === 0));
                const banner = document.getElementById('filterBanner');
                if (banner) banner.style.display = 'none';
                const showAllFab = document.getElementById('showAllFab');
                if (showAllFab) showAllFab.style.display = 'none';
                const backFab = document.getElementById('backToSourceFab');
                if (backFab && !lastClickedTriggerEl) {
                    backFab.textContent = '↑ Profile';
                }
                if (window.history && window.history.replaceState) {
                    window.history.replaceState(null, '', window.location.pathname);
                }
            }
            function jumpToMedia(idx, ev) {
                return focusMedia([idx], null, ev);
            }
            function openFullscreen(img) {
                const overlay = document.getElementById('fsOverlay');
                const fsImg = document.getElementById('fsImage');
                fsImg.src = img.src;
                overlay.classList.add('active');
            }
            function closeFullscreen() {
                document.getElementById('fsOverlay').classList.remove('active');
            }
            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') closeFullscreen();
            });
        </script>
    </body>
    </html>`);
});

app.get('/media/:viewerId/:index', async (req, res) => {
  setViewerSecurityHeaders(res);
  const { viewerId, index } = req.params;
  const idx = parseInt(index);
  const { status: viewerStatus, entry } = await getViewerEntry(viewerId);

  if (viewerStatus !== 'ok' || !entry) {
    return res.status(404).send('Not found or expired');
  }

  if (isNaN(idx) || idx < 0 || idx >= entry.media.length) {
    return res.status(404).send('Invalid index');
  }

  const etag = `"${viewerId}-${idx}"`;
  if (req.headers['if-none-match'] === etag) {
    return res.status(304).end();
  }

  const remainingSeconds = Math.max(0, Math.floor((entry.expiresAt - Date.now()) / 1000));
  const m = entry.media[idx];
  const buffer = Buffer.from(m.data, 'base64');
  res.setHeader('Content-Type', m.mimeType);
  res.setHeader('Content-Length', buffer.length);
  res.setHeader('ETag', etag);
  res.setHeader('Cache-Control', `public, max-age=${remainingSeconds}, immutable`);
  res.send(buffer);
});
// ======================================================================

app.get('/', async (req, res) => {
  let stats = { users: 0, images: 0, pdfs: 0, audio: 0, video: 0, texts: 0, total: 0 };
  for (const [chatId, _] of chatMediaBuffers) {
    const s = await getTotalBufferStats(chatId);
    stats.users += s.users;
    stats.images += s.images;
    stats.pdfs += s.pdfs;
    stats.audio += s.audio;
    stats.video += s.video;
    stats.texts += s.texts;
    stats.total += s.total;
  }

  let html = `
    <!DOCTYPE html>
    <html>
    <head>
        <title>WhatsApp Patient Bot</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            * { box-sizing: border-box; }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
                margin: 0;
                background: linear-gradient(135deg, #25D366 0%, #128C7E 100%);
                color: white;
                padding: 20px;
            }
            .container {
                text-align: center;
                background: rgba(255,255,255,0.15);
                padding: 30px;
                border-radius: 20px;
                backdrop-filter: blur(10px);
                max-width: 600px;
                width: 100%;
                box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            }
            h1 { margin: 0 0 10px 0; font-size: 24px; }
            .subtitle { opacity: 0.9; margin-bottom: 20px; font-size: 14px; }
            .status {
                padding: 15px 20px;
                border-radius: 12px;
                margin: 20px 0;
                font-size: 16px;
                font-weight: 600;
            }
            .connected { background: #4CAF50; }
            .waiting { background: rgba(255,255,255,0.2); }
            .qr-container {
                background: white;
                padding: 15px;
                border-radius: 15px;
                display: inline-block;
                margin: 20px 0;
            }
            .qr-container img { display: block; max-width: 250px; width: 100%; }
            .info-box {
                text-align: left;
                background: rgba(0,0,0,0.2);
                padding: 15px;
                border-radius: 12px;
                margin-top: 15px;
                font-size: 13px;
            }
            .info-box h3 { margin: 0 0 10px 0; font-size: 15px; }
            .stats {
                display: flex;
                justify-content: center;
                gap: 6px;
                margin-top: 20px;
                flex-wrap: wrap;
            }
            .stat {
                background: rgba(255,255,255,0.1);
                padding: 8px 10px;
                border-radius: 10px;
                min-width: 50px;
            }
            .stat-value { font-size: 16px; font-weight: bold; }
            .stat-label { font-size: 8px; opacity: 0.8; }
            .db-status {
                font-size: 11px;
                padding: 5px 10px;
                border-radius: 20px;
                display: inline-block;
                margin-bottom: 15px;
            }
            .db-connected { background: rgba(76, 175, 80, 0.3); }
            .db-disconnected { background: rgba(244, 67, 54, 0.3); }
            .feature-badge {
                display: inline-block;
                background: rgba(255,255,255,0.2);
                padding: 3px 8px;
                border-radius: 12px;
                font-size: 10px;
                margin: 2px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📱 WhatsApp Patient Bot</h1>
            <p class="subtitle">Medical Clinical Profile Generator</p>
            <div class="db-status ${mongoConnected ? 'db-connected' : 'db-disconnected'}">
                ${mongoConnected ? '🗄 MongoDB Connected' : '⚠️ MongoDB Not Connected'}
            </div>
            <div>ℹ️ API Keys Loaded: ${CONFIG.API_KEYS.length}</div>
    `;

  if (isConnected) {
    html += `
            <div class="status connected">✅ UNIVERSAL MODE ACTIVE</div>
            <p>Bot is active for all incoming messages (Private & Group)</p>
            <div class="stats">
                <div class="stat"><div class="stat-value">${stats.users}</div><div class="stat-label">Active Chats</div></div>
                <div class="stat"><div class="stat-value">${stats.total}</div><div class="stat-label">Buffered</div></div>
                <div class="stat"><div class="stat-value">${processedCount}</div><div class="stat-label">✅ Done</div></div>
                <div class="stat"><div class="stat-value">${mediaViewerStore.size}</div><div class="stat-label">🔗 Viewers</div></div>
            </div>
            <div class="info-box">
                <h3>✨ Features:</h3>
                <p>
                    <strong>🌍 Public Access:</strong> Works in any chat/group.<br>
                    <strong>🔄 Auto-Groups:</strong> Monitored CT/MRI groups active.<br>
                    <strong>🎥 Smart Video:</strong><br>
                    - Send <strong>.</strong> for Smart 3 FPS (Best for fast flipping)<br>
                    - Send <strong>.2</strong> for Smart 2 FPS<br>
                    - Send <strong>.1</strong> for Smart 1 FPS<br>
                    <strong>🧠 Secondary Analysis:</strong><br>
                    - Send <strong>..</strong> (double dot) for Chained Analysis<br>
                    <strong>📥 Input Media Summary:</strong> Code-verified input count included in each report<br>
                    <strong>🔗 Source Viewer:</strong> Each response has a 12h media link<br>
                    <strong>🔧 Auto-Heal:</strong> Signal session key auto-repair active<br>
                    <strong>↩️ Reply:</strong> Reply to bot to ask questions.
                </p>
            </div>
    `;
  } else if (pairingCode) {
    html += `
            <div class="status waiting">🔢 PAIRING CODE</div>
            <div style="background: white; color: #128C7E; font-size: 28px; font-weight: bold; letter-spacing: 4px; padding: 15px 20px; border-radius: 12px; margin: 20px 0; display: inline-block;">
                ${pairingCode}
            </div>
            <div class="info-box">
                <h3>📋 To connect with Pairing Code:</h3>
                <p>WhatsApp → ⋮ Menu → Linked Devices → Link a Device → Link with phone number instead → Enter code above</p>
            </div>
    `;
  } else if (qrCodeDataURL) {
    html += `
            <div class="status waiting">📲 SCAN QR CODE</div>
            <div class="qr-container"><img src="${qrCodeDataURL}" alt="QR Code"></div>
            <div class="info-box">
                <h3>📋 To connect:</h3>
                <p>WhatsApp → ⋮ Menu → Linked Devices → Link a Device</p>
            </div>
    `;
  } else {
    html += `
            <div class="status waiting">⏳ ${botStatus.toUpperCase()}</div>
            <p>Please wait...</p>
    `;
  }

  html += `</div></body></html>`;
  res.send(html);
});

const STARTUP_GRACE_PERIOD_S = 90; // Grace period (seconds) for Baileys socket handshake & auth

app.get('/ping', (req, res) => {
  const uptime = process.uptime ? process.uptime() : 0;
  if (!isConnected && uptime >= STARTUP_GRACE_PERIOD_S) {
    if (req.accepts('json') && !req.accepts('text/html') && !req.accepts('text/plain')) {
      return res.status(503).json({
        status: 'error',
        connected: false,
        uptime: Math.round(uptime),
        mongoConnected,
        reason: 'WhatsApp socket is disconnected past initial startup grace period'
      });
    }
    return res.status(503).send(`SERVICE_UNAVAILABLE: WhatsApp socket is disconnected (uptime: ${Math.round(uptime)}s, mongoConnected: ${mongoConnected})`);
  }
  res.status(200).send('OK');
});

app.get('/health', (req, res) => {
  const awaitingQR = Boolean(!isConnected && (qrCodeDataURL || pairingCode || /qr|pairing/i.test(botStatus)));
  res.json({
    status: 'running',
    connected: isConnected,
    awaitingQR,
    botStatus,
    wsReadyState: sock?.ws?.readyState ?? null,
    isBuffering: sock?.ev?.isBuffering?.() ?? null,
    botUser: sock?.user || null,
    mongoConnected: mongoConnected,
    mode: 'universal',
    processedCount,
    activeKeys: CONFIG.API_KEYS.length,
    activeViewers: mediaViewerStore.size,
    decryptFailures: decryptFailTimestamps.length,
    healingInProgress: isHealingInProgress,
    pendingRetries: pendingEmptyMessages.size,
    groups: CONFIG.GROUPS,
    telegramConfigured: false,
    lastIncomingMessage: recentIncomingMessages.length > 0 ? recentIncomingMessages[recentIncomingMessages.length - 1] : null,
    uptime: process.uptime ? process.uptime() : 0,
    timestamp: new Date().toISOString()
  });
});

app.get('/reconnect', async (req, res) => {
  log('🔄', 'Manual reconnect triggered via /reconnect endpoint...');
  if (botReconnectTimeout) {
    clearTimeout(botReconnectTimeout);
    botReconnectTimeout = null;
  }
  if (sock) {
    try {
      sock.ev?.removeAllListeners();
      try { sock.ws?.close?.(); } catch(_) {}
      try { sock.ws?.terminate?.(); } catch(_) {}
      sock.end?.(new Error('Manual reconnect'));
    } catch (_) {}
    sock = null;
  }
  isConnected = false;
  setTimeout(startBot, 3000);
  res.json({ success: true, message: 'Reconnecting bot in 3 seconds...' });
});

app.get('/test-ping', async (req, res) => {
  if (!sock || !isConnected) {
    return res.status(503).json({ error: 'Bot is not connected to WhatsApp', connected: isConnected });
  }
  try {
    const rawId = sock.user?.id || '';
    const cleanNumber = rawId.split(':')[0].split('@')[0];
    if (!cleanNumber) {
      return res.status(500).json({ error: 'Bot user ID not resolved' });
    }
    const targetJid = `${cleanNumber}@s.whatsapp.net`;
    log('🧪', `Sending diagnostic test message to self (${targetJid})...`);
    const sent = await safeSendMessage(sock, targetJid, {
      text: `🤖 *WhatsApp Bot Diagnostic Test*\n\n✅ *Status:* Online & Connected\n⏱ *Time:* ${new Date().toISOString()}\n⏳ *Uptime:* ${Math.round(process.uptime())}s\n🔑 *Active API Keys:* ${CONFIG.API_KEYS.length}\n\n_If you received this message, WhatsApp outbound & inbound messaging is fully operational!_`
    });
    res.json({ success: true, messageId: sent?.key?.id, sentTo: targetJid, timestamp: new Date().toISOString() });
  } catch (err) {
    log('❌', `Diagnostic test send error: ${err.message}`);
    res.status(500).json({ error: err.message });
  }
});

app.get('/reset-session', async (req, res) => {
  log('⚠️', 'Session reset requested via /reset-session. Clearing auth credentials to force fresh QR code...');
  try {
    isConnected = false;
    botStatus = 'Resetting session...';
    if (sock) {
      try {
        sock.end(new Error('Session reset requested'));
      } catch (_) {}
    }
    if (authState?.clearAll) {
      await authState.clearAll();
      log('🗑', 'Cleared auth credentials from database');
    }
    setTimeout(startBot, 2000);
    res.json({
      success: true,
      message: 'Session cleared successfully! Open the main website to scan the new QR code.',
      url: `${getBaseUrl()}/`
    });
  } catch (err) {
    log('❌', `Reset session error: ${err.message}`);
    res.status(500).json({ error: err.message });
  }
});

app.get('/logs', (req, res) => {
  res.json({
    connected: isConnected,
    botUser: sock?.user || null,
    uptime: process.uptime ? process.uptime() : 0,
    groups: CONFIG.GROUPS,
    activeProcessingUsers: Array.from(activeProcessingUsers),
    recentIncomingMessages,
    recentLogs
  });
});

app.get('/groups', async (req, res) => {
  if (!sock || !isConnected) {
    return res.status(503).json({ error: 'Bot is not connected to WhatsApp', connected: isConnected });
  }
  try {
    const participating = await sock.groupFetchAllParticipating();
    const list = Object.values(participating).map(g => ({
      id: g.id,
      subject: g.subject,
      participantsCount: g.participants?.length || 0,
      isCTSource: g.id === CONFIG.GROUPS.CT_SOURCE,
      isCTTarget: g.id === CONFIG.GROUPS.CT_TARGET,
      isMRISource: g.id === CONFIG.GROUPS.MRI_SOURCE,
      isMRITarget: g.id === CONFIG.GROUPS.MRI_TARGET
    }));
    res.json({ count: list.length, groups: list });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});


// ======================================================================
// 🔗 HELPER: Get the base URL for viewer links
// ======================================================================
function getBaseUrl() {
  if (process.env.APP_URL) {
    return process.env.APP_URL.replace(/\/$/, '');
  }
  if (process.env.KOYEB_PUBLIC_DOMAIN) {
    return `https://${process.env.KOYEB_PUBLIC_DOMAIN}`;
  }
  if (process.env.SPACE_HOST) {
    return `https://${process.env.SPACE_HOST}`;
  }
  if (process.env.RENDER_EXTERNAL_URL) {
    return process.env.RENDER_EXTERNAL_URL.replace(/\/$/, '');
  }
  return `http://localhost:${PORT}`;
}

function getViewerBaseUrl() {
  if (process.env.VIEWER_BASE_URL && process.env.VIEWER_BASE_URL.trim()) {
    return process.env.VIEWER_BASE_URL.trim().replace(/\/$/, '');
  }
  return getBaseUrl();
}
// ======================================================================

const isMainModule = Boolean(process.argv[1] && (process.argv[1].endsWith('index.js') || process.argv[1].endsWith('index')));

let server = null;
if (process.env.NODE_ENV !== 'test' && isMainModule) {
  server = app.listen(PORT, () => {
    log('🌐', `Web server running on port ${PORT}`);
  });
}

// ======================================================================
// 🔗 HELPER: Parse JSON block from AI response
// ======================================================================
function parseJsonFromResponse(responseText) {
  const jsonMatch = responseText.match(/<<JSON>>(.*?)<<JSON>>/s);
  if (jsonMatch && jsonMatch[1]) {
    try {
      return JSON.parse(jsonMatch[1].trim());
    } catch (e) {
      log('⚠️', `Failed to parse JSON block from response: ${e.message}`);
      return null;
    }
  }
  return null;
}

function stripJsonFromResponse(responseText) {
  return responseText.replace(/\n*<<JSON>>.*?<<JSON>>\n*/s, '').trim();
}

function normalizeIllegibleFields(illegibleFields) {
  if (!Array.isArray(illegibleFields)) return [];
  const seen = new Set();
  const normalized = [];
  for (const raw of illegibleFields) {
    let text = '';
    if (raw && typeof raw === 'object') {
      const field = String(raw.field || raw.label || raw.term || raw.value || '').trim();
      const alt = String(raw.alternatives || raw.reading || raw.note || '').trim();
      const fileRef = raw.file != null ? String(raw.file).trim() : '';
      text = [field, alt ? `(${alt})` : '', fileRef ? (fileRef.startsWith('#') ? `[${fileRef}]` : `[#${fileRef}]`) : '']
        .filter(Boolean)
        .join(' ')
        .trim();
    } else {
      text = String(raw || '').replace(/\s+/g, ' ').trim();
    }
    if (!text || /^(none|nil|n\/a|na|clear|legible|all clear|\[\])$/i.test(text)) continue;
    const dedupeKey = text.toLowerCase();
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);
    normalized.push(text);
  }
  return normalized;
}

function stripInlineCitations(text) {
  return String(text || '')
    .replace(/\s*[\[(][^\]\)\n]*#\d+[^\]\)\n]*[\])]/g, '')
    .replace(/\s+([,;:.!?])(\*?)/g, '$1$2')
    .replace(/([ \t]){2,}/g, ' ')
    .trim();
}

function formatJsonBlock(jsonData) {
  if (!jsonData) return '';
  const mrn = jsonData.mrn || 'Not mentioned';
  const age = jsonData.age || 'unknown';
  const sex = jsonData.sex || 'unknown';
  const study = jsonData.study || 'Not mentioned';
  const brief = stripInlineCitations(jsonData.brief || '');
  return `\n\n📋 *Quick Reference:*\n• *MRN/Reg No:* ${mrn}\n• *Age:* ${age}  |  *Sex:* ${sex}\n• *Study:* ${study}\n• *Brief:* ${brief}`;
}

function formatVerificationBlock(jsonData) {
  if (!jsonData) return '';
  const illegible = normalizeIllegibleFields(jsonData.illegible_fields);
  if (illegible.length === 0) return '';
  return `\n\n⚠️ *Needs Verification (Unclear Handwriting / Image Quality):*\n${illegible.map(item => `• ${item}`).join('\n')}`;
}

function formatInteractiveViewerBlock(viewerUrl) {
  if (!viewerUrl) return '';
  return `\n\n━━━━━━━━━━━━━━━━━━━━━━\n🔎 *For verifying the clinical profile manually:*\n👇 Interactive clinical profile & Source Media viewer (tap any sentence to view only its cited source image & verify handwriting).\n👇\n${viewerUrl}\n\n⚠️ _If browser warning comes in this site - click *Details* ➔ *Visit site*. Link may expire after ~48 hrs (or on server restart/rotation)._`;
}

function buildWhatsappClinicalMessage({
  headerPrefix = '',
  captionHeader = '',
  cleanPrimaryText = '',
  jsonData = null,
  viewerUrl = null,
  mediaSummary = '',
  senderContactText = '',
  includeFooter = false
}) {
  let msg = '';
  if (captionHeader && captionHeader.trim().length > 0) {
    msg += `${captionHeader.trim()}\n\n`;
  }
  msg += `${headerPrefix}${cleanPrimaryText}`;
  if (jsonData) {
    msg += formatJsonBlock(jsonData);
  }
  if (viewerUrl) {
    msg += formatInteractiveViewerBlock(viewerUrl);
  }
  if (mediaSummary) {
    msg += `\n\n${mediaSummary}`;
  }
  if (jsonData) {
    msg += formatVerificationBlock(jsonData);
  }
  if (senderContactText) {
    msg += senderContactText;
  }
  if (includeFooter) {
    msg += GROUP_REPLY_FOOTER;
  }
  return msg;
}

// 🔧 FIX #2: Updated formatSenderContact to handle users without usernames properly
function formatSenderContact(senderId, senderName) {
  if (!senderId) return { text: '', mentionId: null };
  const phone = senderId.split('@')[0];
  const domain = senderId.split('@')[1] || 's.whatsapp.net';
  
  // Check if this is a proper phone number (digits, possibly with + prefix)
  // Phone-based JIDs look like: 919876543210@s.whatsapp.net
  // LID-based JIDs look like: 120363047547742844@lid or long numbers @g.us participants
  const isPhoneNumber = /^\d{7,15}$/.test(phone) && (domain === 's.whatsapp.net' || domain === 'c.us');
  
  if (isPhoneNumber) {
    // This is a proper phone number - use @mention which creates a clickable link
    return { text: `\n\n👤 *Sent by:* @${phone}`, mentionId: senderId };
  } else {
    // This is a LID or non-phone identifier - show the display name instead
    // Don't create a broken @mention, just show the name
    const displayName = senderName || phone;
    return { text: `\n\n👤 *Sent by:* ${displayName}`, mentionId: null };
  }
}

// ======================================================================
// ======================================================================
// 💬 HELPER: Footer text for group chat bot messages
// ======================================================================
const GROUP_REPLY_FOOTER = `

━━━━━━━━━━━━━━━━━━━━━━
🖼️ *Go here to see the scan images:*
https://view.stradus.com/

🎙️ *Radiology dictation:*
https://medicoforever.github.io/Radiology-dictation-/

📚 *MRI protocol books*
https://notebooklm.google.com/notebook/467e8684-c512-488f-b1f7-3a450e344cd5`;
// ======================================================================

async function loadBaileys() {
  botStatus = 'Loading WhatsApp library...';

  try {
    const baileys = await import('@whiskeysockets/baileys');

    makeWASocket = baileys.default || baileys.makeWASocket;
    DisconnectReason = baileys.DisconnectReason;
    downloadMediaMessage = baileys.downloadMediaMessage;
    fetchLatestBaileysVersion = baileys.fetchLatestBaileysVersion;
    fetchLatestWaWebVersion = baileys.fetchLatestWaWebVersion;

    log('✅', 'Baileys loaded!');
    return true;
  } catch (error) {
    log('❌', `Baileys load failed: ${error.message}`);
    throw error;
  }
}

async function connectMongoDB() {
  if (!CONFIG.MONGODB_URI) {
    if (isProductionEnv()) {
      log('🚨', 'FATAL: MONGODB_URI is not configured in production! Ephemeral fallback is blocked to prevent QR scan thrashing.');
      mongoConnected = false;
      return false;
    }
    log('⚠️', 'No MONGODB_URI configured - sessions will not persist!');
    return false;
  }

  try {
    log('🔄', 'Connecting to MongoDB...');

    mongoose.connection.on('connected', () => {
      log('✅', 'MongoDB connection established');
    });

    mongoose.connection.on('error', (err) => {
      log('❌', `MongoDB connection error: ${err.message}`);
    });

    mongoose.connection.on('disconnected', () => {
      log('⚠️', 'MongoDB disconnected');
      mongoConnected = false;
    });

    await mongoose.connect(CONFIG.MONGODB_URI, {
      serverSelectionTimeoutMS: 10000,
      socketTimeoutMS: 45000,
    });

    mongoConnected = true;
    log('✅', 'MongoDB connected! Sessions will persist.');

    // 🔥 Startup Recovery & Autonomous Maintenance
    setTimeout(async () => {
      await runStartupRecovery();
      await pruneOldPreKeysFromMongo();
    }, 5000);
    return true;
  } catch (error) {
    log('❌', `MongoDB connection failed: ${error.message}`);
    mongoConnected = false;
    return false;
  }
}

const MIN_WA_WEB_BUILD = 1056491763;
const SAFE_FALLBACK_WA_VERSION = [2, 3000, 1057597896];
const WA_VERSION_SESSION_KEY = 'meta_wa_web_version';
let lastInMemoryWaVersion = [...SAFE_FALLBACK_WA_VERSION];

function isAcceptableWaVersionTuple(ver) {
  return Array.isArray(ver) && ver.length === 3 && Number(ver[2] || 0) >= MIN_WA_WEB_BUILD;
}

async function fetchWaVersionDirectFromSw() {
  const res = await fetch('https://web.whatsapp.com/sw.js');
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const text = await res.text();
  const match = text.match(/\\?"client_revision\\?":\s*(\d+)/);
  if (!match?.[1]) throw new Error('client_revision not found');
  return { version: [2, 3000, Number(match[1])], isLatest: true };
}

async function loadLastKnownWaVersion(modelOverride = null) {
  const model = modelOverride || SessionModel;
  if (!model) return null;
  try {
    const doc = await model.findOne({ key: WA_VERSION_SESSION_KEY }).lean();
    const ver = doc?.value?.version || doc?.value;
    if (isAcceptableWaVersionTuple(ver)) return ver;
  } catch (_) {}
  return null;
}

async function saveLastKnownWaVersion(version, modelOverride = null) {
  if (!isAcceptableWaVersionTuple(version)) return false;
  if (Number(version[2]) > Number(lastInMemoryWaVersion[2] || 0)) {
    lastInMemoryWaVersion = [...version];
  }
  const model = modelOverride || SessionModel;
  if (!model) return false;
  try {
    const existing = await loadLastKnownWaVersion(model);
    if (existing && Number(existing[2]) >= Number(version[2])) return false;
    await model.updateOne(
      { key: WA_VERSION_SESSION_KEY },
      { $set: { key: WA_VERSION_SESSION_KEY, value: { version: [...version], savedAt: new Date().toISOString() }, updatedAt: new Date() } },
      { upsert: true }
    );
    return true;
  } catch (_) {
    return false;
  }
}

async function resolveWhatsAppWebVersion({
  waWebFetcher = fetchLatestWaWebVersion,
  directSwFetcher = fetchWaVersionDirectFromSw,
  baileysFetcher = fetchLatestBaileysVersion,
  mongoVersionLoader = loadLastKnownWaVersion,
  timeoutMs = 10000
} = {}) {
  const isAcceptableVersion = (res) => (
    res &&
    !res.error &&
    res.isLatest !== false &&
    isAcceptableWaVersionTuple(res.version)
  );

  for (const [label, fn] of [
    ['web.whatsapp.com', waWebFetcher],
    ['web.whatsapp.com-direct', directSwFetcher],
    ['baileys-version', baileysFetcher]
  ]) {
    if (typeof fn !== 'function') continue;
    try {
      const res = await runWithTimeout(() => fn(), timeoutMs, `WA version (${label})`);
      if (isAcceptableVersion(res)) {
        if (Number(res.version[2]) > Number(lastInMemoryWaVersion[2] || 0)) {
          lastInMemoryWaVersion = [...res.version];
        }
        return { version: res.version, source: label };
      }
    } catch (_) {}
  }

  try {
    const mongoVer = typeof mongoVersionLoader === 'function' ? await mongoVersionLoader() : null;
    if (isAcceptableWaVersionTuple(mongoVer) && Number(mongoVer[2]) >= Number(lastInMemoryWaVersion[2] || 0)) {
      return { version: [...mongoVer], source: 'mongo-last-known' };
    }
  } catch (_) {}

  return { version: [...lastInMemoryWaVersion], source: 'safe-fallback' };
}

function classifyDisconnectAction(statusCode, loggedOutReason = DisconnectReason?.loggedOut ?? 401) {
  // Never treat 405 (WA protocol version mismatch / connection failure) as loggedOut;
  // wiping MongoDB credentials on 405 forces an unnecessary QR re-pair loop.
  if (statusCode === loggedOutReason || statusCode === 401) {
    return { shouldClearSession: true, isStreamConflict: false, isVersionOrConnectionError: false };
  }
  if (statusCode === 440) {
    return { shouldClearSession: false, isStreamConflict: true, isVersionOrConnectionError: false };
  }
  if (statusCode === 405) {
    return { shouldClearSession: false, isStreamConflict: false, isVersionOrConnectionError: true };
  }
  return { shouldClearSession: false, isStreamConflict: false, isVersionOrConnectionError: false };
}

const masterLockSchema = new mongoose.Schema({
  lockKey: { type: String, required: true, unique: true },
  instanceId: { type: String, required: true },
  heartbeatAt: { type: Date, default: Date.now }
}, { collection: 'bot_master_locks' });

let MasterLockModel = null;
function getMasterLockModel() {
  if (!MasterLockModel && mongoose.connection && mongoose.connection.readyState === 1) {
    MasterLockModel = mongoose.model('MasterLock', masterLockSchema);
  }
  return MasterLockModel;
}

const INSTANCE_ID = process.env.RENDER_INSTANCE_ID || `${os.hostname()}-${process.pid}-${crypto.randomBytes(3).toString('hex')}`;
let leaseHeartbeatInterval = null;

async function acquireInstanceLease() {
  if (process.env.NODE_ENV === 'test' || !mongoConnected) return true;
  const LockModel = getMasterLockModel();
  if (!LockModel) return true;

  const lockKey = 'primary_whatsapp_bot';
  const staleMs = 90000; // 1.5x the 60s leaseHeartbeatInterval so healthy containers never appear stale
  const maxWaitMs = 20000;
  const deadline = Date.now() + maxWaitMs;

  try {
    while (Date.now() < deadline && !isShuttingDown) {
      const existing = await LockModel.findOne({ lockKey }).lean();
      if (!existing || existing.instanceId === INSTANCE_ID) break;
      const ageMs = Date.now() - (existing.heartbeatAt ? new Date(existing.heartbeatAt).getTime() : 0);
      if (ageMs >= staleMs) break;
      log('⏳', `Another bot container (${existing.instanceId}) holds active lease (${Math.round(ageMs / 1000)}s old). Waiting for graceful handoff...`);
      await new Promise(r => setTimeout(r, 3000));
    }

    await LockModel.updateOne(
      { lockKey },
      { $set: { lockKey, instanceId: INSTANCE_ID, heartbeatAt: new Date() } },
      { upsert: true }
    );

    if (leaseHeartbeatInterval) clearInterval(leaseHeartbeatInterval);
    leaseHeartbeatInterval = setInterval(async () => {
      if (isShuttingDown || !mongoConnected) return;
      try {
        await LockModel.updateOne(
          { lockKey, instanceId: INSTANCE_ID },
          { $set: { heartbeatAt: new Date() } }
        );
      } catch (_) {}
    }, 60000);
    leaseHeartbeatInterval.unref?.();
    return true;
  } catch (err) {
    log('⚠️', `Instance lease check skipped: ${err.message}`);
    return true;
  }
}

async function releaseInstanceLease() {
  if (leaseHeartbeatInterval) {
    clearInterval(leaseHeartbeatInterval);
    leaseHeartbeatInterval = null;
  }
  if (!mongoConnected) return;
  const LockModel = getMasterLockModel();
  if (!LockModel) return;
  try {
    await LockModel.deleteOne({ lockKey: 'primary_whatsapp_bot', instanceId: INSTANCE_ID });
  } catch (_) {}
}

let isBotStarting = false;
let botReconnectTimeout = null;
let reconnectAttempts = 0;
let connectionStabilizedTimer = null;
let bufferWatchdogInterval = null;
const offlineStanzaRetries = new Map();

const DEFAULT_ALLOWED_RENDER_SERVICE_IDS = [
  'srv-da46e0fqj5pc73bdboqg', // medicoforever003
  'srv-daa4ugpf2nfc739834v0', // medicoforever008
  'srv-d5jatbq4d50c73fpbgcg', // medicoforever002
  'srv-d9uvkuvavr4c73bljb10', // raddoc1996
  'srv-dbafg0e1egvs73agvsk0'  // medicoforever006
];

function getCurrentRenderServiceId(env = process.env, hostname = os.hostname()) {
  if (env?.RENDER_SERVICE_ID && String(env.RENDER_SERVICE_ID).trim()) {
    return String(env.RENDER_SERVICE_ID).trim().toLowerCase();
  }
  const hostMatch = typeof hostname === 'string' ? hostname.match(/^(srv-[a-z0-9]+)/i) : null;
  return hostMatch ? hostMatch[1].toLowerCase() : null;
}

function isAuthorizedRenderInstance(env = process.env, hostname = os.hostname()) {
  if (env?.NODE_ENV === 'test' && !env?.FORCE_RENDER_GUARD_CHECK) return true;
  const currentId = getCurrentRenderServiceId(env, hostname);
  if (!currentId) return true;
  const rawAllowed = String(env?.ALLOWED_RENDER_SERVICE_IDS || '').trim();
  const allowed = new Set(
    (rawAllowed ? rawAllowed.split(',') : DEFAULT_ALLOWED_RENDER_SERVICE_IDS)
      .map(id => id.trim().toLowerCase())
      .filter(Boolean)
  );
  return allowed.has(currentId);
}

async function startBot() {
  if (!isAuthorizedRenderInstance()) {
    const currentId = getCurrentRenderServiceId();
    botStatus = `Disabled (Unauthorized Render Service: ${currentId})`;
    log('🛑', `[FleetGuard] Unmanaged Render service (${currentId}) blocked from connecting to MongoDB/WhatsApp.`);
    return;
  }
  if (isShuttingDown) {
    log('🛑', 'Shutdown in progress, skipping startBot.');
    return;
  }
  if (isBotStarting) {
    log('⏳', 'startBot already in progress, skipping duplicate call.');
    return;
  }
  isBotStarting = true;

  if (botReconnectTimeout) {
    clearTimeout(botReconnectTimeout);
    botReconnectTimeout = null;
  }
  if (bufferWatchdogInterval) {
    clearInterval(bufferWatchdogInterval);
    bufferWatchdogInterval = null;
  }

  // Clean up any existing socket before opening a new one to prevent 440 conflict / duplicate listeners
  if (sock) {
    log('🧹', 'Cleaning up previous socket before starting new connection...');
    try {
      sock.ev?.removeAllListeners();
      try { sock.ws?.close?.(); } catch(_) {}
      try { sock.ws?.terminate?.(); } catch(_) {}
      sock.end?.(new Error('Reconnecting'));
    } catch (_) {}
    sock = null;
  }

  try {
    botStatus = 'Initializing...';
    log('🚀', 'Starting WhatsApp Bot...');

    if (!makeWASocket) await loadBaileys();

    if (!mongoConnected && CONFIG.MONGODB_URI) {
      log('⚠️', 'MongoDB appears disconnected. Attempting to reconnect...');
      await connectMongoDB();
    }

    await acquireInstanceLease();

    // Preserving all established Signal sessions and pre-keys in MongoDB across restarts


    let state, saveCreds, flushNow, clearAll, clearSessionKeys;

    if (mongoConnected) {
      try {
        const mongoAuth = await useMongoDBAuthState();
        state = mongoAuth.state;
        saveCreds = mongoAuth.saveCreds;
        flushNow = mongoAuth.flushNow;
        clearAll = mongoAuth.clearAll;
        clearSessionKeys = mongoAuth.clearSessionKeys;
        log('✅', 'Using MongoDB for session storage');
      } catch (e) {
        log('❌', `MongoDB auth failed: ${e.message}`);
        throw e;
      }
    } else {
      if (isProductionEnv()) {
        botStatus = 'Fatal: Missing MONGODB_URI in production';
        log('🚨', 'FATAL: Ephemeral file session fallback is disabled in production to prevent QR scan loops. MONGODB_URI must be configured.');
        throw new Error('MONGODB_URI is required in production. Refusing ephemeral auth fallback to prevent QR scan loop.');
      }
      const { useMultiFileAuthState } = await import('@whiskeysockets/baileys');
      const authPath = join(__dirname, 'auth_session');
      const fileAuth = await useMultiFileAuthState(authPath);
      state = fileAuth.state;
      saveCreds = fileAuth.saveCreds;
      flushNow = async () => {};
      clearAll = async () => {
        try { fs.rmSync(authPath, { recursive: true, force: true }); } catch(e) {}
      };
      clearSessionKeys = async () => {
        try {
          if (fs.existsSync(authPath)) {
            const files = fs.readdirSync(authPath);
            let cleared = 0;
            for (const file of files) {
              if (file !== 'creds.json') {
                fs.unlinkSync(join(authPath, file));
                cleared++;
              }
            }
            log('🗑', `Cleared ${cleared} session key files (kept creds.json)`);
          }
        } catch(e) {
          log('❌', `File session key clear error: ${e.message}`);
        }
      };
      log('📁', 'Using file-based auth (session will be lost on restart)');
    }

    authState = { state, saveCreds, flushNow, clearAll, clearSessionKeys };

    const { version, source: versionSource } = await resolveWhatsAppWebVersion();
    log('📱', `Using WA version: ${version.join('.')} (${versionSource})`);

    botStatus = 'Connecting...';

    const baileysLogger = pino({ level: 'warn' });

    sock = makeWASocket({
      version,
      auth: state,
      logger: baileysLogger,
      browser: ['Ubuntu', 'Chrome', '20.0.04'],
      markOnlineOnConnect: false,
      syncFullHistory: false,
      retryRequestDelayMs: 1500,
      keepAliveIntervalMs: 25000,
      getMessage: async (key) => {
        // 🔑 CRITICAL: Return stored pending message content if available.
        // This enables Baileys' Signal protocol retry to actually work.
        // When Baileys sends a retry receipt to the sender's device,
        // the sender re-encrypts and re-sends. Baileys then calls getMessage
        // to compare/merge. Returning empty {} made this mechanism useless.
        if (key.id && pendingEmptyMessages.has(key.id)) {
          const pending = pendingEmptyMessages.get(key.id);
          if (pending.msg?.message) return pending.msg.message;
        }
        return { conversation: '' };
      }
    });

    // 🛡️ Watchdog 1: Prevent Baileys event-buffer stall & detect zombie WebSocket (readyState > 1 while isConnected=true)
    let bufferingSinceMs = null;
    let unhealthyWsSinceMs = null;
    const currentSockRef = sock;
    bufferWatchdogInterval = setInterval(() => {
      if (sock !== currentSockRef || !isConnected) {
        bufferingSinceMs = null;
        unhealthyWsSinceMs = null;
        return;
      }
      if (currentSockRef.ws && typeof currentSockRef.ws.readyState === 'number' && currentSockRef.ws.readyState > 1) {
        if (!unhealthyWsSinceMs) {
          unhealthyWsSinceMs = Date.now();
        } else if (Date.now() - unhealthyWsSinceMs >= 30000) {
          unhealthyWsSinceMs = null;
          log('⚠️', `Zombie WebSocket detected (isConnected=true, readyState=${currentSockRef.ws.readyState}). Scheduling clean reconnect...`);
          isConnected = false;
          botStatus = 'Reconnecting zombie socket...';
          if (botReconnectTimeout) clearTimeout(botReconnectTimeout);
          botReconnectTimeout = setTimeout(startBot, 3000);
          return;
        }
      } else {
        unhealthyWsSinceMs = null;
      }

      if (currentSockRef.ev?.isBuffering?.()) {
        if (!bufferingSinceMs) {
          bufferingSinceMs = Date.now();
        } else if (Date.now() - bufferingSinceMs >= 5000) {
          bufferingSinceMs = null;
          try {
            const flushed = currentSockRef.ev.flush();
            if (flushed) {
              log('🧹', 'Flushed stalled Baileys event buffer (prevented incoming message swallow)');
            }
          } catch (flushErr) {
            log('⚠️', `Buffer flush error: ${flushErr.message}`);
          }
        }
      } else {
        bufferingSinceMs = null;
      }
    }, 3000);
    bufferWatchdogInterval.unref?.();

    // 🛡️ Watchdog 2: Break infinite Code 500 / PreKeyError offline message loops
    // When a stale offline stanza repeatedly fails decryption across reconnects without a valid ACK,
    // WhatsApp disconnects every ~50 mins with Code 500. After >=2 failed offline deliveries, send NACK (487) to clear it.
    currentSockRef.ws?.on?.('CB:message', (node) => {
      try {
        const id = node?.attrs?.id;
        if (!id || !node?.attrs?.offline) return;
        const prev = offlineStanzaRetries.get(id);
        const count = (prev?.count || 0) + 1;
        offlineStanzaRetries.set(id, { count, node, firstSeenMs: prev?.firstSeenMs || Date.now() });
        if (offlineStanzaRetries.size > 500) {
          const oldestKey = offlineStanzaRetries.keys().next().value;
          if (oldestKey) offlineStanzaRetries.delete(oldestKey);
        }
        if (count >= 2) {
          setTimeout(async () => {
            const entry = offlineStanzaRetries.get(id);
            if (!entry || sock !== currentSockRef || !isConnected) return;
            offlineStanzaRetries.delete(id);
            try {
              if (typeof currentSockRef.sendMessageAck === 'function') {
                await currentSockRef.sendMessageAck(entry.node, 487);
                log('🧹', `NACKed repeated un-decryptable offline stanza ${id.substring(0, 8)}... (attempt #${count}) to prevent Code 500 stream loop`);
              }
            } catch (_) {}
          }, 12000).unref?.();
        }
      } catch (_) {}
    });

    // 📱 Mobile Phone Number Pairing Code Flow
    const activePairingNumber = CONFIG.PAIRING_NUMBER || process.env.PAIRING_NUMBER;
    if (activePairingNumber && !state?.creds?.registered && typeof sock.requestPairingCode === 'function') {
      setTimeout(async () => {
        try {
          const cleanNumber = String(activePairingNumber).replace(/[^0-9]/g, '');
          if (cleanNumber) {
            log('🔢', `Requesting pairing code for phone number: ${cleanNumber}`);
            pairingCode = await sock.requestPairingCode(cleanNumber);
            botStatus = `Pairing Code: ${pairingCode}`;
            log('🔢', '╔══════════════════════════════════════════╗');
            log('🔢', `║  WHATSAPP PAIRING CODE: ${pairingCode}  ║`);
            log('🔢', '╚══════════════════════════════════════════╝');
          }
        } catch (err) {
          log('❌', `Pairing code request error: ${err.message}`);
        }
      }, 3000);
    }

    sock.ev.on('connection.update', async (update) => {
      const { connection, lastDisconnect, qr } = update;

      if (qr) {
        try {
          qrCodeDataURL = await QRCode.toDataURL(qr, {
            width: 300,
            margin: 2,
            color: { dark: '#128C7E', light: '#FFFFFF' }
          });
          const hasPairing = Boolean(pairingCode || CONFIG.PAIRING_NUMBER || process.env.PAIRING_NUMBER);
          if (!hasPairing) {
            botStatus = 'QR Code ready';
            isConnected = false;
            log('📱', 'QR Code generated - please scan!');
          }
        } catch (err) {
          log('❌', `QR generation error: ${err.message}`);
          lastError = err.message;
        }
      }

      if (connection === 'close') {
        isConnected = false;
        qrCodeDataURL = null;
        pairingCode = null;

        if (bufferWatchdogInterval) {
          clearInterval(bufferWatchdogInterval);
          bufferWatchdogInterval = null;
        }
        if (connectionStabilizedTimer) {
          clearTimeout(connectionStabilizedTimer);
          connectionStabilizedTimer = null;
        }

        const statusCode = lastDisconnect?.error?.output?.statusCode;
        const reason = lastDisconnect?.error?.output?.payload?.message || lastDisconnect?.error?.message || 'Unknown';

        log('🔌', `Connection closed. Code: ${statusCode}, Reason: ${reason}`);

        if (botReconnectTimeout) {
          clearTimeout(botReconnectTimeout);
          botReconnectTimeout = null;
        }

        if (isShuttingDown) {
          log('🛑', 'Connection closed during graceful shutdown. Skipping reconnect.');
          return;
        }

        const disconnectAction = classifyDisconnectAction(statusCode, DisconnectReason.loggedOut);

        if (disconnectAction.shouldClearSession) {
          log('🔐', 'Session logged out - clearing credentials...');
          botStatus = 'Logged out - clearing session...';

          if (authState?.clearAll) {
            await authState.clearAll();
          }

          log('🔄', 'Restarting with fresh session in 5 seconds...');
          botReconnectTimeout = setTimeout(startBot, 5000);
        } else {
          reconnectAttempts++;
          // Normal disconnect/reconnect: DO NOT delete cryptographic keys on routine 405/428/408/500!
          let reconnectDelay;
          if (disconnectAction.isStreamConflict) {
            // Code 440 is Stream Conflict: give previous socket sufficient time to drop on WhatsApp servers
            reconnectDelay = Math.min(15000 + (reconnectAttempts * 5000), 35000);
            log('🔄', `Stream conflict (440). Attempt ${reconnectAttempts}. Waiting ${reconnectDelay / 1000}s for server socket to clear...`);
          } else if (disconnectAction.isVersionOrConnectionError) {
            reconnectDelay = Math.min(5000 + (reconnectAttempts * 3000), 30000);
            log('⚠️', `Connection failure / protocol mismatch (405). Preserving session credentials. Retrying in ${reconnectDelay / 1000}s...`);
          } else {
            reconnectDelay = Math.min(3000 + (reconnectAttempts * 2000), 20000);
            log('🔄', `Reconnecting in ${reconnectDelay / 1000} seconds...`);
          }
          botReconnectTimeout = setTimeout(startBot, reconnectDelay);
        }

      } else if (connection === 'open') {
        isConnected = true;
        qrCodeDataURL = null;
        pairingCode = null;
        botStatus = 'Connected';

        // Only reset reconnect attempts after socket remains stable for 30s
        if (connectionStabilizedTimer) clearTimeout(connectionStabilizedTimer);
        connectionStabilizedTimer = setTimeout(() => {
          if (isConnected) {
            reconnectAttempts = 0;
            log('🟢', 'WhatsApp connection stabilized (30s+). Reconnection counters reset.');
          }
        }, 30000);

        // 🔧 Reset decryption failure counter on successful connection
        decryptFailTimestamps = [];

        log('✅', '🎉 CONNECTED TO WHATSAPP!');
        void saveLastKnownWaVersion(version);

        if (authState?.saveCreds) {
          await authState.saveCreds();
          log('💾', 'Credentials saved');
        }

        log('🌍', 'Universal Mode: Bot is active for ALL chats.');
        if (CONFIG.GROUPS.CT_SOURCE) log('🏥', 'Monitoring CT Source Group');
        if (CONFIG.GROUPS.MRI_SOURCE) log('🏥', 'Monitoring MRI Source Group');

        // Signal pre-keys are automatically uploaded by Baileys when server count drops below threshold
      }
    });

    sock.ev.on('creds.update', async () => {
      if (authState?.saveCreds) {
        await authState.saveCreds();
      }
    });

    sock.ev.on('messages.upsert', async ({ messages, type }) => {
      log('📨', `messages.upsert event: type=${type}, count=${messages?.length || 0}`);
      if (type !== 'notify' && type !== 'append') {
        log('ℹ️', `Skipped unsupported upsert (type=${type})`);
        return;
      }

      for (const msg of messages) {
        const msgId = msg.key?.id;
        const chatId = msg.key?.remoteJid;
        const senderId = getSenderId(msg);
        const fromMe = Boolean(msg.key?.fromMe);

        if (msgId && msg.message) {
          offlineStanzaRetries.delete(msgId);
        }

        if (fromMe) {
          // 1. If sent by the bot process itself (tracked message ID), skip the echo
          if (isOurBotMessage(chatId, msgId)) {
            recordIncomingMessage({ msgId, chatId, senderId, fromMe: true, decision: 'ignored_bot_self_echo' });
            continue;
          }

          // 2. If sent from the human user's linked phone:
          const isSourceGroup = chatId === CONFIG.GROUPS.CT_SOURCE || chatId === CONFIG.GROUPS.MRI_SOURCE;
          const isSelf = isSelfChat(chatId);
          const hasBotReply = Boolean(
            msg.message?.extendedTextMessage?.contextInfo?.stanzaId &&
            isBotMessage(chatId, msg.message.extendedTextMessage.contextInfo.stanzaId)
          );

          // Allow: self-chat ("Message Yourself"), monitored source groups, or replies to bot messages.
          // Skip other external outgoing chats to avoid interfering with personal conversations.
          if (!isSelf && !isSourceGroup && !hasBotReply) {
            log('ℹ️', `Skipped outgoing human message in non-monitored chat ${chatId} (${msgId ? msgId.substring(0, 8) : 'unknown'})`);
            recordIncomingMessage({ msgId, chatId, senderId, fromMe: true, decision: 'ignored_outgoing_external_chat' });
            continue;
          }

          // If this is a protocol stub without content, record and ignore quietly without log spam
          if (!msg.message) {
            recordIncomingMessage({ msgId, chatId, senderId, fromMe: true, decision: 'ignored_outgoing_stub' });
            continue;
          }

          log('👤', `Processing human message from linked phone in ${isSelf ? 'Self-Chat' : chatId} (${msgId ? msgId.substring(0, 8) : 'unknown'})`);
        }

        // 🆔 DEDUPLICATION: Skip if we've already processed this message ID
        if (msgId && isMessageAlreadyProcessed(msgId)) {
          log('🔁', `Skipping duplicate message ${msgId.substring(0, 8)}...`);
          recordIncomingMessage({ msgId, chatId, senderId, decision: 'ignored_duplicate' });
          continue;
        }

        // 🔧 DECRYPTION FAILURE DETECTION
        if (!msg.message) {
          // If sent from phone (fromMe), this is a protocol sync/presence stub — ignore without retrying
          if (fromMe) {
            recordIncomingMessage({ msgId, chatId, senderId, fromMe: true, decision: 'ignored_outgoing_stub' });
            continue;
          }
          if (chatId && chatId !== 'status@broadcast') {
            recordIncomingMessage({ msgId, chatId, senderId, decision: 'empty_msg_decrypt_fail' });
            const isSourceGroup = chatId === CONFIG.GROUPS.CT_SOURCE || chatId === CONFIG.GROUPS.MRI_SOURCE;
            const isTargetGroup = chatId === CONFIG.GROUPS.CT_TARGET || chatId === CONFIG.GROUPS.MRI_TARGET;
            if (isSourceGroup || isTargetGroup) {
              // 🔄 Queue for retry instead of skipping
              log('⏳', `Empty message body from source/target group ${chatId} — queuing for retry (msg: ${msgId ? msgId.substring(0, 8) : 'unknown'}...)`);
              if (msgId && !pendingEmptyMessages.has(msgId)) {
                // Remove from processedMessageIds so it can be reprocessed on retry
                processedMessageIds.delete(msgId);
                pendingEmptyMessages.set(msgId, {
                  msg: msg,
                  retryCount: 0,
                  chatId: chatId,
                  timestamp: Date.now()
                });
                // Schedule first retry
                scheduleEmptyMessageRetry(msgId);
              }
            } else {
              log('⚠️', `Empty message body from ${chatId} (possible decryption failure)`);
              trackDecryptionFailure();
            }
          }
          continue;
        }

        // ✅ If the message was previously marked empty but arrived successfully now, stop its retry loop
        if (msgId && pendingEmptyMessages.has(msgId)) {
          const pending = pendingEmptyMessages.get(msgId);
          if (pending?.timerId) clearTimeout(pending.timerId);
          pendingEmptyMessages.delete(msgId);
          log('✅', `Empty message ${msgId.substring(0, 8)}... was successfully decrypted in a later event!`);
        }

        try {
          await handleMessage(sock, msg);
        } catch (error) {
          log('❌', `Message handling error: ${error.message}`);
        }
      }
    });

    // 🔄 Listen for message updates (content populated after initial delivery)
    sock.ev.on('messages.update', async (updates) => {
      for (const update of updates) {
        const msgId = update.key?.id;
        if (!msgId) continue;

        // Check if this was a pending empty message that now has content
        if (pendingEmptyMessages.has(msgId) && update.update?.message) {
          const pending = pendingEmptyMessages.get(msgId);
          if (pending?.timerId) clearTimeout(pending.timerId);
          log('✅', `Message update received for pending empty msg ${msgId.substring(0, 8)}... — now has content!`);

          // Reconstruct the message with the updated content
          const fullMsg = {
            ...pending.msg,
            message: update.update.message
          };

          // Remove from pending
          pendingEmptyMessages.delete(msgId);

          // Check dedup - remove from processed so it can be handled
          processedMessageIds.delete(msgId);

          // Now process it
          const isOurBot = isOurBotMessage(fullMsg.key?.remoteJid, msgId);
          if (!isOurBot && !isMessageAlreadyProcessed(msgId)) {
            try {
              await handleMessage(sock, fullMsg);
            } catch (error) {
              log('❌', `Message handling error (from update): ${error.message}`);
            }
          }
        }
      }
    });

  } catch (error) {
    log('💥', `Bot error: ${error.message}`);
    console.error(error);
    if (error.message && error.message.includes('MONGODB_URI is required in production')) {
      botStatus = 'Fatal: Missing MONGODB_URI in production';
      log('🛑', 'Halting rapid restart loop: MONGODB_URI is missing in production. Waiting 60s before retry.');
      if (botReconnectTimeout) clearTimeout(botReconnectTimeout);
      botReconnectTimeout = setTimeout(startBot, 60000);
    } else {
      botStatus = 'Error - restarting...';
      if (botReconnectTimeout) clearTimeout(botReconnectTimeout);
      botReconnectTimeout = setTimeout(startBot, 10000);
    }
  } finally {
    isBotStarting = false;
  }
}

// ======================================================================
// 🔄 EMPTY MESSAGE RETRY LOGIC (for auto group messages)
// ======================================================================
function scheduleEmptyMessageRetry(msgId) {
  const pending = pendingEmptyMessages.get(msgId);
  if (!pending) return;

  if (pending.timerId) {
    clearTimeout(pending.timerId);
  }

  // Progressive backoff: 2s, 3s, 4s, 5s, 5s, 5s, 5s, 5s (~34s total window)
  const retryStep = CONFIG.EMPTY_MSG_RETRY_STEP_MS !== undefined ? CONFIG.EMPTY_MSG_RETRY_STEP_MS : 1000;
  const retryDelay = Math.min(CONFIG.EMPTY_MSG_RETRY_DELAY_MS + (pending.retryCount * retryStep), 5000);

  pending.timerId = setTimeout(async () => {
    const stillPending = pendingEmptyMessages.get(msgId);
    if (!stillPending) return; // Already resolved via messages.update

    stillPending.retryCount++;

    try {
      if (stillPending.retryCount >= CONFIG.EMPTY_MSG_MAX_RETRIES) {
        log('⚠️', `Empty message ${msgId.substring(0, 8)}... failed after ${CONFIG.EMPTY_MSG_MAX_RETRIES} retries — giving up (auto group: ${stillPending.chatId})`);
        if (stillPending.timerId) clearTimeout(stillPending.timerId);
        pendingEmptyMessages.delete(msgId);
        return;
      }

      log('🔄', `Retry ${stillPending.retryCount}/${CONFIG.EMPTY_MSG_MAX_RETRIES} for empty message ${msgId.substring(0, 8)}... from auto group`);

      // Schedule next retry
      scheduleEmptyMessageRetry(msgId);

    } catch (error) {
      log('❌', `Retry error for ${msgId.substring(0, 8)}...: ${error.message}`);
      if (stillPending.timerId) clearTimeout(stillPending.timerId);
      pendingEmptyMessages.delete(msgId);
    }
  }, retryDelay);
}

// Periodic cleanup for stale pending messages (older than 2 minutes)
setInterval(() => {
  const now = Date.now();
  let cleaned = 0;
  for (const [msgId, pending] of pendingEmptyMessages) {
    if (now - pending.timestamp > 120000) { // 2 minutes
      if (pending.timerId) clearTimeout(pending.timerId);
      pendingEmptyMessages.delete(msgId);
      cleaned++;
    }
  }
  if (cleaned > 0) {
    log('🧹', `Cleaned ${cleaned} stale pending empty message(s)`);
  }
}, 60000).unref();
// ======================================================================

/**
 * 🟢 FIX (R1): Proactively, recursively, and robustly unwrap nested Baileys message wrappers
 * until reaching core content (imageMessage, videoMessage, audioMessage, documentMessage,
 * stickerMessage, conversation, extendedTextMessage, etc.).
 */
const unwrapMessage = (m, depth = 0, visited = new WeakSet()) => {
  if (!m || typeof m !== 'object') return null;
  if (depth > 15) return m; // Safety circuit breaker for extreme nesting
  if (visited.has(m)) return m; // Cycle detection
  visited.add(m);

  // 1. Known direct .message wrapper keys (FutureProof, containers, device sync, edits, etc.)
  const directWrapperKeys = [
    'viewOnceMessage',
    'viewOnceMessageV2',
    'viewOnceMessageV2Extension',
    'viewOnceMessageV3',
    'ephemeralMessage',
    'documentWithCaptionMessage',
    'editedMessage',
    'deviceSentMessage',
    'botInvokeMessage',
    'albumMessage',
    'groupMentionedMessage',
    'statusMentionMessage',
    'groupStatusMentionMessage',
    'lottieStickerMessage',
    'eventCoverImage',
    'associatedChildMessage',
    'pollCreationOptionImageMessage',
    'pollCreationMessageV4',
    'pollCreationMessageV5',
    'statusAddYours',
    'limitSharingMessage',
    'botTaskMessage',
    'questionMessage',
    'commentMessage',
    'encCommentMessage'
  ];

  for (const key of directWrapperKeys) {
    if (m[key]?.message) {
      return unwrapMessage(m[key].message, depth + 1, visited);
    }
  }

  // 2. Protocol message edit wrapper
  if (m.protocolMessage?.editedMessage) {
    return unwrapMessage(m.protocolMessage.editedMessage, depth + 1, visited);
  }

  // 3. Push-To-Video / Video Note (ptvMessage)
  if (m.ptvMessage) {
    if (m.ptvMessage.message) {
      return unwrapMessage(m.ptvMessage.message, depth + 1, visited);
    }
    if (m.ptvMessage.videoMessage) {
      return unwrapMessage({ videoMessage: m.ptvMessage.videoMessage }, depth + 1, visited);
    }
    // Normalize ptvMessage structure to standard videoMessage
    return { videoMessage: m.ptvMessage };
  }

  // 4. Template message wrappers
  if (m.templateMessage) {
    const tm = m.templateMessage;
    const template = tm.hydratedFourRowTemplate || tm.hydratedTemplate || tm.fourRowTemplate;
    if (template) {
      if (template.imageMessage) return unwrapMessage({ imageMessage: template.imageMessage }, depth + 1, visited);
      if (template.videoMessage) return unwrapMessage({ videoMessage: template.videoMessage }, depth + 1, visited);
      if (template.documentMessage) return unwrapMessage({ documentMessage: template.documentMessage }, depth + 1, visited);
      if (template.locationMessage) return unwrapMessage({ locationMessage: template.locationMessage }, depth + 1, visited);
      const text = template.hydratedContentText || template.contentText || '';
      if (text) return { conversation: text };
    }
    if (tm.interactiveMessageTemplate) {
      return unwrapMessage({ interactiveMessage: tm.interactiveMessageTemplate }, depth + 1, visited);
    }
  }

  // 5. Interactive message wrappers
  if (m.interactiveMessage) {
    const im = m.interactiveMessage;
    if (im.header) {
      if (im.header.imageMessage) return unwrapMessage({ imageMessage: im.header.imageMessage }, depth + 1, visited);
      if (im.header.videoMessage) return unwrapMessage({ videoMessage: im.header.videoMessage }, depth + 1, visited);
      if (im.header.documentMessage) return unwrapMessage({ documentMessage: im.header.documentMessage }, depth + 1, visited);
      if (im.header.locationMessage) return unwrapMessage({ locationMessage: im.header.locationMessage }, depth + 1, visited);
    }
    if (im.body?.text) {
      return { conversation: im.body.text };
    }
    if (im.carouselMessage?.cards?.[0]) {
      return unwrapMessage(im.carouselMessage.cards[0], depth + 1, visited);
    }
  }

  // 6. Buttons message wrappers
  if (m.buttonsMessage) {
    const bm = m.buttonsMessage;
    if (bm.imageMessage) return unwrapMessage({ imageMessage: bm.imageMessage }, depth + 1, visited);
    if (bm.videoMessage) return unwrapMessage({ videoMessage: bm.videoMessage }, depth + 1, visited);
    if (bm.documentMessage) return unwrapMessage({ documentMessage: bm.documentMessage }, depth + 1, visited);
    if (bm.locationMessage) return unwrapMessage({ locationMessage: bm.locationMessage }, depth + 1, visited);
    const text = bm.contentText || bm.text || '';
    if (text) return { conversation: text };
  }

  // 7. List message wrappers
  if (m.listMessage) {
    const lm = m.listMessage;
    const text = lm.description || lm.title || '';
    if (text) return { conversation: text };
  }

  // 8. Button / List response wrappers
  if (m.templateButtonReplyMessage?.selectedDisplayText) {
    return { conversation: m.templateButtonReplyMessage.selectedDisplayText };
  }
  if (m.buttonsResponseMessage?.selectedButtonId || m.buttonsResponseMessage?.selectedDisplayText) {
    return { conversation: m.buttonsResponseMessage.selectedDisplayText || m.buttonsResponseMessage.selectedButtonId };
  }
  if (m.listResponseMessage?.title || m.listResponseMessage?.singleSelectReply?.selectedRowId) {
    return { conversation: m.listResponseMessage.title || m.listResponseMessage.singleSelectReply?.selectedRowId };
  }

  // 9. Generic single-key wrapper fallback
  const keys = Object.keys(m);
  if (keys.length === 1 && m[keys[0]] && typeof m[keys[0]] === 'object' && m[keys[0]].message) {
    return unwrapMessage(m[keys[0]].message, depth + 1, visited);
  }

  return m;
};

async function handleMessage(sock, msg) {
  const chatId = msg.key.remoteJid;

  if (chatId === 'status@broadcast') return;

  const senderId = getSenderId(msg);
  const senderName = getSenderName(msg);
  const shortId = getShortSenderId(senderId);

  const isGroup = chatId.endsWith('@g.us');
  const isDM = !isGroup && chatId !== 'status@broadcast';
  const isSourceGroup = chatId === CONFIG.GROUPS.CT_SOURCE || chatId === CONFIG.GROUPS.MRI_SOURCE;
  const isTargetGroup = chatId === CONFIG.GROUPS.CT_TARGET || chatId === CONFIG.GROUPS.MRI_TARGET;
  
  if (isGroup) {
    if (!isSourceGroup && !isTargetGroup) {
      log('ℹ️', `Group message ignored from unmonitored group: ${chatId} (${senderName}). Configured CT_SOURCE=${CONFIG.GROUPS.CT_SOURCE}, MRI_SOURCE=${CONFIG.GROUPS.MRI_SOURCE}`);
      recordIncomingMessage({ msgId: msg.key?.id, chatId, senderId, senderName, isGroup: true, decision: `ignored_unmonitored_group (${chatId})` });
      return; 
    }
    
    log('📋', `Message from group: ${chatId} (Allowed: ALL)${isSourceGroup ? ' [SOURCE GROUP - silent mode]' : ''}${isTargetGroup ? ' [TARGET GROUP]' : ''}`);
  } else if (isDM) {
    log('👤', `Message from personal DM: ${chatId} - ${senderName} (...${shortId})`);
  }

  const content = unwrapMessage(msg.message);

  if (!content) {
    recordIncomingMessage({ msgId: msg.key?.id, chatId, senderId, decision: 'unwrap_empty' });
    return;
  }

  let messageType = Object.keys(content)[0];
  const targetTypes = ['imageMessage', 'videoMessage', 'documentMessage', 'audioMessage', 'conversation', 'extendedTextMessage', 'stickerMessage'];
  for (const t of targetTypes) {
    if (content[t]) {
      messageType = t;
      break;
    }
  }

  recordIncomingMessage({
    msgId: msg.key?.id,
    chatId,
    senderId,
    senderName,
    messageType,
    isSourceGroup,
    isTargetGroup,
    isDM,
    decision: `handled_${messageType}`
  });

  let quotedMessageId = null;
  let contextInfo = null;

  if (messageType === 'extendedTextMessage') {
    contextInfo = content.extendedTextMessage?.contextInfo;
  } else if (messageType === 'imageMessage') {
    contextInfo = content.imageMessage?.contextInfo;
  } else if (messageType === 'documentMessage') {
    contextInfo = content.documentMessage?.contextInfo;
  } else if (messageType === 'audioMessage') {
    contextInfo = content.audioMessage?.contextInfo;
  } else if (messageType === 'videoMessage') {
    contextInfo = content.videoMessage?.contextInfo;
  }

  if (contextInfo?.stanzaId) {
    quotedMessageId = contextInfo.stanzaId;

    if (isBotMessage(chatId, quotedMessageId)) {
      if (isSourceGroup) {
        log('🔇', `Ignoring reply-to-bot in source group from ${senderName} (...${shortId})`);
        return;
      }
      log('↩️', `Reply to bot from ${senderName} (...${shortId})`);

      await handleReplyToBot(sock, msg, chatId, quotedMessageId, senderId, senderName, messageType, content);
      return;
    }
  }

  if (messageType === 'imageMessage') {
    log('📷', `Image from ${senderName} (...${shortId})`);

    try {
      const buffer = await downloadMediaWithRetry(msg, 5);
      const caption = content.imageMessage.caption || '';

      const count = await addToUserBuffer(chatId, senderId, {
        type: 'image',
        data: buffer.toString('base64'),
        mimeType: content.imageMessage.mimetype || 'image/jpeg',
        caption: caption,
        timestamp: Date.now()
      });

      if (caption) {
        log('💬', ` └─ Caption: "${caption.substring(0, 50)}${caption.length > 50 ? '...' : ''}"`);
      }

      log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
      resetUserTimeout(chatId, senderId, senderName);

    } catch (error) {
      log('❌', `Image error: ${error.message}`);
    }
  }
  else if (messageType === 'videoMessage') {
    log('🎬', `Video from ${senderName} (...${shortId})`);

    try {
      const buffer = await downloadMediaWithRetry(msg, 5);
      const caption = content.videoMessage.caption || '';
      const mimeType = content.videoMessage.mimetype || 'video/mp4';

      const count = await addToUserBuffer(chatId, senderId, {
        type: 'video',
        data: buffer.toString('base64'),
        mimeType: mimeType,
        caption: caption,
        duration: content.videoMessage.seconds || 0,
        timestamp: Date.now()
      });

      if (caption) {
        log('💬', ` └─ Caption: "${caption.substring(0, 50)}${caption.length > 50 ? '...' : ''}"`);
      }

      log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
      resetUserTimeout(chatId, senderId, senderName);

    } catch (error) {
      log('❌', `Video error: ${error.message}`);
    }
  }
  else if (messageType === 'audioMessage') {
    const isVoice = content.audioMessage.ptt === true;
    const emoji = isVoice ? '🎤' : '🎵';

    log(emoji, `${isVoice ? 'Voice' : 'Audio'} from ${senderName} (...${shortId})`);

    try {
      const buffer = await downloadMediaWithRetry(msg, 5);

      const count = await addToUserBuffer(chatId, senderId, {
        type: isVoice ? 'voice' : 'audio',
        data: buffer.toString('base64'),
        mimeType: content.audioMessage.mimetype || 'audio/ogg',
        duration: content.audioMessage.seconds || 0,
        timestamp: Date.now()
      });

      log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
      resetUserTimeout(chatId, senderId, senderName);

    } catch (error) {
      log('❌', `Audio error: ${error.message}`);
    }
  }
  else if (messageType === 'documentMessage') {
    const docMime = content.documentMessage.mimetype || '';
    const fileName = content.documentMessage.fileName || 'document';
    const caption = content.documentMessage.caption || '';

    const fileType = getFileType(docMime, fileName);

    if (fileType === 'pdf') {
      log('📄', `PDF from ${senderName} (...${shortId}): ${fileName}`);

      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        const count = await addToUserBuffer(chatId, senderId, {
          type: 'pdf',
          data: buffer.toString('base64'),
          mimeType: 'application/pdf',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now()
        });

        if (caption) {
          log('💬', ` └─ Caption: "${caption.substring(0, 50)}${caption.length > 50 ? '...' : ''}"`);
        }

        log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
        resetUserTimeout(chatId, senderId, senderName);

      } catch (error) {
        log('❌', `PDF error: ${error.message}`);
      }
    }
    else if (fileType === 'audio') {
      log('🎵', `Audio file from ${senderName} (...${shortId}): ${fileName}`);

      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        const count = await addToUserBuffer(chatId, senderId, {
          type: 'audio',
          data: buffer.toString('base64'),
          mimeType: docMime || 'audio/mpeg',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now()
        });

        if (caption) {
          log('💬', ` └─ Caption: "${caption.substring(0, 50)}${caption.length > 50 ? '...' : ''}"`);
        }

        log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
        resetUserTimeout(chatId, senderId, senderName);

      } catch (error) {
        log('❌', `Audio file error: ${error.message}`);
      }
    }
    else if (fileType === 'video') {
      log('🎬', `Video file from ${senderName} (...${shortId}): ${fileName}`);

      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        const count = await addToUserBuffer(chatId, senderId, {
          type: 'video',
          data: buffer.toString('base64'),
          mimeType: docMime || 'video/mp4',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now()
        });

        if (caption) {
          log('💬', ` └─ Caption: "${caption.substring(0, 50)}${caption.length > 50 ? '...' : ''}"`);
        }

        log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
        resetUserTimeout(chatId, senderId, senderName);

      } catch (error) {
        log('❌', `Video file error: ${error.message}`);
      }
    }
    else {
      log('📎', `Skipping unsupported file: ${fileName} (${docMime})`);
    }
  }
  else if (messageType === 'conversation' || messageType === 'extendedTextMessage') {
    const text = (content.conversation || content.extendedTextMessage?.text || '').trim();

    if (!text) return;

    // 📝 SOURCE GROUP: We ALLOW text messages here so that patient names (e.g. "Paruvatham")
    // sent as separate messages or replies are buffered alongside their images!
    if (isSourceGroup) {
      log('📝', `Buffering text "${text.substring(0, 20)}..." in source group from ${senderName} (...${shortId})`);
      // We do NOT return here. We let it fall through to be added to the buffer.
    }

    // 🔇 TARGET GROUP: Ignore plain text to avoid processing random chatter, but allow commands
    if (isTargetGroup) {
      const lowerText = text.toLowerCase().trim();
      const isCommand = CONFIG.COMMANDS.includes(lowerText) || /^(\.|\.\.|help|\?|clear|status)$/.test(lowerText);
      if (!isCommand) {
        log('🔇', `Ignoring plain text "${text.substring(0, 20)}" in target group from ${senderName} (...${shortId})`);
        return;
      }
    }

    // CHECK FOR TRIGGERS

    const isPrimaryTrigger = /^(\.|(\.[1-3]))$/.test(text);
    const isSecondaryTrigger = /^(\.\.|(\.\.[1-3]))$/.test(text);

    if (isPrimaryTrigger || isSecondaryTrigger) {
      log('🔔', `Trigger command "${text}" from ${senderName} (...${shortId})`);

      // 🚫 NEW: Reject trigger commands in groups
      if (isGroup) {
        log('🔇', `Rejecting trigger command in group from ${senderName} (...${shortId})`);
        await safeSendMessage(sock, chatId, {
          text: `ℹ️ @${senderId.split('@')[0]}, the *${text}* command only works in my Direct Messages. Please message me privately to generate clinical profiles!`,
          mentions: [senderId]
        });
        return;
      }

      await new Promise(r => setTimeout(r, 1000));

      const userBufferCount = await getUserBufferCount(chatId, senderId);

      if (userBufferCount > 0) {
        clearUserTimeout(chatId, senderId);
        const mediaFiles = await clearUserBuffer(chatId, senderId);

        const lastChar = text.slice(-1);
        let targetFps = 3;
        if (!isNaN(parseInt(lastChar))) {
          targetFps = parseInt(lastChar);
        }

        const batches = groupMediaSmartly(mediaFiles);

        if (batches.length > 1) {
          log('🔀', `Manual Trigger: Detected ${batches.length} distinct patient contexts.`);
        }

        for (let i = 0; i < batches.length; i++) {
          const batch = batches[i];
          if (batch.length === 0) continue;

          const modeLabel = isSecondaryTrigger ? 'SECONDARY/CHAINED' : 'PRIMARY';
          log('🤖', `Processing Batch ${i+1}/${batches.length} (${batch.length} items) with FPS=${targetFps}. Mode: ${modeLabel}`);

          await processMedia(sock, chatId, batch, false, null, senderId, senderName, null, targetFps, isSecondaryTrigger);

          if (i < batches.length - 1) {
            await new Promise(r => setTimeout(r, 2000));
          }
        }

      } else {
        await safeSendMessage(sock, chatId, {
          text: `ℹ️ @${senderId.split('@')[0]}, you have no files buffered.\n\nSend files first, then send *.* (Standard) or *..* (Secondary Analysis).\nAdd numbers for video speed (e.g. .2 or ..2)\n\n💡 _Or reply to my previous response to ask questions!_`,
          mentions: [senderId]
        });
      }
    }
    else if (text.toLowerCase() === 'help' || text === '?') {
      await safeSendMessage(sock, chatId, {
        text: `🏥 *Clinical Profile Bot*\n\n*Universal Mode Active*\nI work in this chat and any group I'm added to!\n\n*Supported Files:*\n📷 Images, 📄 PDFs, 🎤 Voice, 🎵 Audio, 🎬 Video\n\n*Commands:*\n• *.* - Standard Clinical Profile (Smart 3 FPS)\n• *..* - Secondary Chained Analysis (Profile + Advice)\n• *.1 / ..1* - Process with Smart 1 FPS\n• *.2 / ..2* - Process with Smart 2 FPS\n• *clear* - Clear buffer\n• *status* - Check status\n\n*Reply Feature:*\nReply to my messages to ask questions or provide corrections!\n\n*📥 Input Media Summary:*\nEach generated report confirms the exact count and type of media received.`
      });
    }
    else if (text.toLowerCase() === 'clear') {
      const userItems = await clearUserBuffer(chatId, senderId);
      clearUserTimeout(chatId, senderId);

      if (userItems.length > 0) {
        const counts = { images: 0, pdfs: 0, audio: 0, video: 0, texts: 0 };
        userItems.forEach(m => {
          if (m.type === 'image') counts.images++;
          else if (m.type === 'pdf') counts.pdfs++;
          else if (m.type === 'audio' || m.type === 'voice') counts.audio++;
          else if (m.type === 'video') counts.video++;
          else if (m.type === 'text') counts.texts++;
        });

        await safeSendMessage(sock, chatId, {
          text: `🗑 @${senderId.split('@')[0]}, cleared your buffer:\n📷 ${counts.images} image(s)\n📄 ${counts.pdfs} PDF(s)\n🎵 ${counts.audio} audio\n🎬 ${counts.video} video(s)\n💬 ${counts.texts} text(s)`,
          mentions: [senderId]
        });
      } else {
        await safeSendMessage(sock, chatId, {
          text: `ℹ️ @${senderId.split('@')[0]}, your buffer is empty.`,
          mentions: [senderId]
        });
      }
    }
    else if (text.toLowerCase() === 'ping') {
      log('🟢', `Ping received from ...${shortId}`);
      console.log("PING MSG KEY:", JSON.stringify(msg.key, null, 2));
      console.log("PING MSG SENDER INFO:", msg.pushName, senderId, chatId);
      try {
        await safeSendMessage(sock, chatId, { text: 'pong' }, { quoted: msg });
        log('🟢', `Pong sent successfully to ...${shortId}`);
      } catch (err) {
        log('❌', `Pong failed: ${err.message}`);
      }
      return;
    }
    else if (text.toLowerCase() === 'status') {
      const stats = await getTotalBufferStats(chatId);
      const userCount = await getUserBufferCount(chatId, senderId);
      const storedContexts = chatContexts.has(chatId) ? chatContexts.get(chatId).size : 0;

      await safeSendMessage(sock, chatId, {
        text: `📊 *Status*\n\n*Your Buffer:* ${userCount} item(s)\n\n*Chat Total:*\n👥 Active users: ${stats.users}\n📷 Images: ${stats.images}\n📄 PDFs: ${stats.pdfs}\n🎵 Audio: ${stats.audio}\n🎬 Video: ${stats.video}\n💬 Texts: ${stats.texts}\n━━━━━━━━━━\n📦 Total buffered: ${stats.total}\n🧠 Stored contexts: ${storedContexts}\n✅ Processed: ${processedCount}\n🗄 MongoDB: ${mongoConnected ? 'Connected' : 'Not connected'}\n🔑 API Keys: ${CONFIG.API_KEYS.length} available\n🔧 Decrypt Fails (1min): ${decryptFailTimestamps.length}/${CONFIG.DECRYPT_FAIL_THRESHOLD}\n⏳ Pending Retries: ${pendingEmptyMessages.size}`
      });
    }
    else {
      log('💬', `Text from ${senderName} (...${shortId}): "${text.substring(0, 50)}${text.length > 50 ? '...' : ''}"`);

      const count = await addToUserBuffer(chatId, senderId, {
        type: 'text',
        content: text,
        sender: senderName,
        timestamp: Date.now()
      });

      log('📦', `Buffer for ...${shortId}: ${count} item(s)`);
      resetUserTimeout(chatId, senderId, senderName);
    }
  }
  else {
    // Log unhandled message types to debug "missed" images (e.g. albums, new WhatsApp features)
    log('❓', `Unhandled messageType "${messageType}" from ${senderName} (...${shortId}). Full message: ${JSON.stringify(Object.keys(content))}`);
  }
}

async function handleReplyToBot(sock, msg, chatId, quotedMessageId, senderId, senderName, messageType, content) {
  const storedContext = getStoredContext(chatId, quotedMessageId);
  const shortId = getShortSenderId(senderId);
  const isGroup = chatId.endsWith('@g.us');

  if (!storedContext) {
    // 🔧 FIX #1: Updated expiry message from "30 min limit" to "12 hour limit"
    log('⚠️', `Context expired for ...${shortId}`);
    await safeSendMessage(sock, chatId, {
      text: `⏰ @${senderId.split('@')[0]}, that context has expired (12 hour limit).\n\nPlease send new files and use "." to process.`,
      mentions: [senderId]
    });
    return;
  }

  // ======================================================================
  // 🆕 GROUP CHAT REPLY: Exclusively use source media + user text, NO system instruction
  // ======================================================================
  if (isGroup) {
    // Extract user's question text
    let userQuestion = '';

    if (messageType === 'conversation') {
      userQuestion = (content.conversation || '').trim();
    } else if (messageType === 'extendedTextMessage') {
      userQuestion = (content.extendedTextMessage?.text || '').trim();
    }

    if (!userQuestion) {
      await safeSendMessage(sock, chatId, {
        text: `ℹ️ @${senderId.split('@')[0]}, please type your question as text when replying to the message.`,
        mentions: [senderId]
      });
      return;
    }

    log('💬', `Group reply-question from ...${shortId}: "${userQuestion.substring(0, 80)}..."`);

    // Build content parts from the ORIGINAL source documents
    const sourceMedia = storedContext.mediaFiles;
    const contentParts = [];

    for (const media of sourceMedia) {
      if (media.data && media.mimeType && (media.type === 'image' || media.type === 'pdf' || media.type === 'audio' || media.type === 'voice' || media.type === 'video')) {
        if (media.type === 'image') {
          const opt = await optimizeImageForAi(media.data, media.mimeType);
          contentParts.push({
            inlineData: {
              data: opt.data,
              mimeType: opt.mimeType
            }
          });
        } else {
          contentParts.push({
            inlineData: {
              data: media.data,
              mimeType: media.mimeType
            }
          });
        }
      }
    }

    // EXCLUSIVELY: source documents as inline data + user's question as text — NO system instruction
    const requestContent = contentParts.length > 0
      ? [userQuestion, ...contentParts]
      : [userQuestion];

    try {
      log('🔄', `Group reply (NO system instruction): Sending ${contentParts.length} source doc(s) + question to model for ...${shortId}`);

      // Call Gemini with NO system instruction (null)
      const responseText = await generateGeminiContent(requestContent, null);

      let finalText = responseText.length <= 60000
        ? responseText
        : responseText.substring(0, 60000) + '\n\n_(truncated)_';

      // Add the group reply footer
      finalText += GROUP_REPLY_FOOTER;

      const sentMessage = await safeSendMessage(sock, chatId, {
        text: finalText,
        mentions: [senderId]
      });

      if (sentMessage?.key?.id) {
        const messageId = sentMessage.key.id;
        trackBotMessage(chatId, messageId);
        // Store context with the SAME source media files so further replies also work
        storeContext(chatId, messageId, sourceMedia, responseText, senderId);
        log('💾', `Group reply context stored for ...${shortId}`);
      }

      processedCount++;
      log('📤', `Group reply sent for ...${shortId}`);

    } catch (error) {
      log('❌', `Group reply error for ...${shortId}: ${error.message}`);
      await safeSendMessage(sock, chatId, {
        text: `❌ @${senderId.split('@')[0]}, error processing your question:\n_${error.message}_\n\nPlease try again later.`,
        mentions: [senderId]
      });
    }

    return;
  }
  // ======================================================================
  // END GROUP CHAT REPLY — below is the original private chat reply logic
  // ======================================================================

  const newContent = [];
  let userTextInput = '';

  if (messageType === 'conversation') {
    const text = content.conversation || '';
    if (text.trim()) {
      userTextInput = text.trim();
      newContent.push({
        type: 'text',
        content: text.trim(),
        sender: senderName,
        timestamp: Date.now(),
        isFollowUp: true
      });
      log('💬', `Follow-up text (conversation) from ...${shortId}: "${text.substring(0, 50)}..."`);
    }
  }
  else if (messageType === 'extendedTextMessage') {
    const text = content.extendedTextMessage?.text || '';
    if (text.trim()) {
      userTextInput = text.trim();
      newContent.push({
        type: 'text',
        content: text.trim(),
        sender: senderName,
        timestamp: Date.now(),
        isFollowUp: true
      });
      log('💬', `Follow-up text (extended) from ...${shortId}: "${text.substring(0, 50)}..."`);
    }
  }
  else if (messageType === 'imageMessage') {
    try {
      const buffer = await downloadMediaWithRetry(msg, 5);
      const caption = content.imageMessage.caption || '';

      newContent.push({
        type: 'image',
        data: buffer.toString('base64'),
        mimeType: content.imageMessage.mimetype || 'image/jpeg',
        caption: caption,
        timestamp: Date.now(),
        isFollowUp: true
      });
      if (caption) userTextInput = caption;
      log('📷', `Follow-up image from ...${shortId}`);
    } catch (error) {
      log('❌', `Image error: ${error.message}`);
    }
  }
  else if (messageType === 'videoMessage') {
    try {
      const buffer = await downloadMediaWithRetry(msg, 5);
      const caption = content.videoMessage.caption || '';

      newContent.push({
        type: 'video',
        data: buffer.toString('base64'),
        mimeType: content.videoMessage.mimetype || 'video/mp4',
        caption: caption,
        duration: content.videoMessage.seconds || 0,
        timestamp: Date.now(),
        isFollowUp: true
      });
      if (caption) userTextInput = caption;
      log('🎬', `Follow-up video from ...${shortId}`);
    } catch (error) {
      log('❌', `Video error: ${error.message}`);
    }
  }
  else if (messageType === 'audioMessage') {
    try {
      const buffer = await downloadMediaWithRetry(msg, 5);
      const isVoice = content.audioMessage.ptt === true;

      newContent.push({
        type: isVoice ? 'voice' : 'audio',
        data: buffer.toString('base64'),
        mimeType: content.audioMessage.mimetype || 'audio/ogg',
        duration: content.audioMessage.seconds || 0,
        timestamp: Date.now(),
        isFollowUp: true
      });
      log(isVoice ? '🎤' : '🎵', `Follow-up audio from ...${shortId}`);
    } catch (error) {
      log('❌', `Audio error: ${error.message}`);
    }
  }
  else if (messageType === 'documentMessage') {
    const docMime = content.documentMessage.mimetype || '';
    const fileName = content.documentMessage.fileName || 'document';
    const caption = content.documentMessage.caption || '';

    const fileType = getFileType(docMime, fileName);

    if (fileType === 'pdf') {
      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        newContent.push({
          type: 'pdf',
          data: buffer.toString('base64'),
          mimeType: 'application/pdf',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now(),
          isFollowUp: true
        });
        if (caption) userTextInput = caption;
        log('📄', `Follow-up PDF from ...${shortId}`);
      } catch (error) {
        log('❌', `PDF error: ${error.message}`);
      }
    }
    else if (fileType === 'audio') {
      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        newContent.push({
          type: 'audio',
          data: buffer.toString('base64'),
          mimeType: docMime || 'audio/mpeg',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now(),
          isFollowUp: true
        });
        if (caption) userTextInput = caption;
        log('🎵', `Follow-up audio file from ...${shortId}`);
      } catch (error) {
        log('❌', `Audio file error: ${error.message}`);
      }
    }
    else if (fileType === 'video') {
      try {
        const buffer = await downloadMediaWithRetry(msg, 5);

        newContent.push({
          type: 'video',
          data: buffer.toString('base64'),
          mimeType: docMime || 'video/mp4',
          fileName: fileName,
          caption: caption,
          timestamp: Date.now(),
          isFollowUp: true
        });
        if (caption) userTextInput = caption;
        log('🎬', `Follow-up video file from ...${shortId}`);
      } catch (error) {
        log('❌', `Video file error: ${error.message}`);
      }
    }
  }

  if (newContent.length === 0) {
    await safeSendMessage(sock, chatId, {
      text: `ℹ️ @${senderId.split('@')[0]}, please include text, image, PDF, audio, or video in your reply.`,
      mentions: [senderId]
    });
    return;
  }

  const isUserQuestion = isQuestion(userTextInput);

  const combinedMedia = [...storedContext.mediaFiles, ...newContent];

  log('🔄', `Regenerating for ...${shortId}: ${storedContext.mediaFiles.length} original + ${newContent.length} new (isQuestion: ${isUserQuestion})`);

  await processMedia(sock, chatId, combinedMedia, true, storedContext.response, senderId, senderName, userTextInput);
}

let generateGeminiContentMock = null;
let generateContentAttemptOverride = null;
const modelCooldowns = new Map();
const modelKeyCooldowns = new Map();
const DEFAULT_GEMINI_TIMEOUT_MS = 55000;

function setGenerateGeminiContentMock(mockFn) {
  generateGeminiContentMock = mockFn;
}

function setGenerateContentAttemptOverride(fn) {
  generateContentAttemptOverride = fn;
}

function classifyGeminiError(errMsg = '') {
  const msg = String(errMsg || '');
  const isInvalidKey =
    msg.includes('API key not valid') ||
    msg.includes('API_KEY_INVALID') ||
    msg.includes('API_KEY_SERVICE_BLOCKED') ||
    msg.includes('reported as leaked');
  const isRateLimit =
    msg.includes('429') ||
    msg.includes('Quota exceeded') ||
    msg.includes('RESOURCE_EXHAUSTED') ||
    msg.includes('Too Many Requests');
  const isDailyQuota =
    msg.includes('PerDay') ||
    msg.includes('per day') ||
    /retry in \d+h/i.test(msg);
  const isNonRetryable =
    !isInvalidKey &&
    !isRateLimit &&
    (
      msg.includes('400') ||
      msg.includes('INVALID_ARGUMENT') ||
      msg.includes('413') ||
      /Payload Too Large/i.test(msg) ||
      /SAFETY|PROHIBITED_CONTENT|RECITATION/i.test(msg) ||
      msg.includes('Empty response from API')
    );
  return { isInvalidKey, isRateLimit, isDailyQuota, isNonRetryable };
}

async function runWithTimeout(taskFn, timeoutMs = DEFAULT_GEMINI_TIMEOUT_MS, label = 'Gemini request') {
  const controller = new AbortController();
  let timer = null;
  try {
    return await Promise.race([
      Promise.resolve().then(() => taskFn(controller.signal)),
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          try { controller.abort(); } catch (_) {}
          reject(new Error(`${label} timed out after ${timeoutMs}ms`));
        }, timeoutMs);
        timer.unref?.();
      })
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function estimateRequestPayloadBytes(requestContent) {
  if (!Array.isArray(requestContent)) return 0;
  let bytes = 0;
  for (const part of requestContent) {
    if (typeof part === 'string') bytes += part.length;
    else if (part?.inlineData?.data) bytes += part.inlineData.data.length;
  }
  return bytes;
}

// 🟢 MODIFIED: Robust Fallback Model Chain Logic with Timeouts, Per-(Model,Key) Cooldowns & Non-Retryable Short-Circuit
async function generateGeminiContent(requestContent, systemInstruction) {
  if (generateGeminiContentMock) {
    return await generateGeminiContentMock(requestContent, systemInstruction);
  }
  if (!CONFIG.API_KEYS || CONFIG.API_KEYS.length === 0) {
    CONFIG.API_KEYS = getApiKeys();
  }

  let lastErrorMsg = '';
  const callTimeoutMs = Number(CONFIG.GEMINI_CALL_TIMEOUT_MS) > 0 ? Number(CONFIG.GEMINI_CALL_TIMEOUT_MS) : DEFAULT_GEMINI_TIMEOUT_MS;
  const payloadBytes = estimateRequestPayloadBytes(requestContent);
  const maxAttemptsPerModel = payloadBytes > 1024 * 1024 ? 4 : Infinity;

  const safetySettings = [
    { category: HarmCategory.HARM_CATEGORY_HARASSMENT, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
  ];

  const tryModel = async (modelName, useThinking) => {
    const now = Date.now();
    if (modelCooldowns.has(modelName) && now < modelCooldowns.get(modelName)) {
      log('⏳', `Model ${modelName} is in quota cooldown (${Math.round((modelCooldowns.get(modelName) - now) / 1000)}s remaining). Cascading immediately...`);
      return null;
    }

    const keysToTry = [...CONFIG.API_KEYS];
    let allRateLimited = true;
    let isDailyQuotaExhausted = false;
    let attemptsMade = 0;

    for (let i = 0; i < keysToTry.length; i++) {
      const currentKey = keysToTry[i];
      if (!CONFIG.API_KEYS.includes(currentKey)) continue;

      const modelKeyId = `${modelName}:${currentKey}`;
      const keyCooldownUntil = modelKeyCooldowns.get(modelKeyId) || 0;
      if (Date.now() < keyCooldownUntil) {
        continue;
      }

      if (attemptsMade >= maxAttemptsPerModel) {
        log('🛑', `Reached ${maxAttemptsPerModel}-key upload cap for large payload (${Math.round(payloadBytes / 1024)}KB) on ${modelName}. Cascading...`);
        allRateLimited = false;
        break;
      }
      attemptsMade++;

      try {
        if (attemptsMade > 1) {
          log('⚠️', `Retrying with Backup Key #${i + 1} (...${currentKey.slice(-4)}) on ${modelName}...`);
          await new Promise(resolve => setTimeout(resolve, 300));
        }

        const responseText = await runWithTimeout(async (signal) => {
          if (generateContentAttemptOverride) {
            return await generateContentAttemptOverride(currentKey, modelName, requestContent, signal);
          }
          const genAI = new GoogleGenerativeAI(currentKey);
          const modelConfig = {
            model: modelName,
            safetySettings: safetySettings
          };
          if (systemInstruction) {
            modelConfig.systemInstruction = systemInstruction;
          }
          if (useThinking) {
            modelConfig.generationConfig = {
              thinkingConfig: { thinkingLevel: 'HIGH' }
            };
          }

          const model = genAI.getGenerativeModel(modelConfig);
          const result = await model.generateContent(requestContent, { signal });
          const text = result.response.text();
          if (!text) {
            const feedback = JSON.stringify(result.response.promptFeedback || {});
            throw new Error(`Empty response from API (Safety/Filter/Glitch). Feedback: ${feedback}`);
          }
          return text;
        }, callTimeoutMs, `${modelName} (...${currentKey.slice(-4)})`);

        if (!responseText) {
          throw new Error('Empty response from API');
        }

        modelKeyCooldowns.delete(modelKeyId);

        if (i > 0) {
          const idx = CONFIG.API_KEYS.indexOf(currentKey);
          if (idx > 0) {
            CONFIG.API_KEYS.splice(idx, 1);
            CONFIG.API_KEYS.unshift(currentKey);
          }
        }

        return responseText;

      } catch (error) {
        lastErrorMsg = error.message;
        const { isInvalidKey, isRateLimit, isDailyQuota, isNonRetryable } = classifyGeminiError(lastErrorMsg);

        if (isInvalidKey) {
          log('🚫', `Key (...${currentKey.slice(-4)}) is permanently INVALID/REVOKED. Pruning from pool.`);
          CONFIG.API_KEYS = CONFIG.API_KEYS.filter(k => k !== currentKey);
          continue;
        }

        if (isNonRetryable) {
          allRateLimited = false;
          log('🛑', `Non-retryable error on ${modelName} (${lastErrorMsg}). Skipping remaining keys for this model.`);
          break;
        }

        if (isRateLimit) {
          if (isDailyQuota) {
            isDailyQuotaExhausted = true;
          }
          const keyCooldownMs = isDailyQuota ? 60 * 60 * 1000 : 2 * 60 * 1000;
          modelKeyCooldowns.set(modelKeyId, Date.now() + keyCooldownMs);
          log('⚠️', `Key (...${currentKey.slice(-4)}) rate-limited on ${modelName} (cooldown ${Math.round(keyCooldownMs / 60000)}m). Rotating to back.`);
          const idx = CONFIG.API_KEYS.indexOf(currentKey);
          if (idx > -1 && CONFIG.API_KEYS.length > 1) {
            CONFIG.API_KEYS.splice(idx, 1);
            CONFIG.API_KEYS.push(currentKey);
          }
        } else {
          allRateLimited = false;
          log('❌', `Key (...${currentKey.slice(-4)}) failed on ${modelName}: ${error.message}`);
        }
      }
    }

    if (allRateLimited && keysToTry.length > 0) {
      const cooldownMs = isDailyQuotaExhausted ? 60 * 60 * 1000 : 15 * 60 * 1000;
      log('⏸️', `All ${keysToTry.length} keys exhausted quota for ${modelName}. Putting ${modelName} on ${Math.round(cooldownMs / 60000)}m cooldown.`);
      modelCooldowns.set(modelName, Date.now() + cooldownMs);
    }

    return null;
  };

  const candidateModels = [
    CONFIG.GEMINI_MODEL,
    CONFIG.GEMINI_MODEL_FALLBACK_1,
    CONFIG.GEMINI_MODEL_FALLBACK_2,
    CONFIG.GEMINI_MODEL_FALLBACK_3,
    CONFIG.GEMINI_MODEL_FALLBACK_4
  ].filter(m => m && isAllowedGeminiModel(m));

  // Strict requested hierarchy: gemini-3-flash-preview -> gemini-3.5-flash -> gemini-3.5-flash-lite (High thinking)
  const effectiveModels = candidateModels.length > 0 ? candidateModels : REQUESTED_DEFAULT_MODEL_HIERARCHY;
  const MODEL_CHAIN = effectiveModels.map(name => ({ name, thinking: name.includes('lite') }));

  // Deduplicate model names preserving order
  const uniqueModels = MODEL_CHAIN.filter((m, idx, arr) => m.name && arr.findIndex(x => x.name === m.name) === idx);

  for (let mIdx = 0; mIdx < uniqueModels.length; mIdx++) {
    const { name: modelName, thinking: useThinking } = uniqueModels[mIdx];
    if (mIdx > 0) {
      log('⚠️', `Cascading to fallback model [${mIdx + 1}/${uniqueModels.length}]: ${modelName}...`);
    }

    const responseText = await tryModel(modelName, useThinking);
    if (responseText) {
      return responseText + `\n\n_{model used: ${modelName}}_`;
    }
  }

  // All models failed across all keys
  throw new Error(`All ${CONFIG.API_KEYS.length} API keys failed across all cascade models. Last error: ${lastErrorMsg}`);
}

async function runStartupRecovery() {
  const pendingModel = getPendingMediaModel();
  if (pendingModel) {
    try {
      const abandoned = await pendingModel.distinct('chatId', { processed: false });
      if (abandoned.length > 0) {
        log('🔄', `Found ${abandoned.length} chats with unprocessed media. Waking up queues...`);
        for (const chatId of abandoned) {
          const users = await pendingModel.distinct('senderId', { chatId, processed: false });
          for (const senderId of users) {
            const count = await getUserBufferCount(chatId, senderId);
            log('🔄', `Recovered ${count} pending items for ${senderId} in ${chatId}`);
            const mediaFiles = await clearUserBuffer(chatId, senderId);
            if (mediaFiles.length > 0) {
              const batches = groupMediaSmartly(mediaFiles);
              
              const isCTGroup = chatId === CONFIG.GROUPS.CT_SOURCE || chatId === CONFIG.GROUPS.CT_TARGET;
              const isMRIGroup = chatId === CONFIG.GROUPS.MRI_SOURCE || chatId === CONFIG.GROUPS.MRI_TARGET;
              
              if (!isCTGroup && !isMRIGroup && chatId.endsWith('@g.us')) {
                log('🗑️', `Nuking ghost media from unauthorized group ${chatId} during startup recovery`);
                try { await pendingModel.deleteMany({ chatId }); } catch(e) {}
                continue;
              }

              let targetChatId = null;
              if (isCTGroup) targetChatId = CONFIG.GROUPS.CT_TARGET;
              else if (isMRIGroup) targetChatId = CONFIG.GROUPS.MRI_TARGET;
              
              for (let i = 0; i < batches.length; i++) {
                const batch = batches[i];
                if (batch.length === 0) continue;
                await processMedia(sock, chatId, batch, false, null, senderId, senderId.split('@')[0], null, 3, false, targetChatId);
              }
            }
          }
        }
      }
      // Clean up orphaned binary-less PendingMedia records (binary blobs are RAM-only after restart)
      const orphanRes = await pendingModel.updateMany(
        { processed: false, type: { $ne: 'text' }, data: { $in: ['', null] } },
        { $set: { processed: true, status: 'failed' } }
      );
      if (orphanRes?.modifiedCount > 0) {
        log('🧹', `Marked ${orphanRes.modifiedCount} orphaned binary-less pending media record(s) as processed after restart`);
      }
    } catch(e) {
      log('⚠️', 'Error during startup recovery: ' + e.message);
    }
  }
}

const activeProcessingUsers = new Set();

async function processMedia(sockParam, chatId, mediaFiles, isFollowUp = false, previousResponse = null, senderId, senderName, userTextInput = null, targetFps = 3, isSecondaryMode = false, targetChatId = null, retryAttempt = 0) {
  const currentSock = sockParam || sock;
  const shortId = getShortSenderId(senderId);
  const destinationChatId = targetChatId || chatId;
  const isDestinationGroup = destinationChatId.endsWith('@g.us');
  const userLockKey = `${chatId}:${senderId}`;

  if (activeProcessingUsers.has(userLockKey)) {
    log('⚠️', `Concurrent processMedia execution blocked for ...${shortId} in ${chatId}`);
    return;
  }

  activeProcessingUsers.add(userLockKey);

  try {
    const counts = { images: 0, pdfs: 0, audio: 0, video: 0, texts: 0, followUps: 0 };
    const textContents = [];
    const captions = [];
    const binaryMedia = [];
    const followUpTexts = [];

    // === VIDEO PRE-PROCESSING START ===
    const processedMedia = [];

    for (const m of mediaFiles) {
      if (m.type === 'video') {
        log('🎬', `Processing video for ...${shortId} (Target FPS: ${targetFps})`);
        try {
          const videoBuffer = Buffer.from(m.data, 'base64');
          const frames = await extractFramesFromVideo(videoBuffer, targetFps);
          log('📸', `Extracted ${frames.length} smart frames from video`);

          frames.forEach(frameData => {
            processedMedia.push({
              type: 'image',
              data: frameData,
              mimeType: 'image/jpeg',
              caption: m.caption ? `[Frame from video] ${m.caption}` : '[Frame from video]',
              timestamp: m.timestamp,
              isFollowUp: m.isFollowUp
            });
          });
        } catch (err) {
          log('❌', `Video extraction failed: ${err.message}. processing as standard video.`);
          processedMedia.push(m);
        }
      } else {
        processedMedia.push(m);
      }
    }
    // === VIDEO PRE-PROCESSING END ===

    processedMedia.forEach(m => {
      if (m.isFollowUp) counts.followUps++;

      if (m.type === 'image') {
        counts.images++;
        binaryMedia.push(m);
        if (m.caption) {
          if (m.isFollowUp) {
            followUpTexts.push(`[Additional image caption]: ${m.caption}`);
          } else {
            captions.push(`[Image caption]: ${m.caption}`);
          }
        }
      }
      else if (m.type === 'pdf') {
        counts.pdfs++;
        binaryMedia.push(m);
        if (m.caption) {
          if (m.isFollowUp) {
            followUpTexts.push(`[Additional PDF caption]: ${m.caption}`);
          } else {
            captions.push(`[PDF caption]: ${m.caption}`);
          }
        }
      }
      else if (m.type === 'audio' || m.type === 'voice') {
        counts.audio++;
        binaryMedia.push(m);
        if (m.caption) {
          if (m.isFollowUp) {
            followUpTexts.push(`[Additional audio caption]: ${m.caption}`);
          } else {
            captions.push(`[Audio caption]: ${m.caption}`);
          }
        }
      }
      else if (m.type === 'video') {
        counts.video++;
        binaryMedia.push(m);
        if (m.caption) {
          if (m.isFollowUp) {
            followUpTexts.push(`[Additional video caption]: ${m.caption}`);
          } else {
            captions.push(`[Video caption]: ${m.caption}`);
          }
        }
      }
      else if (m.type === 'text') {
        counts.texts++;
        if (m.isFollowUp) {
          followUpTexts.push(`[User follow-up from ${m.sender}]: ${m.content}`);
        } else {
          textContents.push(`[Text note from ${m.sender}]: ${m.content}`);
        }
      }
    });

    if (isFollowUp) {
      log('🤖', `Processing follow-up for ...${shortId}: ${counts.images} img, ${counts.pdfs} PDF, ${counts.audio} audio, ${counts.video} video, ${counts.texts} text`);
    } else {
      log('🤖', `Processing for ...${shortId}: ${counts.images} img, ${counts.pdfs} PDF, ${counts.audio} audio, ${counts.video} video, ${counts.texts} text`);
    }

    const contentParts = [];
    const includeFileLabels = binaryMedia.length > 1;
    for (let bIdx = 0; bIdx < binaryMedia.length; bIdx++) {
      const media = binaryMedia[bIdx];
      if (includeFileLabels) {
        contentParts.push(`[File #${bIdx + 1}]`);
      }
      if (media.type === 'image') {
        if (!media._optimized) {
          const opt = await optimizeImageForAi(media.data, media.mimeType);
          media.data = opt.data;
          media.mimeType = opt.mimeType;
          media._optimized = true;
        }
        contentParts.push({
          inlineData: {
            data: media.data,
            mimeType: media.mimeType
          }
        });
      } else {
        contentParts.push({
          inlineData: {
            data: media.data,
            mimeType: media.mimeType
          }
        });
      }
    }

    let promptParts = [];
    if (counts.images > 0) promptParts.push(`${counts.images} image(s)`);
    if (counts.pdfs > 0) promptParts.push(`${counts.pdfs} PDF document(s)`);
    if (counts.audio > 0) promptParts.push(`${counts.audio} audio/voice recording(s)`);
    if (counts.video > 0) promptParts.push(`${counts.video} video file(s)`);

    const allOriginalText = [...captions, ...textContents];
    let promptText = '';

    if (isFollowUp && previousResponse) {
      const isUserQuestion = userTextInput ? isQuestion(userTextInput) : false;

      if (isUserQuestion) {
        promptText = `The user is replying to a previously generated Clinical Profile with a QUESTION or request for clarification.

=== PREVIOUS CLINICAL PROFILE ===
${previousResponse}
=== END PREVIOUS CLINICAL PROFILE ===

=== ORIGINAL MEDICAL CONTENT CONTEXT ===
${allOriginalText.length > 0 ? allOriginalText.join('\n\n') : '(Original medical files are attached for reference)'}
=== END ORIGINAL CONTEXT ===

=== USER'S QUESTION/REQUEST ===
${followUpTexts.join('\n\n')}
- Be informative and thorough
- If they ask about specific findings, explain what those findings typically mean
- Remind them this is AI analysis for informational purposes only and not a substitute for professional medical advice

DO NOT regenerate the Clinical Profile unless specifically asked. Just answer their question.`;
      } else {
        promptText = `The user is replying to a previously generated Clinical Profile with ADDITIONAL CONTEXT, CORRECTIONS, or NEW INFORMATION.

=== PREVIOUS CLINICAL PROFILE ===
${previousResponse}
=== END PREVIOUS CLINICAL PROFILE ===

=== ORIGINAL CONTEXT ===
${allOriginalText.length > 0 ? allOriginalText.join('\n\n') : '(Original files are attached below)'}
=== END ORIGINAL CONTEXT ===

=== NEW ADDITIONAL INFORMATION FROM USER ===
${followUpTexts.join('\n\n')}
=== END NEW INFORMATION ===

Please analyze ALL the content (original files + original text + NEW additional information) and generate an UPDATED Clinical Profile that incorporates the new information. Follow the standard Clinical Profile format:
- Single paragraph starting with "Clinical Profile:"
- Wrapped in single asterisks
- Chronological order for dated scans
- Exclude patient name, age, gender
- Include the <<JSON>> block after the profile`;
      }

    } else if (binaryMedia.length > 0 && allOriginalText.length > 0) {
      promptText = `Analyze these ${promptParts.join(', ')} along with the following additional text notes/context, and generate the Clinical Profile.

=== ADDITIONAL TEXT NOTES ===
${allOriginalText.join('\n\n')}
=== END OF TEXT NOTES ===

For audio files, transcribe the content first, then extract medical information.
For video files (or video frames provided as images), analyze visual content and extract text.`;
    }
    else if (binaryMedia.length > 0) {
      promptText = `Analyze these ${promptParts.join(', ')} containing medical information and generate the Clinical Profile. For audio files, transcribe the content first. For video files (or video frames provided as images), analyze visual content and extract text.`;
    }
else if (allOriginalText.length > 0) {
      promptText = `Analyze the following text notes containing medical information and generate the Clinical Profile.

=== TEXT NOTES ===
${allOriginalText.join('\n\n')}
=== END OF TEXT NOTES ===`;
    }

    // ======================================================================
    // 🟢 ADDED: DYNAMIC DATE ANCHOR TO PREVENT YEAR HALLUCINATIONS
    // ======================================================================
    const currentDate = new Date().toLocaleDateString('en-GB', { 
      day: 'numeric', month: 'long', year: 'numeric' 
    });
    
    promptText += `\n\n⚠️ CRITICAL INSTRUCTION REGARDING DATES: 
Today's current date is ${currentDate}. Please pay extremely close attention to the dates printed or handwritten on the medical reports. You MUST extract and transcribe the year EXACTLY as it appears in the images/documents. Do NOT let your training biases replace the current year with past years.`;
    // ======================================================================

    let requestContent;
    if (binaryMedia.length > 0) {
      requestContent = [promptText, ...contentParts];
    } else {
      requestContent = [promptText];
    }

    // 📥 Compute deterministic Input Media Summary (Zero AI Hallucination)
    const mediaSummary = formatInputMediaSummary(counts);

    // 🔗 STORE SOURCE MEDIA FOR VIEWER
    const viewerId = storeMediaForViewer(mediaFiles);
    const viewerUrl = viewerId ? `${getViewerBaseUrl()}/view/${viewerId}` : null;

    // --- STEP 1: Generate Primary Clinical Profile ---
    log('🔄', `Generating Primary Response (Secondary Mode: ${isSecondaryMode})...`);
    const rawPrimaryResponse = await generateGeminiContent(requestContent, CONFIG.SYSTEM_INSTRUCTION);

    // Parse JSON from response
    const jsonData = parseJsonFromResponse(rawPrimaryResponse);
    const rawPrimaryBody = stripJsonFromResponse(rawPrimaryResponse);
    if (!rawPrimaryBody || rawPrimaryBody.trim() === '') {
      throw new Error('Received empty response from AI');
    }

    const rawProfileForViewer = rawPrimaryBody.replace(/\n*_\{model used:[^}]+\}_/gi, '').trim();
    const primaryResponseText = stripInlineCitations(rawPrimaryBody);

    if (viewerId && mediaViewerStore.has(viewerId)) {
      const viewerEntry = mediaViewerStore.get(viewerId);
      viewerEntry.profileText = rawProfileForViewer;
      viewerEntry.brief = String(jsonData?.brief || '').trim();
      viewerEntry.study = jsonData?.study || '';
      const illegibleList = normalizeIllegibleFields(jsonData?.illegible_fields);
      viewerEntry.alerts = illegibleList.map(item => `⚠️ Verify unclear source/handwriting: ${item}`);
      void saveViewerEntryToMongo(viewerId, viewerEntry);
    }

    if (isSecondaryMode && !isFollowUp) {
      // Build mentions array for this message
      const step1Mentions = getValidMentions(senderId);
      let step1SenderText = '';
      if (targetChatId) {
        const senderContact = formatSenderContact(senderId, senderName);
        step1SenderText = senderContact.text;
        if (senderContact.mentionId && !step1Mentions.includes(senderContact.mentionId)) {
          step1Mentions.push(senderContact.mentionId);
        }
      }
      const step1Text = buildWhatsappClinicalMessage({
        headerPrefix: '📝 *Clinical Profile (Step 1):*\n\n',
        cleanPrimaryText: primaryResponseText,
        jsonData,
        viewerUrl,
        mediaSummary,
        senderContactText: step1SenderText,
        includeFooter: destinationChatId.endsWith('@g.us')
      });

      await safeSendMessage(sock, destinationChatId, {
        text: step1Text,
        mentions: step1Mentions.length ? step1Mentions : undefined
      });
      log('📤', `Sent Primary (Step 1) to ...${shortId}`);

      // --- STEP 2: Generate Secondary Analysis ---
      log('🔄', `Generating Secondary Analysis...`);

      const secondaryPrompt = `${SECONDARY_TRIGGER_PROMPT}

=== CLINICAL PROFILE ===
${primaryResponseText}
=== END PROFILE ===`;

      const secondaryRequestContent = [secondaryPrompt];
      const secondaryResponseText = await generateGeminiContent(secondaryRequestContent, SECONDARY_SYSTEM_INSTRUCTION);

      // Build mentions array for secondary message
      const step2Mentions = getValidMentions(senderId);
      let finalSecondaryText = `🧠 *Secondary Analysis (Step 2):*\n\n${secondaryResponseText}`;
      if (viewerUrl && destinationChatId.endsWith('@g.us')) {
        finalSecondaryText += formatInteractiveViewerBlock(viewerUrl);
      }
      finalSecondaryText += `\n\n${mediaSummary}`;
      if (targetChatId) {
        const senderContact = formatSenderContact(senderId, senderName);
        finalSecondaryText += senderContact.text;
        if (senderContact.mentionId && !step2Mentions.includes(senderContact.mentionId)) {
          step2Mentions.push(senderContact.mentionId);
        }
      }
      // Add footer to all chats
finalSecondaryText += GROUP_REPLY_FOOTER;

      processedCount++;

      console.log('\n' + '═'.repeat(60));
      console.log(`👤 User: ${senderName} (...${shortId})`);
      console.log(`📊 CHAINED ANALYSIS COMPLETE`);
      console.log(`⏰ ${new Date().toLocaleString()}`);
      console.log('═'.repeat(60));
      console.log(finalSecondaryText);
      console.log('═'.repeat(60) + '\n');

      const sentMessage = await safeSendMessage(sock, destinationChatId, {
        text: finalSecondaryText,
        mentions: step2Mentions.length ? step2Mentions : undefined
      });

      if (sentMessage?.key?.id) {
        const messageId = sentMessage.key.id;
        trackBotMessage(destinationChatId, messageId);
        storeContext(destinationChatId, messageId, mediaFiles, secondaryResponseText, senderId);
        log('💾', `Secondary Context stored for ...${shortId}`);
      }
      log('📤', `Sent Secondary (Step 2) to target!`);

      return;
    }


    // --- NORMAL PRIMARY MODE or FOLLOW-UP HANDLING ---

    if (!primaryResponseText || primaryResponseText.trim() === '') {
      throw new Error('Received empty response from AI');
    }

    log('✅', `Done for ...${shortId}!`);
    processedCount++;

    console.log('\n' + '═'.repeat(60));
    console.log(`👤 User: ${senderName} (...${shortId})`);
    if (isFollowUp) console.log(`🔄 FOLLOW-UP RESPONSE`);
    console.log(`📊 ${counts.images} img, ${counts.pdfs} PDF, ${counts.audio} audio, ${counts.video} video, ${counts.texts} text`);
    console.log(`⏰ ${new Date().toLocaleString()}`);
    console.log('═'.repeat(60));
    console.log(primaryResponseText);
    if (jsonData) console.log(`JSON: ${JSON.stringify(jsonData)}`);
    console.log('═'.repeat(60) + '\n');

    // 🚫 Typing indicators removed: Baileys sendPresenceUpdate causes infinite hangs 
    // and crashes if the network is unstable or socket is reconnecting.

    const boundedPrimaryText = primaryResponseText.length <= 60000
      ? primaryResponseText
      : primaryResponseText.substring(0, 60000) + '\n\n_(truncated)_';

    const captionHeader = (targetChatId && allOriginalText.length > 0)
      ? allOriginalText.map(t => t.replace(/^\[.*?\]:\s*/, '')).join('\n')
      : '';

    const finalMentions = getValidMentions(senderId);
    let senderContactText = '';
    if (targetChatId) {
      const senderContact = formatSenderContact(senderId, senderName);
      senderContactText = senderContact.text;
      if (senderContact.mentionId && !finalMentions.includes(senderContact.mentionId)) {
        finalMentions.push(senderContact.mentionId);
      }
    }

    const isGroupDestination = destinationChatId.endsWith('@g.us');
    const finalResponseText = buildWhatsappClinicalMessage({
      captionHeader,
      cleanPrimaryText: boundedPrimaryText,
      jsonData,
      viewerUrl: isGroupDestination ? viewerUrl : null,
      mediaSummary,
      senderContactText,
      includeFooter: isGroupDestination
    });

    const sentMessage = await safeSendMessage(getActiveSock(sockParam), destinationChatId, {
      text: finalResponseText,
      mentions: finalMentions.length ? finalMentions : undefined
    });

    if (sentMessage?.key?.id) {
      const messageId = sentMessage.key.id;
      trackBotMessage(destinationChatId, messageId);
      storeContext(destinationChatId, messageId, mediaFiles, primaryResponseText, senderId);
      log('💾', `Context stored for ...${shortId}`);
    }

    log('📤', `Sent to target/chat!`);

    await markUserBufferCompleted(chatId, senderId);

  } catch (error) {
    log('❌', `Error for ...${shortId}: ${error.message}`);
    console.error(error);

    if (retryAttempt === 0) {
      log('⏳', `Generation/Send failed. Scheduling retry in 5 mins for ...${shortId}`);

      try {
        await safeSendMessage(getActiveSock(sockParam), destinationChatId, {
          text: `⚠️ *High Traffic / Network Alert*\n\nThe AI model is currently overloaded/unstable. I have queued your request and will *automatically retry in 5 minutes*.\n\nPlease do not resend the files.`,
          mentions: getValidMentions(senderId).length ? getValidMentions(senderId) : undefined
        });
      } catch (alertErr) {
        log('⚠️', `Could not send High Traffic alert (socket offline): ${alertErr.message}`);
      }

      setTimeout(() => {
        log('🔄', `Executing 5-minute retry for ...${shortId}`);
        processMedia(null, chatId, mediaFiles, isFollowUp, previousResponse, senderId, senderName, userTextInput, targetFps, isSecondaryMode, targetChatId, 1);
      }, 300000);

      return;
    }

    await markUserBufferFailed(chatId, senderId);

    try {
      await safeSendMessage(getActiveSock(sockParam), destinationChatId, {
        text: `❌ @${senderId.split('@')[0]}, error processing your request:\n_${error.message}_\n\nPlease try again later.`,
        mentions: getValidMentions(senderId).length ? getValidMentions(senderId) : undefined
      });
    } catch (finalErr) {
      log('⚠️', `Could not send final error message (socket offline): ${finalErr.message}`);
    }
  } finally {
    activeProcessingUsers.delete(userLockKey);
  }
}





console.log('\n╔══════════════════════════════════════════════════════════╗');
console.log('║         WhatsApp Clinical Profile Bot v3.5              ║');
console.log('║                                                        ║');
console.log('║  📷 Images 📄 PDFs 🎤 Voice 🎵 Audio 🎬 Video 💬 Text ║');
console.log('║                                                        ║');
console.log('║  🌍 UNIVERSAL MODE: Works in any chat (Group or Private)║');
console.log('║  🔄 AUTO-GROUPS: Monitors Source/Target -> Sends to Target (60s)║');
console.log('║  🔀 SMART BATCHING: Splits distinct patients automatically║');
console.log('║  🎥 SMART VIDEO: Oversamples & Picks Sharpest Frames   ║');
console.log('║      Use: . (3fps), .2 (2fps), .1 (1fps)               ║');
console.log('║  🧠 SECONDARY ANALYSIS: Use .. (double dot) for Chain  ║');
console.log('║  📥 INPUT SUMMARY: Code-verified media count in report ║');
console.log('║  🗜️ EGRESS SAVER: In-memory image compression active   ║');
console.log('║  🔧 AUTO-HEAL: Signal session key auto-repair + 428 fix║');
console.log('║  🆔 DEDUPLICATION: Prevents duplicate message processing║');
console.log('║  📋 JSON SUMMARY: Age/Sex/Study/Brief in every response║');
console.log('║  👤 SENDER CONTACT: @mention tag for source sender     ║');
console.log('║  🔄 EMPTY MSG RETRY: Auto-retry empty source group msgs║');
console.log('║                                                        ║');
console.log('║  ✨ Per-User Buffers - Each user processed separately  ║');
console.log('║  ↩️ Reply to ask questions OR add context               ║');
console.log('║  🗄 MongoDB Persistent Sessions                        ║');
console.log('║  🔑 Multi-Key Rotation (2hrs) + Failover Active        ║');
console.log('╚══════════════════════════════════════════════════════════╝\n');

log('🏁', 'Starting...');

if (CONFIG.API_KEYS.length === 0) {
  log('❌', 'No API Keys found! Set GEMINI_API_KEYS environment variable.');
} else {
  log('🔑', `Loaded ${CONFIG.API_KEYS.length} Gemini API Key(s)`);
}

function setMockSock(mock) {
  sock = mock;
}

function setDownloadMediaMessageMock(mockFn) {
  downloadMediaMessage = mockFn;
}

function getPairingCode() {
  return pairingCode;
}

function setPairingCode(code) {
  pairingCode = code;
}

function getSock() {
  return sock;
}

async function requestPairingCodeForNumber(phoneNumber) {
  const targetSock = sock;
  if (!targetSock) throw new Error('WhatsApp socket not initialized');
  const targetNumber = String(phoneNumber || CONFIG.PAIRING_NUMBER || process.env.PAIRING_NUMBER || '').replace(/[^0-9]/g, '');
  if (!targetNumber) throw new Error('Invalid phone number for pairing code');
  if (typeof targetSock.requestPairingCode === 'function') {
    pairingCode = await targetSock.requestPairingCode(targetNumber);
    botStatus = `Pairing Code: ${pairingCode}`;
    log('🔢', `WhatsApp Pairing Code: ${pairingCode}`);
    return pairingCode;
  }
  throw new Error('requestPairingCode is not supported on socket');
}

export {
  CONFIG,
  mediaViewerStore,
  storeMediaForViewer,
  getBaseUrl,
  unwrapMessage,
  pendingEmptyMessages,
  scheduleEmptyMessageRetry,
  pendingMediaSchema,
  getPendingMediaModel,
  addToUserBuffer,
  clearUserBuffer,
  getUserBufferCount,
  markUserBufferCompleted,
  markUserBufferFailed,
  runStartupRecovery,
  downloadMediaWithRetry,
  extractFramesFromVideo,
  formatInputMediaSummary,
  optimizeImageForAi,
  processMedia,
  connectMongoDB,
  activeProcessingUsers,
  setMockSock,
  setDownloadMediaMessageMock,
  setGenerateGeminiContentMock,
  requestPairingCodeForNumber,
  getPairingCode,
  setPairingCode,
  getSock,
  app,
  server,
  startBot,
  generateGeminiContent,
  parseJsonFromResponse,
  stripJsonFromResponse,
  formatJsonBlock,
  formatVerificationBlock,
  formatInteractiveViewerBlock,
  buildWhatsappClinicalMessage,
  isMessageAlreadyProcessed,
  processedMessageIds,
  groupMediaSmartly,
  nukeSessionKeysFromMongo,
  useMongoDBAuthState,
  safeSendMessage,
  isOurBotMessage,
  isSelfChat,
  isAllowedGeminiModel,
  REQUESTED_DEFAULT_MODEL_HIERARCHY,
  isProductionEnv,
  STARTUP_GRACE_PERIOD_S,
  classifyDisconnectAction,
  resolveWhatsAppWebVersion,
  saveLastKnownWaVersion,
  loadLastKnownWaVersion,
  SAFE_FALLBACK_WA_VERSION,
  classifyGeminiError,
  modelKeyCooldowns,
  setGenerateContentAttemptOverride,
  runWithTimeout,
  MAX_MEDIA_VIEWER_ENTRIES,
  MAX_VIEWER_RAM_BYTES,
  MAX_MONGO_VIEWER_BYTES,
  getViewerEntry,
  saveViewerEntryToMongo,
  chatContexts,
  storeContext,
  DEFAULT_ALLOWED_RENDER_SERVICE_IDS,
  getCurrentRenderServiceId,
  isAuthorizedRenderInstance,
  GROUP_REPLY_FOOTER,
  getViewerBaseUrl,
  extractSentenceMediaRefs,
  stripInlineCitations,
  normalizeIllegibleFields
};

if (process.env.NODE_ENV !== 'test' && process.argv[1] && (process.argv[1].endsWith('index.js') || process.argv[1].endsWith('index'))) {
  const shutdownGracefully = async (signal) => {
    if (isShuttingDown) return;
    isShuttingDown = true;
    isConnected = false;
    log('🛑', `Received ${signal}. Closing WhatsApp socket cleanly before exit...`);
    if (botReconnectTimeout) { clearTimeout(botReconnectTimeout); botReconnectTimeout = null; }
    if (bufferWatchdogInterval) { clearInterval(bufferWatchdogInterval); bufferWatchdogInterval = null; }
    if (connectionStabilizedTimer) { clearTimeout(connectionStabilizedTimer); connectionStabilizedTimer = null; }
    try { await authState?.flushNow?.(); } catch (_) {}
    try { await releaseInstanceLease(); } catch (_) {}
    try { sock?.ev?.removeAllListeners(); } catch (_) {}
    try { sock?.end?.(new Error(`Shutdown: ${signal}`)); } catch (_) {}
    try { server?.close?.(); } catch (_) {}
    setTimeout(() => process.exit(0), 500).unref?.();
  };
  process.on('SIGTERM', () => shutdownGracefully('SIGTERM'));
  process.on('SIGINT', () => shutdownGracefully('SIGINT'));

  (async () => {
    try {
      if (!isAuthorizedRenderInstance()) {
        const currentId = getCurrentRenderServiceId();
        botStatus = `Disabled (Unauthorized Render Service: ${currentId})`;
        log('🛑', `[FleetGuard] Unmanaged Render service (${currentId}) parked idle with HTTP-only health listener (no DB/WhatsApp/Gemini activity).`);
        return;
      }
      await connectMongoDB();
      await startBot();
    } catch (error) {
      log('💥', `Startup error: ${error.message}`);
      console.error(error);
      process.exit(1);
    }
  })();
}
