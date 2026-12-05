// Set environment to test mode before importing index.js
process.env.NODE_ENV = 'test';

import assert from 'assert';
import crypto from 'crypto';
import sharp from 'sharp';
import { formatInputMediaSummary, optimizeImageForAi, processMedia, setMockSock, setGenerateGeminiContentMock, mediaViewerStore } from '../index.js';

console.log('🧪 Starting Bandwidth Optimization & Media Summary Test Suite...\n');

let passed = 0;
let failed = 0;

function runTest(description, fn) {
  try {
    fn();
    console.log(`  ✅ PASS: ${description}`);
    passed++;
  } catch (err) {
    console.error(`  ❌ FAIL: ${description}`);
    console.error(`     Error: ${err.message}`);
    failed++;
  }
}

async function runAsyncTest(description, fn) {
  try {
    await fn();
    console.log(`  ✅ PASS: ${description}`);
    passed++;
  } catch (err) {
    console.error(`  ❌ FAIL: ${description}`);
    console.error(`     Error: ${err.message}`);
    failed++;
  }
}

// ----------------------------------------------------------------------
// 1. Deterministic Media Summary Formatting Tests
// ----------------------------------------------------------------------

runTest('Single Image formatting', () => {
  const result = formatInputMediaSummary({ images: 1, pdfs: 0, audio: 0, video: 0, texts: 0 });
  assert.strictEqual(result, '📥 *Input Media:* 1 Image');
});

runTest('Multiple Images formatting', () => {
  const result = formatInputMediaSummary({ images: 5, pdfs: 0, audio: 0, video: 0, texts: 0 });
  assert.strictEqual(result, '📥 *Input Media:* 5 Images');
});

runTest('Mixed Media (3 Images, 1 PDF, 2 Audio)', () => {
  const result = formatInputMediaSummary({ images: 3, pdfs: 1, audio: 2, video: 0, texts: 0 });
  assert.strictEqual(result, '📥 *Input Media:* 3 Images, 1 PDF, 2 Audio Notes');
});

runTest('All Media Types (2 Images, 2 PDFs, 1 Audio, 1 Video, 1 Text)', () => {
  const result = formatInputMediaSummary({ images: 2, pdfs: 2, audio: 1, video: 1, texts: 1 });
  assert.strictEqual(result, '📥 *Input Media:* 2 Images, 2 PDFs, 1 Audio Note, 1 Video, 1 Text Note');
});

runTest('Empty Media formatting', () => {
  const result = formatInputMediaSummary({ images: 0, pdfs: 0, audio: 0, video: 0, texts: 0 });
  assert.strictEqual(result, '📥 *Input Media:* None');
});

// ----------------------------------------------------------------------
// 2. Image Compression Functionality Tests
// ----------------------------------------------------------------------

await runAsyncTest('optimizeImageForAi skips small images (<250KB)', async () => {
  const smallBase64 = Buffer.from('small dummy data').toString('base64');
  const result = await optimizeImageForAi(smallBase64, 'image/jpeg');
  assert.strictEqual(result.data, smallBase64);
  assert.strictEqual(result.mimeType, 'image/jpeg');
});

await runAsyncTest('optimizeImageForAi skips non-image mime types', async () => {
  const dummyBase64 = Buffer.alloc(500000, 1).toString('base64');
  const result = await optimizeImageForAi(dummyBase64, 'application/pdf');
  assert.strictEqual(result.data, dummyBase64);
  assert.strictEqual(result.mimeType, 'application/pdf');
});

await runAsyncTest('optimizeImageForAi downscales & compresses large images (>=250KB)', async () => {
  const width = 2400;
  const height = 2400;
  const rawPixels = crypto.randomBytes(width * height * 3);
  const largePng = await sharp(rawPixels, { raw: { width, height, channels: 3 } }).png().toBuffer();
  assert.ok(largePng.length >= 250 * 1024, `Generated test PNG must be >= 250KB (got ${largePng.length})`);

  const result = await optimizeImageForAi(largePng.toString('base64'), 'image/png');
  const outBuf = Buffer.from(result.data, 'base64');
  const meta = await sharp(outBuf).metadata();

  assert.strictEqual(result.mimeType, 'image/jpeg', 'Optimized image must be converted to JPEG');
  assert.ok(outBuf.length < largePng.length, `Optimized size (${outBuf.length}) must be smaller than input (${largePng.length})`);
  assert.ok(meta.width <= 1280 && meta.height <= 1280, `Dimensions (${meta.width}x${meta.height}) must be <= 1280`);
});

// ----------------------------------------------------------------------
// 3. End-to-End processMedia output format test
// ----------------------------------------------------------------------

await runAsyncTest('processMedia includes deterministic media summary and source viewer link in group chats', async () => {
  const sentMessages = [];
  const mockSock = {
    sendMessage: async (jid, content) => {
      sentMessages.push({ jid, content });
      return { key: { id: 'test_msg_123' } };
    }
  };
  setMockSock(mockSock);

  setGenerateGeminiContentMock(async () => {
    return `*Clinical Profile: Test clinical profile summary [#1]. Previous MRI reviewed [#2].*\n\n<<JSON>>{"mrn":"12345","age":"45","sex":"M","study":"CT Brain","brief":"H/o headache [#1], r/o bleed [#2]","illegible_fields":["Date blurred [#2]"]}<<JSON>>`;
  });

  const testMedia = [
    { type: 'image', data: Buffer.from('img1').toString('base64'), mimeType: 'image/jpeg', caption: '' },
    { type: 'image', data: Buffer.from('img2').toString('base64'), mimeType: 'image/jpeg', caption: '' },
    { type: 'pdf', data: Buffer.from('pdf1').toString('base64'), mimeType: 'application/pdf', caption: '' }
  ];

  await processMedia(mockSock, '120363405051771143@g.us', testMedia, false, null, '919876543210@s.whatsapp.net', 'Test Doctor');

  assert.strictEqual(sentMessages.length, 1, 'Should have sent 1 message');
  const text = sentMessages[0].content.text;

  // Verify citations [#1] / [#2] are stripped from WhatsApp Clinical Profile & Brief (kept in Interactive Viewer only!)
  assert.strictEqual(text.includes('summary [#1]'), false, 'WhatsApp Clinical Profile must NOT contain [#N] citations');
  assert.strictEqual(text.includes('headache [#1]'), false, 'WhatsApp Brief must NOT contain [#N] citations');
  assert.ok(text.includes('*Clinical Profile: Test clinical profile summary. Previous MRI reviewed.*'), 'Clean uncited Clinical Profile must be preserved for copy-paste');

  // Verify exact order: Clinical Profile -> Quick Reference -> Interactive Viewer block -> Input Media -> Needs Verification -> Footer
  const idxProfile = text.indexOf('*Clinical Profile:');
  const idxQuickRef = text.indexOf('📋 *Quick Reference:*');
  const idxViewer = text.indexOf('/view/');
  const idxInputMedia = text.indexOf('📥 *Input Media:* 2 Images, 1 PDF');
  const idxVerify = text.indexOf('⚠️ *Needs Verification (Unclear Handwriting / Image Quality):*');
  assert.ok(idxProfile >= 0 && idxQuickRef > idxProfile, 'Quick Reference must appear just after Clinical Profile');
  assert.ok(idxViewer > idxQuickRef && idxInputMedia > idxViewer, 'Interactive Viewer block must follow Quick Reference and precede Input Media');
  assert.ok(idxVerify > idxInputMedia, 'Needs Verification must follow Input Media');

  // Verify Source Media interactive wording, Details -> Visit site tip, and raw citations kept inside viewer entry
  assert.ok(text.includes('For verifying the clinical profile manually'));
  assert.ok(text.includes('Source Media'));
  assert.ok(text.includes('Details') && text.includes('Visit site'));
  const storedEntry = [...mediaViewerStore.values()].pop();
  assert.ok(storedEntry?.profileText.includes('[#1]') && storedEntry?.brief.includes('[#2]'), 'Interactive Viewer must retain full [#N] citations');
  mediaViewerStore.clear();
});

console.log('\n--------------------------------------------------');
console.log(`Summary: ${passed} Passed, ${failed} Failed`);
console.log('--------------------------------------------------');

process.exit(failed > 0 ? 1 : 0);
