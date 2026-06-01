/**
 * Stress Detection System — Webcam & Analysis Frontend
 * detect.js  (Final version)
 *
 * Modifications:
 *  1. Only ONE dominant emotion shown (no probability chart)
 *  2. High stress → Flashing red banner across top of screen
 *  3. Suggestions include clickable YouTube video links
 */

// ── Emotion → Emoji ──────────────────────────────────────────────────────────
const EMOTION_EMOJI = {
  Angry:    '😡',
  Disgust:  '🤢',
  Fear:     '😨',
  Happy:    '😊',
  Sad:      '😢',
  Surprise: '😲',
  Neutral:  '😐',
};

// ── YouTube Video Links per Stress Level ─────────────────────────────────────
const VIDEO_LINKS = {
  High: [
    { title: '5-Min Deep Breathing Exercise',  url: 'https://www.youtube.com/watch?v=nmFUDkj1Aq0' },
    { title: 'Guided Meditation for Stress',   url: 'https://www.youtube.com/watch?v=z6X5oEIg6Ak' },
    { title: 'Quick Relaxation Techniques',    url: 'https://www.youtube.com/watch?v=MIr3RsUWrdo' },
  ],
  Medium: [
    { title: 'Short Break Stretching Routine', url: 'https://www.youtube.com/watch?v=tAUf7aajBWE' },
    { title: 'Light Activity to Refresh Mind', url: 'https://www.youtube.com/watch?v=4pKly2JojMw' },
    { title: 'Mindfulness in 5 Minutes',       url: 'https://www.youtube.com/watch?v=ssss7V1_eyA' },
  ],
  Low: [
    { title: 'Maintain Positive Energy',       url: 'https://www.youtube.com/watch?v=ZToicYcHIOU' },
    { title: 'Healthy Habits for Happy Life',  url: 'https://www.youtube.com/watch?v=hnpQrMqDoAE' },
    { title: 'Morning Positivity Routine',     url: 'https://www.youtube.com/watch?v=U9cGdRNMdQQ' },
  ],
};

// ── DOM References ───────────────────────────────────────────────────────────
const video              = document.getElementById('webcam');
const canvas             = document.getElementById('canvas');
const btnCapture         = document.getElementById('btn-capture');
const btnRetake          = document.getElementById('btn-retake');
const statusMsg          = document.getElementById('status-msg');
const camPlaceholder     = document.getElementById('cam-placeholder');
const resultsContent     = document.getElementById('results-content');
const resultsPlaceholder = document.getElementById('results-placeholder');

const elEmotion     = document.getElementById('result-emotion');
const elConfidence  = document.getElementById('result-confidence');
const elEmoji       = document.getElementById('emotion-emoji');
const elStressBadge = document.getElementById('stress-badge');
const elStressBar   = document.getElementById('stress-bar');
const elStressPct   = document.getElementById('stress-pct-label');
const elSuggestion  = document.getElementById('result-suggestion');
const elAnnotImg    = document.getElementById('annotated-img');
const elProbsChart  = document.getElementById('probs-chart');

// Banner
const stressBanner    = document.getElementById('stress-banner');
const btnBannerClose  = document.getElementById('btn-banner-close');

// ── Start Webcam ─────────────────────────────────────────────────────────────
async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
    });
    video.srcObject = stream;
    video.style.display  = 'block';
    camPlaceholder.style.display = 'none';
    btnCapture.disabled  = false;
    setStatus('Camera ready. Position your face and click Capture & Analyze.', 'info');
  } catch (err) {
    setStatus(`Camera error: ${err.message}. Please allow camera access.`, 'error');
  }
}

// ── Capture & Send ───────────────────────────────────────────────────────────
async function captureAndAnalyze() {
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0);

  const imageDataURL = canvas.toDataURL('image/jpeg', 0.9);
  btnCapture.disabled = true;
  setStatus('Analyzing your facial expression...', 'info');

  try {
    const response = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageDataURL }),
    });
    const data = await response.json();

    if (data.error) {
      setStatus(data.error, 'error');
      btnCapture.disabled = false;
      return;
    }

    if (data.success) {
      displayResults(data.result);
      showRetakeOption();
      setStatus('Analysis complete!', 'success');

      // ── MODIFICATION 2: Flashing red banner for High stress ───────────────
      if (data.result.stress_level === 'High') {
        showStressBanner();
      } else {
        hideBanner();
      }
    }
  } catch (err) {
    setStatus(`Network error: ${err.message}`, 'error');
    btnCapture.disabled = false;
  }
}

// ── Display Results ──────────────────────────────────────────────────────────
function displayResults(r) {
  // MODIFICATION 1: Only ONE emotion displayed
  elEmoji.textContent      = EMOTION_EMOJI[r.emotion] || '😐';
  elEmotion.textContent    = r.emotion;
  elConfidence.textContent = `Confidence: ${r.confidence}%`;

  // Stress level
  elStressBadge.textContent = r.stress_level;
  elStressBadge.className   = `stress-badge ${r.stress_level}`;
  elStressBar.className     = `stress-bar ${r.stress_level}`;
  setTimeout(() => { elStressBar.style.width = r.stress_pct + '%'; }, 100);
  elStressPct.textContent   = r.stress_pct + '%';

  // Suggestion
  elSuggestion.textContent = r.suggestion;

  // MODIFICATION 3: YouTube video links
  buildVideoLinks(r.stress_level);

  // Annotated image
  elAnnotImg.src = 'data:image/jpeg;base64,' + r.annotated_img;

  resultsPlaceholder.style.display = 'none';
  resultsContent.style.display     = 'block';
}

// ── Build YouTube Video Links ─────────────────────────────────────────────────
function buildVideoLinks(stressLevel) {
  const container = document.getElementById('video-links-container');
  if (!container) return;
  const videos = VIDEO_LINKS[stressLevel] || [];
  container.innerHTML = '';
  container.className = 'video-links-container ' + stressLevel.toLowerCase();

  videos.forEach(v => {
    const a = document.createElement('a');
    a.href      = v.url;
    a.target    = '_blank';
    a.rel       = 'noopener noreferrer';
    a.className = 'video-link-btn';
    a.innerHTML = `<span class="play-icon">▶</span> ${v.title}`;
    container.appendChild(a);
  });
}

// ── MODIFICATION 2: Flashing Red Banner ──────────────────────────────────────
function showStressBanner() {
  stressBanner.classList.remove('hidden');
  stressBanner.classList.add('flashing');
  playAlertSound();

  // Auto-hide after 10 seconds
  clearTimeout(window._bannerTimer);
  window._bannerTimer = setTimeout(hideBanner, 10000);
}

function hideBanner() {
  stressBanner.classList.add('hidden');
  stressBanner.classList.remove('flashing');
}

function playAlertSound() {
  try {
    const ctx  = new (window.AudioContext || window.webkitAudioContext)();
    const play = (freq, start, dur) => {
      const osc  = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.frequency.value = freq;
      osc.type = 'square';
      gain.gain.setValueAtTime(0.3, ctx.currentTime + start);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + dur);
      osc.start(ctx.currentTime + start);
      osc.stop(ctx.currentTime + start + dur);
    };
    play(880, 0,   0.15);
    play(880, 0.2, 0.15);
    play(660, 0.4, 0.25);
  } catch (_) {}
}

// ── Retake ───────────────────────────────────────────────────────────────────
function showRetakeOption() {
  btnCapture.style.display = 'none';
  btnRetake.style.display  = 'inline-flex';
}

function retake() {
  btnRetake.style.display  = 'none';
  btnCapture.style.display = 'inline-flex';
  btnCapture.disabled      = false;
  resultsContent.style.display     = 'none';
  resultsPlaceholder.style.display = 'flex';
  hideBanner();
  setStatus('Camera ready. Capture when ready.', 'info');
}

function setStatus(msg, type = '') {
  statusMsg.textContent = msg;
  statusMsg.className   = `status-msg ${type}`;
}

// ── Events ───────────────────────────────────────────────────────────────────
btnCapture.addEventListener('click', captureAndAnalyze);
btnRetake.addEventListener('click',  retake);
if (btnBannerClose) btnBannerClose.addEventListener('click', hideBanner);

startWebcam();