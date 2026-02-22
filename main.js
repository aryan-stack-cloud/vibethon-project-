/**
 * Offline Meeting Assistant — main.js
 *
 * Flow:
 *  1. RunAnywhere.initialize() → LlamaCPP.register() + ONNX.register()
 *  2. Register LLM model in catalog (auto-downloads from HuggingFace on first use)
 *  3. User picks mic + language, clicks Start → MediaRecorder captures audio
 *  4. Stop → blob → AudioContext resamples to 16 kHz mono Float32Array
 *  5. SherpaONNXBridge stages whisper-tiny model files into WASM FS (first run only)
 *  6. STT.transcribe() returns text
 *  7. TextGeneration.generateStream() streams summary + action items to UI
 */

import {
    RunAnywhere,
    SDKEnvironment,
    ModelManager,
    ModelCategory,
    LLMFramework,
    EventBus,
} from '@runanywhere/web'
import { LlamaCPP, TextGeneration } from '@runanywhere/web-llamacpp'
import { ONNX, STT, STTModelType, SherpaONNXBridge } from '@runanywhere/web-onnx'

// ── DOM refs ─────────────────────────────────────────────────────
const micSelect = document.getElementById('micSelect')
const langSelect = document.getElementById('langSelect')
const startBtn = document.getElementById('startBtn')
const stopBtn = document.getElementById('stopBtn')
const fileInput = document.getElementById('fileInput')
const processFileBtn = document.getElementById('processFileBtn')
const statusDot = document.getElementById('statusDot')
const statusText = document.getElementById('statusText')
const progressWrap = document.getElementById('progressWrap')
const progressBar = document.getElementById('progressBar')
const modelBadge = document.getElementById('modelStatus')
const transcriptBox = document.getElementById('transcriptOutput')
const summaryBox = document.getElementById('summaryOutput')

// ── State ─────────────────────────────────────────────────────────
let sdkReady = false
let sttReady = false
let llmReady = false
let mediaRecorder = null
let audioChunks = []
let audioCtx = null   // shared AudioContext (16 kHz)

// ── Language labels ───────────────────────────────────────────────
const LANG_NAMES = { en: 'English', es: 'Spanish', fr: 'French', de: 'German', zh: 'Chinese' }

// ── LLM Model catalog entry ───────────────────────────────────────
// Qwen2.5-0.5B-Instruct: small, fast, multilingual instruction model
const LLM_MODEL = {
    id: 'qwen2.5-0.5b-instruct',
    name: 'Qwen2.5 0.5B Instruct',
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf',
    framework: LLMFramework.LlamaCpp,
    modality: ModelCategory.Language,
    memoryRequirement: 400_000_000,
}

// ── STT model files (whisper-tiny, served from /public/models) ────
// Files were downloaded by download-models.js into public/models/
const STT_SERVER = {
    encoder: '/models/whisper-tiny-encoder.onnx',
    decoder: '/models/whisper-tiny-decoder.onnx',
    tokens: '/models/whisper-tiny-tokens.txt',
}
// These are paths inside the sherpa-onnx WASM virtual filesystem
const STT_WASM = {
    encoder: '/whisper-tiny-encoder.onnx',
    decoder: '/whisper-tiny-decoder.onnx',
    tokens: '/whisper-tiny-tokens.txt',
}

// ════════════════════════════════════════════════════════════════
// 1. STATUS HELPERS
// ════════════════════════════════════════════════════════════════
function setStatus(msg, type = '') {
    statusText.textContent = msg
    statusDot.className = `status-dot${type ? ' ' + type : ''}`
}
function showProgress(pct) {
    progressWrap.classList.remove('hidden')
    progressBar.style.width = `${Math.min(100, Math.round(pct))}%`
}
function hideProgress() {
    progressWrap.classList.add('hidden')
    progressBar.style.width = '0%'
}
function setOutput(box, text) {
    box.innerHTML = ''
    box.textContent = text
}

// ════════════════════════════════════════════════════════════════
// 2. SDK INITIALIZATION
// ════════════════════════════════════════════════════════════════
async function initSDK() {
    setStatus('Initializing SDK…', 'busy')
    modelBadge.textContent = 'Loading…'
    modelBadge.className = 'model-badge loading'

    try {
        // Step 1: Core SDK
        console.log('[init] RunAnywhere.initialize')
        await RunAnywhere.initialize({ environment: SDKEnvironment.Development, debug: false })

        // Step 2: Register ONNX backend (STT)
        console.log('[init] ONNX.register')
        setStatus('Loading ONNX (STT) backend…', 'busy')
        await ONNX.register()

        // Step 3: Register LlamaCPP backend (LLM)
        console.log('[init] LlamaCPP.register')
        setStatus('Loading LlamaCPP (LLM) backend…', 'busy')
        await LlamaCPP.register()
        console.log('[init] backends ready')

        // Step 4: Register LLM model in catalog
        RunAnywhere.registerModels([LLM_MODEL])

        // Step 5: Track download progress events
        EventBus.shared.on('model.downloadProgress', (evt) => {
            const pct = (evt.progress ?? 0) * 100
            setStatus(`Downloading LLM: ${pct.toFixed(0)}%`, 'busy')
            showProgress(pct)
        })

        // Step 6: Download (first run) then load LLM into WASM memory
        // On first run this downloads ~400MB; on subsequent loads it reads from OPFS cache.
        setStatus('Preparing LLM model (first run downloads ~400MB)…', 'busy')
        console.log('[init] ModelManager.downloadModel')
        await ModelManager.downloadModel(LLM_MODEL.id)
        hideProgress()

        setStatus('Loading LLM into memory…', 'busy')
        console.log('[init] ModelManager.loadModel')
        await ModelManager.loadModel(LLM_MODEL.id)
        llmReady = true
        console.log('[init] LLM loaded')

        sdkReady = true
        modelBadge.textContent = 'SDK Ready'
        modelBadge.className = 'model-badge ready'
        setStatus('Ready — select a microphone and click Start Recording', 'done')
        hideProgress()

        // Enable controls
        startBtn.disabled = false
        processFileBtn.disabled = false

        // Populate mic list
        await populateMicrophones()
        console.log('[init] complete')

    } catch (err) {
        console.error('[init] failed:', err)
        modelBadge.textContent = 'SDK Error'
        modelBadge.className = 'model-badge error'
        setStatus(`SDK init failed: ${err.message}`, 'error')
    }
}

// ════════════════════════════════════════════════════════════════
// 3. STT MODEL STAGING (loads files into WASM FS on first use)
// ════════════════════════════════════════════════════════════════
async function ensureSTT() {
    if (sttReady) return

    setStatus('Loading STT engine…', 'busy')
    const bridge = SherpaONNXBridge.shared
    await bridge.ensureLoaded()

    // Download model files from our Vite dev server → write into WASM FS
    const files = [
        { url: STT_SERVER.encoder, path: STT_WASM.encoder, label: 'encoder' },
        { url: STT_SERVER.decoder, path: STT_WASM.decoder, label: 'decoder' },
        { url: STT_SERVER.tokens, path: STT_WASM.tokens, label: 'tokens' },
    ]

    for (const f of files) {
        setStatus(`Loading STT ${f.label}…`, 'busy')
        await bridge.downloadAndWrite(f.url, f.path, (loaded, total) => {
            if (total > 0) showProgress((loaded / total) * 100)
        })
    }
    hideProgress()

    // Initialize the STT recognizer inside WASM
    setStatus('Initializing STT model…', 'busy')
    await STT.loadModel({
        modelId: 'whisper-tiny',
        type: STTModelType.Whisper,
        modelFiles: { encoder: STT_WASM.encoder, decoder: STT_WASM.decoder, tokens: STT_WASM.tokens },
        sampleRate: 16000,
        language: langSelect.value,
    })

    sttReady = true
    setStatus('STT ready', 'done')
}

// ════════════════════════════════════════════════════════════════
// 4. LLM: download + load on first use
// ════════════════════════════════════════════════════════════════
async function ensureLLM() {
    if (llmReady) return  // already loaded — skip

    const models = ModelManager.getModels()
    const m = models.find(x => x.id === LLM_MODEL.id)
    if (!m) throw new Error('LLM model not registered')

    // Download to OPFS (skipped automatically if already cached)
    setStatus('Preparing LLM model…', 'busy')
    console.log('[LLM] model status:', m.status)
    await ModelManager.downloadModel(LLM_MODEL.id)
    hideProgress()

    // Load into WASM memory
    setStatus('Loading LLM into memory…', 'busy')
    await ModelManager.loadModel(LLM_MODEL.id)
    llmReady = true
    console.log('[LLM] model loaded and cached in session')
}

// ════════════════════════════════════════════════════════════════
// 5. MICROPHONE ENUMERATION
// ════════════════════════════════════════════════════════════════
async function populateMicrophones() {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices()
        const mics = devices.filter(d => d.kind === 'audioinput')

        micSelect.innerHTML = '<option value="">– select device –</option>'
        mics.forEach((d, i) => {
            const opt = document.createElement('option')
            opt.value = d.deviceId
            opt.textContent = d.label || `Microphone ${i + 1}`
            micSelect.appendChild(opt)
        })
        if (mics.length > 0) micSelect.value = mics[0].deviceId
    } catch (err) {
        console.warn('Could not enumerate audio devices:', err)
    }
}

// ════════════════════════════════════════════════════════════════
// 6. AUDIO CONVERSION  (blob → 16 kHz mono Float32Array)
// ════════════════════════════════════════════════════════════════
async function blobToFloat32(blob) {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 })
    const arrayBuffer = await blob.arrayBuffer()
    const decoded = await audioCtx.decodeAudioData(arrayBuffer)
    return decoded.getChannelData(0) // first channel (mono)
}

// ════════════════════════════════════════════════════════════════
// 7. CORE PIPELINE: transcribe → summarize
// ════════════════════════════════════════════════════════════════
async function runPipeline(float32) {
    const lang = langSelect.value
    const langName = LANG_NAMES[lang] || 'English'

    // ── STT ──
    setStatus('Transcribing audio…', 'busy')
    setOutput(transcriptBox, '⏳ Transcribing…')
    setOutput(summaryBox, '')

    let transcript
    try {
        const result = await STT.transcribe(float32)
        transcript = result.text?.trim()
        setOutput(transcriptBox, transcript || '(no speech detected)')
    } catch (err) {
        console.error('STT error:', err)
        setOutput(transcriptBox, '⚠ Transcription failed: ' + err.message)
        setStatus('Transcription failed', 'error')
        return
    }

    if (!transcript) {
        setStatus('No speech detected', 'done')
        return
    }

    // ── LLM ──
    setStatus('Generating summary…', 'busy')
    setOutput(summaryBox, '⏳ Generating…')

    try {
        await ensureLLM()

        const prompt =
            `The following meeting transcript is in ${langName}.\n` +
            `Provide a concise summary and a bulleted list of action items (with responsible persons if mentioned).\n` +
            `Respond in ${langName}.\n\n` +
            `Transcript:\n${transcript}\n\n` +
            `Summary and Action Items:`

        const { stream, result: resultPromise } = await TextGeneration.generateStream(prompt, {
            maxTokens: 600,
            temperature: 0.3,
            systemPrompt: `You are a helpful and concise meeting assistant. Always respond in ${langName}.`,
        })

        let accumulated = ''
        summaryBox.textContent = ''
        for await (const token of stream) {
            accumulated += token
            summaryBox.textContent = accumulated
        }
        const metrics = await resultPromise
        console.log(`LLM: ${metrics.tokensPerSecond?.toFixed(1)} tok/s | ${metrics.latencyMs}ms`)
        setStatus('Done ✓', 'done')

    } catch (err) {
        console.error('LLM error:', err)
        setOutput(summaryBox, '⚠ Summary failed: ' + err.message)
        setStatus('Summarization failed', 'error')
    }
}

// ════════════════════════════════════════════════════════════════
// 8. RECORDING
// ════════════════════════════════════════════════════════════════
startBtn.addEventListener('click', async () => {
    if (!sdkReady) return

    // Request mic permission + enumerate labeled devices
    try {
        await navigator.mediaDevices.getUserMedia({ audio: true })
        await populateMicrophones()
    } catch {
        setStatus('Microphone access denied. Check browser permissions.', 'error')
        return
    }

    const deviceId = micSelect.value
    const constraints = { audio: deviceId ? { deviceId: { exact: deviceId } } : true }

    try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints)
        mediaRecorder = new MediaRecorder(stream)
        audioChunks = []

        mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data) }

        mediaRecorder.onstop = async () => {
            stream.getTracks().forEach(t => t.stop())
            const blob = new Blob(audioChunks, { type: 'audio/webm' })

            try {
                setStatus('Processing audio…', 'busy')
                await ensureSTT()
                const float32 = await blobToFloat32(blob)
                await runPipeline(float32)
            } catch (err) {
                console.error('Pipeline error:', err)
                setStatus('Processing failed: ' + err.message, 'error')
            }
        }

        mediaRecorder.start()
        startBtn.disabled = true
        stopBtn.disabled = false
        stopBtn.classList.add('recording')
        setStatus('Recording… click Stop when done', 'active')
        setOutput(transcriptBox, '')
        setOutput(summaryBox, '')
        transcriptBox.innerHTML = '<span class="placeholder">Recording in progress…</span>'
        summaryBox.innerHTML = '<span class="placeholder">Will generate after recording stops…</span>'

    } catch (err) {
        console.error('Recording start failed:', err)
        setStatus('Could not start recording: ' + err.message, 'error')
    }
})

stopBtn.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop()
    }
    stopBtn.disabled = true
    stopBtn.classList.remove('recording')
    startBtn.disabled = false
})

// ════════════════════════════════════════════════════════════════
// 9. FILE UPLOAD
// ════════════════════════════════════════════════════════════════
processFileBtn.addEventListener('click', async () => {
    const file = fileInput.files?.[0]
    if (!file) { setStatus('Please select an audio file first.', 'error'); return }

    try {
        setStatus('Reading file…', 'busy')
        await ensureSTT()
        const float32 = await blobToFloat32(file)
        await runPipeline(float32)
    } catch (err) {
        console.error('File processing error:', err)
        setStatus('File processing failed: ' + err.message, 'error')
    }
})

// Enable "Process File" button when a file is chosen
fileInput.addEventListener('change', () => {
    processFileBtn.disabled = !fileInput.files?.length || !sdkReady
})

// ════════════════════════════════════════════════════════════════
// 10. COPY BUTTONS
// ════════════════════════════════════════════════════════════════
document.querySelectorAll('.copy-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const targetId = btn.dataset.target
        const box = document.getElementById(targetId)
        const text = box?.textContent?.trim()
        if (!text) return
        navigator.clipboard.writeText(text).then(() => {
            btn.textContent = '✓'
            setTimeout(() => { btn.textContent = '⎘' }, 1500)
        })
    })
})

// ════════════════════════════════════════════════════════════════
// 11. BOOT
// ════════════════════════════════════════════════════════════════
initSDK()
