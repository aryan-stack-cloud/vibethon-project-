import {
    RunAnywhere,
    SDKEnvironment,
    ModelManager,
    ModelCategory,
    LLMFramework,
    EventBus
} from '@runanywhere/web'

import { LlamaCPP, TextGeneration } from '@runanywhere/web-llamacpp'
import { ONNX, STT, STTModelType, SherpaONNXBridge } from '@runanywhere/web-onnx'

// UI Elements
const recordBtn = document.getElementById('recordBtn');
const statusIndicator = document.getElementById('statusIndicator');
const transcriptOutput = document.getElementById('transcriptOutput');
const summaryOutput = document.getElementById('summaryOutput');

// State
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let sdkInitialized = false;

// AudioContext for resampling to 16kHz
let audioContext;

// LLM model definition (downloads from HuggingFace automatically)
const LLM_MODEL = {
    id: 'lfm2-350m-q4_k_m',
    name: 'LFM2 350M Q4_K_M',
    repo: 'LiquidAI/LFM2-350M-GGUF',
    files: ['LFM2-350M-Q4_K_M.gguf'],
    framework: LLMFramework.LlamaCpp,
    modality: ModelCategory.Language,
    memoryRequirement: 250_000_000,
};

// Paths of model files served by our Vite dev server (under /public/models)
const STT_MODEL_URLS = {
    encoder: '/models/whisper-tiny-encoder.onnx',
    decoder: '/models/whisper-tiny-decoder.onnx',
    tokens: '/models/whisper-tiny-tokens.txt',
};

// The paths sherpa-onnx will use inside its WASM virtual filesystem
const STT_WASM_FS_PATHS = {
    encoder: '/whisper-tiny-encoder.onnx',
    decoder: '/whisper-tiny-decoder.onnx',
    tokens: '/whisper-tiny-tokens.txt',
};

// Initialize SDK — called once on first user click
async function initializeSDK() {
    if (sdkInitialized) return;

    statusIndicator.textContent = 'Status: Initializing RunAnywhere SDK...';

    // 1. Initialize the core SDK
    await RunAnywhere.initialize({
        environment: SDKEnvironment.Development,
        debug: true,
    });

    // 2. Register ONNX backend (loads sherpa-onnx WASM for STT)
    await ONNX.register();

    // 3. Register LlamaCpp backend (loads llama.cpp WASM for LLM)
    await LlamaCPP.register();

    // 4. Register model catalog for the LLM
    RunAnywhere.registerModels([LLM_MODEL]);

    // Track LLM download progress
    EventBus.shared.on('model.downloadProgress', (evt) => {
        statusIndicator.textContent = `Status: Downloading ${evt.modelId}: ${((evt.progress ?? 0) * 100).toFixed(0)}%`;
    });

    // 5. Download and load LLM (cached in OPFS between sessions)
    statusIndicator.textContent = 'Status: Downloading/Loading LLM model (first run only)...';
    await ModelManager.downloadModel(LLM_MODEL.id);
    await ModelManager.loadModel(LLM_MODEL.id);

    // 6. Stage the STT model files into sherpa-onnx's WASM virtual filesystem.
    //    We must call ensureLoaded() first to ensure the WASM module is ready.
    const bridge = SherpaONNXBridge.shared;
    await bridge.ensureLoaded(); // Make sure WASM FS is available before writing
    statusIndicator.textContent = 'Status: Loading STT models...';

    // Download each model file from our public server and write it into WASM FS
    await bridge.downloadAndWrite(STT_MODEL_URLS.encoder, STT_WASM_FS_PATHS.encoder, (loaded, total) => {
        if (total > 0) {
            statusIndicator.textContent = `Status: Loading STT encoder: ${((loaded / total) * 100).toFixed(0)}%`;
        }
    });
    await bridge.downloadAndWrite(STT_MODEL_URLS.decoder, STT_WASM_FS_PATHS.decoder, (loaded, total) => {
        if (total > 0) {
            statusIndicator.textContent = `Status: Loading STT decoder: ${((loaded / total) * 100).toFixed(0)}%`;
        }
    });
    await bridge.downloadAndWrite(STT_MODEL_URLS.tokens, STT_WASM_FS_PATHS.tokens);

    // 7. Now tell the STT engine to initialize the recognizer using the WASM FS paths
    await STT.loadModel({
        modelId: 'whisper-tiny',
        type: STTModelType.Whisper,
        modelFiles: {
            encoder: STT_WASM_FS_PATHS.encoder,
            decoder: STT_WASM_FS_PATHS.decoder,
            tokens: STT_WASM_FS_PATHS.tokens,
        },
        sampleRate: 16000,
        language: 'en',
    });

    sdkInitialized = true;
    statusIndicator.textContent = 'Status: Ready. Click to start recording.';
}

// Convert recorded audio blob to a 16kHz mono Float32Array for STT
async function processAudio(blob) {
    statusIndicator.textContent = 'Status: Processing audio...';
    if (!audioContext) {
        // Create at 16kHz so the browser resamples for us
        audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    }
    const arrayBuffer = await blob.arrayBuffer();
    const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
    // Use only the first channel (mono)
    return audioBuffer.getChannelData(0);
}

// Run the LLM to produce a summary and action items from the transcript
async function generateSummary(transcript) {
    statusIndicator.textContent = 'Status: Summarizing...';
    const prompt =
        `You are a helpful AI meeting assistant. Summarize the following transcript concisely and extract a bulleted list of action items. If a responsible person is mentioned for an item, include their name.\n\nTranscript:\n${transcript}\n\nSummary and Action Items:`;

    try {
        const { stream, result: resultPromise } = await TextGeneration.generateStream(prompt, {
            maxTokens: 500,
            temperature: 0.3,
        });

        summaryOutput.textContent = '';
        let accumulated = '';
        for await (const token of stream) {
            accumulated += token;
            summaryOutput.textContent = accumulated;
        }

        const result = await resultPromise;
        console.log(`Summary: ${result.tokensUsed} tokens @ ${result.tokensPerSecond.toFixed(1)} tok/s`);
        statusIndicator.textContent = 'Status: Done.';
    } catch (err) {
        console.error('LLM error:', err);
        summaryOutput.textContent = 'Error generating summary: ' + err.message;
        statusIndicator.textContent = 'Status: Summarization failed.';
    }
}

// Transcribe a Float32Array and trigger summarization
async function handleTranscription(float32Array) {
    statusIndicator.textContent = 'Status: Transcribing...';
    try {
        const result = await STT.transcribe(float32Array);
        const transcript = result.text;

        transcriptOutput.textContent = transcript || 'No audible speech detected.';

        if (transcript.trim().length > 0) {
            await generateSummary(transcript);
        } else {
            statusIndicator.textContent = 'Status: Ready.';
            summaryOutput.textContent = 'N/A';
        }
    } catch (err) {
        console.error('Transcription error:', err);
        transcriptOutput.textContent = 'Error during transcription: ' + err.message;
        statusIndicator.textContent = 'Status: Transcription failed.';
    }
}

// Button: start/stop recording
recordBtn.addEventListener('click', async () => {
    if (!isRecording) {
        try {
            // Initialize on first click (satisfies browser autoplay / permission policies)
            if (!sdkInitialized) {
                try {
                    await initializeSDK();
                } catch (initErr) {
                    console.error('SDK initialization failed:', initErr);
                    statusIndicator.textContent = 'Status: Failed to init SDK. Check console.';
                    return;
                }
            }

            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);
            audioChunks = [];

            mediaRecorder.ondataavailable = (e) => {
                if (e.data.size > 0) audioChunks.push(e.data);
            };

            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                // Release the microphone
                stream.getTracks().forEach((t) => t.stop());

                try {
                    const float32Array = await processAudio(audioBlob);
                    await handleTranscription(float32Array);
                } catch (err) {
                    console.error('Audio processing failed:', err);
                    statusIndicator.textContent = 'Status: Audio processing failed.';
                }
            };

            mediaRecorder.start();
            isRecording = true;
            recordBtn.textContent = 'Stop Recording';
            recordBtn.classList.replace('primary', 'danger');
            statusIndicator.textContent = 'Status: Recording...';

        } catch (err) {
            console.error('Microphone error:', err);
            statusIndicator.textContent = 'Status: Microphone access denied or not available.';
        }
    } else {
        // Stop recording
        mediaRecorder.stop();
        isRecording = false;
        recordBtn.textContent = 'Start Recording';
        recordBtn.classList.replace('danger', 'primary');
    }
});
