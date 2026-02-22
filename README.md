# Offline Meeting Assistant

A **fully offline, privacy-first** web application that records meeting audio, transcribes it on-device with **Whisper-tiny** (via sherpa-onnx WASM), and generates a structured summary with action items using **Qwen2.5-0.5B-Instruct** (via llama.cpp WASM).

Zero data ever leaves your device. After the initial model downloads, it works with no internet connection.

---

## Features

| Feature | Details |
|---|---|
| 🎙️ Microphone Selection | Pick from any audio input (built-in, USB, virtual cable) |
| 📂 File Upload | Upload a `.wav` / `.mp3` / `.m4a` etc. for demo / replay |
| 🌍 Language | English, Spanish, French, German, Chinese |
| 🤫 On-device STT | whisper-tiny via sherpa-onnx WASM |
| 🧠 On-device LLM | Qwen2.5-0.5B-Instruct via llama.cpp WASM |
| 📵 Offline-first | Works without internet after first model download |
| 🔒 Privacy | No API keys, no telemetry, no cloud |

---

## Quick Start

### 1. Install dependencies
```bash
npm install
```

### 2. Download STT model files
The STT engine needs whisper-tiny ONNX files placed in `public/models/`:
```bash
node download-models.js
```
This downloads the files automatically from HuggingFace.

### 3. Start development server
```bash
npm run dev
```
Open **http://localhost:5173** in Chrome or Edge (96+).

### 4. First run
- Click **Start Recording** — the SDK will download the LLM model (~400 MB) and cache it in your browser's OPFS. This is only done once.
- STT model files (~150 MB) are staged into WASM memory on first use.
- Subsequent runs load everything from cache — no internet needed.

---

## Capturing Online Meeting Audio

To transcribe a live Google Meet / Teams / Zoom call:

1. **Install a Virtual Audio Cable** (Windows: [VB-Cable](https://vb-audio.com/Cable/), Mac: [BlackHole](https://github.com/ExistentialAudio/BlackHole))
2. In your meeting app, set the **output device** to the virtual cable.
3. In the Offline Meeting Assistant, select the **virtual cable as the microphone input**.
4. Start recording — your meeting audio will be captured and transcribed in real time.

Alternatively, you can **record the meeting separately** and upload the audio file using the "Upload audio file" input.

---

## Testing Offline

1. Load the app and complete the first recording (to cache all models).
2. Open DevTools → Network → tick **Offline**.
3. Reload and record — it should work entirely offline.

---

## Build for Production

```bash
npm run build
npm run preview
```

The `dist/` folder is a self-contained static site. Serve it with any web server that supports setting the required HTTP headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

(Required for SharedArrayBuffer / multi-threaded WASM.)

---

## Project Files

| File | Purpose |
|---|---|
| `index.html` | UI markup |
| `style.css` | Dark-themed responsive styles |
| `main.js` | SDK init, recording, STT, LLM pipeline |
| `vite.config.js` | Bundler config with WASM plugin + headers |
| `package.json` | Dependencies & scripts |
| `download-models.js` | One-time script to download STT model files |
| `public/models/` | Whisper-tiny ONNX files (after running download-models.js) |
