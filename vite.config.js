// vite.config.js
import { defineConfig } from 'vite'
import path from 'path'
import fs from 'fs'
import { fileURLToPath } from 'url'

const __dir = path.dirname(fileURLToPath(import.meta.url))

/**
 * Copies WASM binaries from @runanywhere npm packages into dist/assets/
 * for production builds. In dev mode Vite serves node_modules directly.
 */
function copyWasmPlugin() {
    const llamacppWasm = path.resolve(__dir, 'node_modules/@runanywhere/web-llamacpp/wasm')
    const onnxWasm = path.resolve(__dir, 'node_modules/@runanywhere/web-onnx/wasm')

    return {
        name: 'copy-wasm',
        writeBundle(options) {
            const outDir = options.dir ?? path.resolve(__dir, 'dist')
            const assetsDir = path.join(outDir, 'assets')
            fs.mkdirSync(assetsDir, { recursive: true })

            // LlamaCpp WASM binaries (LLM)
            for (const file of [
                'racommons-llamacpp.wasm',
                'racommons-llamacpp.js',
                'racommons-llamacpp-webgpu.wasm',
                'racommons-llamacpp-webgpu.js',
            ]) {
                const src = path.join(llamacppWasm, file)
                if (fs.existsSync(src)) fs.copyFileSync(src, path.join(assetsDir, file))
            }

            // Sherpa-ONNX: copy all files in sherpa/ subdirectory (STT/TTS/VAD)
            const sherpaDir = path.join(onnxWasm, 'sherpa')
            const sherpaOut = path.join(assetsDir, 'sherpa')
            if (fs.existsSync(sherpaDir)) {
                fs.mkdirSync(sherpaOut, { recursive: true })
                for (const file of fs.readdirSync(sherpaDir)) {
                    fs.copyFileSync(path.join(sherpaDir, file), path.join(sherpaOut, file))
                }
            }
        },
    }
}

export default defineConfig({
    plugins: [copyWasmPlugin()],
    server: {
        headers: {
            // Required for SharedArrayBuffer (multi-threaded WASM)
            'Cross-Origin-Opener-Policy': 'same-origin',
            'Cross-Origin-Embedder-Policy': 'credentialless',
        },
    },
    assetsInclude: ['**/*.wasm'],
    worker: { format: 'es' },
    optimizeDeps: {
        // CRITICAL: exclude WASM packages so import.meta.url resolves correctly
        exclude: ['@runanywhere/web-llamacpp', '@runanywhere/web-onnx'],
    },
})
