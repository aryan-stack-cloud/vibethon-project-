import fs from 'fs';
import path from 'path';
import { Readable } from 'stream';
import { finished } from 'stream/promises';

const MODELS_DIR = path.join(process.cwd(), 'public', 'models');

// Use the standard (non-quantized) whisper-tiny.en models from sherpa-onnx
const filesToDownload = [
    {
        url: 'https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main/tiny.en-encoder.onnx',
        dest: 'whisper-tiny-encoder.onnx',
    },
    {
        url: 'https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main/tiny.en-decoder.onnx',
        dest: 'whisper-tiny-decoder.onnx',
    },
    {
        url: 'https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main/tiny.en-tokens.txt',
        dest: 'whisper-tiny-tokens.txt',
    }
];

async function downloadFile(url, destPath) {
    console.log(`Downloading ${url} ...`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP error ${res.status} for ${url}`);
    const fileStream = fs.createWriteStream(destPath, { flags: 'w' });
    await finished(Readable.fromWeb(res.body).pipe(fileStream));
    const stat = fs.statSync(destPath);
    console.log(`Done: ${destPath} (${(stat.size / 1024 / 1024).toFixed(2)} MB)`);
}

async function main() {
    if (!fs.existsSync(MODELS_DIR)) {
        fs.mkdirSync(MODELS_DIR, { recursive: true });
    }

    for (const file of filesToDownload) {
        const destPath = path.join(MODELS_DIR, file.dest);
        try {
            await downloadFile(file.url, destPath);
        } catch (e) {
            console.error(`Failed to download ${file.url}:`, e.message);
        }
    }
    console.log('All done.');
}

main().catch(console.error);
