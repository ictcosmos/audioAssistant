// DOM Elements
const orb = document.getElementById('orb');
const statusBadge = document.getElementById('status-badge');
const userTranscript = document.getElementById('user-transcript');
const assistantReply = document.getElementById('assistant-reply');
const btnToggle = document.getElementById('btn-toggle');
const btnClear = document.getElementById('btn-clear');
const btnClearLogs = document.getElementById('btn-clear-logs');
const logConsole = document.getElementById('log-console');
const diagRms = document.getElementById('diag-rms');
const diagSpeaking = document.getElementById('diag-speaking');
const diagThreshold = document.getElementById('diag-threshold');

// App Variables
let ws = null;
let audioContext = null;
let scriptProcessor = null;
let mediaStream = null;
let isRunning = false;

// Playback Queue & Audio
let audioPlayer = new Audio();
let playbackQueue = [];
let isPlayingAudio = false;

// Configurable constants
let vadThreshold = 0.015; // Set by server, updated in handshakes
let serverState = 'IDLE';

// Initialize audio player events
audioPlayer.addEventListener('ended', () => {
    logSystem("Audio chunk completed playing.");
    isPlayingAudio = false;
    playNextInQueue();
});

audioPlayer.addEventListener('error', (e) => {
    logError("Audio player error: " + e.message);
    isPlayingAudio = false;
    playNextInQueue();
});

// Logger Helpers
function logSystem(msg) { writeLog(msg, 'system'); }
function logInfo(msg) { writeLog(msg, 'info'); }
function logSuccess(msg) { writeLog(msg, 'success'); }
function logWarning(msg) { writeLog(msg, 'warning'); }
function logError(msg) { writeLog(msg, 'error'); }

function writeLog(msg, type = 'info') {
    const time = new Date().toLocaleTimeString();
    const line = document.createElement('div');
    line.className = `log-line ${type}`;
    line.innerText = `[${time}] ${msg}`;
    logConsole.appendChild(line);
    logConsole.scrollTop = logConsole.scrollHeight;
}

btnClearLogs.addEventListener('click', () => {
    logConsole.innerHTML = '<div class="log-line system">[SYSTEM] Logs cleared.</div>';
});

// Update Orb State
function updateOrbState(state) {
    serverState = state;
    orb.className = 'orb'; // Reset states
    statusBadge.className = 'status-badge';
    
    const stateLower = state.toLowerCase();
    orb.classList.add(`state-${stateLower}`);
    statusBadge.classList.add(`state-${stateLower}`);
    statusBadge.innerText = state;
    
    // Auto-update toggles based on server status
    if (state === 'IDLE') {
        btnToggle.innerText = 'Start Assistant';
        btnToggle.className = 'btn btn-start';
        isRunning = false;
    } else {
        btnToggle.innerText = 'Stop Assistant';
        btnToggle.className = 'btn btn-stop';
        isRunning = true;
    }
}

// WebSocket Connection Management
function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss://' : 'ws://';
    const wsUrl = `${protocol}${window.location.host}/ws`;
    
    logInfo(`Connecting to WebSocket: ${wsUrl}...`);
    ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
        logSuccess("Connected to voice backend.");
        // Send initial start signal
        sendControlMessage('START');
    };
    
    ws.onclose = () => {
        logWarning("Disconnected from backend.");
        stopRecording();
        updateOrbState('IDLE');
    };
    
    ws.onerror = (err) => {
        logError("WebSocket connection encountered an error.");
        console.error(err);
    };
    
    ws.onmessage = (event) => {
        try {
            const msg = JSON.parse(event.data);
            handleServerMessage(msg);
        } catch (e) {
            logError("Failed to parse server message: " + e.message);
        }
    };
}

function sendControlMessage(type, payload = {}) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type, ...payload }));
    }
}

function handleServerMessage(msg) {
    switch (msg.type) {
        case 'STATE_CHANGE':
            updateOrbState(msg.state);
            break;
            
        case 'USER_TRANSCRIPT':
            userTranscript.innerText = msg.text || "...";
            userTranscript.classList.remove('placeholder');
            break;
            
        case 'ASSISTANT_REPLY':
            assistantReply.innerText = msg.text || "...";
            assistantReply.classList.remove('placeholder');
            break;
            
        case 'AUDIO_PLAY':
            logInfo(`Received audio playback chunk. Text snippet: "${msg.text.substring(0, 30)}..."`);
            playbackQueue.push({ url: msg.url, text: msg.text });
            if (!isPlayingAudio) {
                playNextInQueue();
            }
            break;
            
        case 'STOP_AUDIO':
            logWarning("Server requested immediate audio stop.");
            stopLocalPlayback();
            break;
            
        case 'CONFIG':
            if (msg.vad_threshold) {
                vadThreshold = msg.vad_threshold;
                diagThreshold.innerText = vadThreshold.toFixed(4);
                logInfo(`VAD sensitivity synced with backend: ${vadThreshold}`);
            }
            break;
            
        case 'LOG':
            writeLog(msg.message, msg.level || 'info');
            break;
            
        default:
            logWarning(`Unknown message type: ${msg.type}`);
    }
}

// Playback Queue Management
function playNextInQueue() {
    if (playbackQueue.length === 0) {
        isPlayingAudio = false;
        // Notify server that playback is completely finished
        if (serverState === 'SPEAKING') {
            logInfo("All scheduled speech complete. Resuming listening.");
            sendControlMessage('PLAYBACK_FINISHED');
        }
        return;
    }
    
    isPlayingAudio = true;
    const nextAudio = playbackQueue.shift();
    
    // Add cache buster to bypass browser audio caching
    const audioUrl = `${nextAudio.url}?t=${new Date().getTime()}`;
    audioPlayer.src = audioUrl;
    
    logSystem(`Playing assistant speech: "${nextAudio.text}"`);
    
    audioPlayer.play().catch(e => {
        logError("Failed to play audio chunk: " + e.message);
        isPlayingAudio = false;
        playNextInQueue();
    });
}

function stopLocalPlayback() {
    audioPlayer.pause();
    playbackQueue = [];
    isPlayingAudio = false;
    logSystem("Playback halted and queues cleared locally.");
}

// Microphone Capture & Streaming
async function startRecording() {
    try {
        logInfo("Requesting microphone access...");
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
                sampleRate: 16000
            }
        });
        
        logSuccess("Microphone permission granted.");
        
        // Setup AudioContext (explicitly at 16kHz for Whisper downsampling)
        audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: 16000
        });
        
        const source = audioContext.createMediaStreamSource(mediaStream);
        
        // ScriptProcessor is extremely portable and supports old and new devices seamlessly
        // We capture chunks of 2048 samples (~128ms per block)
        scriptProcessor = audioContext.createScriptProcessor(2048, 1, 1);
        
        source.connect(scriptProcessor);
        scriptProcessor.connect(audioContext.destination);
        
        scriptProcessor.onaudioprocess = (e) => {
            if (!ws || ws.readyState !== WebSocket.OPEN) return;
            
            const float32Data = e.inputBuffer.getChannelData(0);
            
            // 1. Calculate RMS Level for local interruption
            let sum = 0;
            for (let i = 0; i < float32Data.length; i++) {
                sum += float32Data[i] * float32Data[i];
            }
            const rms = Math.sqrt(sum / float32Data.length);
            
            // Update diagnostics UI
            diagRms.innerText = rms.toFixed(5);
            const speakingState = rms >= vadThreshold;
            diagSpeaking.innerText = speakingState ? "True" : "False";
            
            if (speakingState) {
                diagSpeaking.style.color = "#ff2a5f";
                
                // BARGE-IN INTERRUPTION LOGIC:
                // If user speaks while assistant is THINKING or SPEAKING, stop player immediately!
                if (isPlayingAudio || serverState === 'SPEAKING' || serverState === 'THINKING') {
                    logWarning("Barge-in detected! User speech energy exceeded threshold while playing.");
                    stopLocalPlayback();
                    sendControlMessage('INTERRUPT');
                }
            } else {
                diagSpeaking.style.color = "#a5b4fc";
            }
            
            // 2. Stream raw binary Float32 PCM to backend
            ws.send(float32Data.buffer);
        };
        
        logSystem("Started audio recording streaming.");
        
    } catch (err) {
        logError("Failed to access microphone: " + err.message);
        console.error(err);
        if (ws) ws.close();
    }
}

function stopRecording() {
    logSystem("Stopping audio capture...");
    
    if (scriptProcessor) {
        scriptProcessor.disconnect();
        scriptProcessor = null;
    }
    
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
    
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    stopLocalPlayback();
    logSuccess("Audio recording ended.");
}

// UI Triggers
btnToggle.addEventListener('click', () => {
    if (!isRunning) {
        logInfo("Connecting voice assistant...");
        connectWebSocket();
        startRecording();
    } else {
        logInfo("Disconnecting voice assistant...");
        sendControlMessage('STOP');
        if (ws) ws.close();
        stopRecording();
    }
});

btnClear.addEventListener('click', () => {
    logInfo("Requesting conversation clear...");
    sendControlMessage('CLEAR');
    userTranscript.innerText = "Start speaking to transcribe...";
    userTranscript.classList.add('placeholder');
    assistantReply.innerText = "Waiting for your voice...";
    assistantReply.classList.add('placeholder');
    stopLocalPlayback();
});
