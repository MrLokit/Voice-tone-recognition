"use strict";

const API_URL = "http://127.0.0.1:8000/api/analyze_voice";
const SPEAK_URL = "http://127.0.0.1:8000/api/speak";
const PREFERRED_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
  "audio/mp4",
];

// Сервер возвращает метки DUSHA (positive/other) или уже готовые эмоции.
const EMOTION_LABELS = {
  happy: "радость",
  sad: "грусть",
  angry: "злость",
  neutral: "нейтральное состояние",
  positive: "радость",
  other: "нейтральное состояние",
};

const micButton = document.getElementById("micButton");
const voiceControl = document.getElementById("voiceControl");
const voiceStatus = document.getElementById("voiceStatus");
const chat = document.getElementById("chat");
const chatEmpty = document.getElementById("chatEmpty");
const appHint = document.querySelector(".app__hint");

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const AudioContextClass = window.AudioContext || window.webkitAudioContext;
const OfflineAudioContextClass =
  window.OfflineAudioContext || window.webkitOfflineAudioContext;
const TARGET_SAMPLE_RATE = 16000;
const TARGET_CHANNELS = 1;

let mediaRecorder = null;
let mediaStream = null;
let audioChunks = [];
let isStarting = false;
let isRecording = false;
let isProcessing = false;

let currentAudio = null;
let currentAudioUrl = null;

function setStatus(text) {
  voiceStatus.textContent = text;
}

function setRecordingUI(recording) {
  isRecording = recording;
  voiceControl.classList.toggle("is-listening", recording);
  micButton.setAttribute("aria-pressed", String(recording));
  micButton.setAttribute(
    "aria-label",
    recording ? "Остановить запись" : "Начать запись"
  );
}

function setBusy(busy) {
  isProcessing = busy;
  micButton.disabled = busy;

  if (busy) {
    setStatus("Распознаю речь и анализирую эмоцию…");
  }
}

function scrollChatToBottom() {
  window.requestAnimationFrame(() => {
    chat.scrollTo({
      top: chat.scrollHeight,
      behavior: reducedMotion.matches ? "auto" : "smooth",
    });
  });
}

function hideEmptyState() {
  chatEmpty.hidden = true;
}

function addMessage(role, text, { isError = false } = {}) {
  hideEmptyState();

  const row = document.createElement("div");
  row.className = `message message--${role}${isError ? " message--error" : ""}`;

  const author = document.createElement("span");
  author.className = "message__author";
  author.textContent = role === "user" ? "Вы" : "Ассистент";

  const bubble = document.createElement("div");
  bubble.className = "message__bubble";
  bubble.textContent = text;

  row.append(author, bubble);
  chat.append(row);
  scrollChatToBottom();

  return row;
}

function updateMessage(row, text) {
  if (!row) {
    return;
  }

  const bubble = row.querySelector(".message__bubble");
  if (bubble) {
    bubble.textContent = text;
  }
  scrollChatToBottom();
}

function showTypingIndicator() {
  hideEmptyState();

  const row = document.createElement("div");
  row.className = "message message--assistant";

  const author = document.createElement("span");
  author.className = "message__author";
  author.textContent = "Ассистент";

  const bubble = document.createElement("div");
  bubble.className = "message__bubble typing";
  bubble.setAttribute("aria-label", "Ассистент обрабатывает запрос");

  for (let i = 0; i < 3; i += 1) {
    bubble.append(document.createElement("span"));
  }

  row.append(author, bubble);
  chat.append(row);
  scrollChatToBottom();

  return row;
}

function stopCurrentAudio() {
  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }

  if (currentAudioUrl) {
    URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = null;
  }
}

async function playServerSpeech(text, emotion) {
  if (!text) {
    return;
  }

  const speakStartedAt = performance.now();
  window.__assistantTiming = {
    ...(window.__assistantTiming || {}),
    ttsRequestAt: speakStartedAt,
  };

  try {
    const response = await fetch(SPEAK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, emotion }),
    });

    if (!response.ok) {
      let detail = "";
      try {
        const data = await response.json();
        detail = typeof data.detail === "string" ? data.detail : "";
      } catch (error) {
        // Тело ответа может быть не JSON — используем статус.
      }
      throw new Error(detail || `Сервер озвучки вернул статус ${response.status}`);
    }

    const blob = await response.blob();
    if (!blob.size) {
      throw new Error("Сервер озвучки вернул пустой файл");
    }

    const ttsDurationMs = Math.round(performance.now() - speakStartedAt);
    window.__assistantTiming = {
      ...(window.__assistantTiming || {}),
      ttsBlobAt: performance.now(),
      ttsDurationMs,
      ttsBytes: blob.size,
      ttsContentType: blob.type,
    };

    console.log(
      `[voice] TTS готово: ${blob.size} байт за ` +
        `${ttsDurationMs} мс`
    );

    stopCurrentAudio();

    const audio = new Audio(URL.createObjectURL(blob));
    currentAudio = audio;
    currentAudioUrl = audio.src;

    audio.addEventListener(
      "playing",
      () => {
        window.__assistantTiming = {
          ...(window.__assistantTiming || {}),
          ttsPlaying: true,
          ttsPlayingAt: performance.now(),
          ttsAudioDuration: Number.isFinite(audio.duration)
            ? audio.duration
            : null,
        };
      },
      { once: true }
    );

    audio.addEventListener(
      "ended",
      () => {
        stopCurrentAudio();
        setStatus("Нажмите на микрофон, чтобы записать ещё раз");
      },
      { once: true }
    );

    audio.addEventListener(
      "error",
      () => {
        window.__assistantTiming = {
          ...(window.__assistantTiming || {}),
          ttsPlaybackError: audio.error?.message || "audio element error",
        };
        stopCurrentAudio();
        setStatus("Не удалось воспроизвести озвучку. Попробуйте ещё раз");
      },
      { once: true }
    );

    await audio.play();
    window.__assistantTiming = {
      ...(window.__assistantTiming || {}),
      ttsPlayResolvedAt: performance.now(),
    };
  } catch (error) {
    // Ошибка озвучки не должна ломать уже показанный текстовый ответ.
    window.__assistantTiming = {
      ...(window.__assistantTiming || {}),
      ttsError: error?.message || String(error),
    };
    console.warn("Не удалось озвучить ответ:", error);
    setStatus("Ответ показан, но озвучить его не удалось");
  }
}

function getSupportedMimeType() {
  if (
    !window.MediaRecorder ||
    typeof MediaRecorder.isTypeSupported !== "function"
  ) {
    return "";
  }

  return (
    PREFERRED_MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) ||
    ""
  );
}

function getMicrophoneErrorMessage(error) {
  switch (error?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Доступ к микрофону запрещён. Разрешите его в настройках браузера";
    case "NotFoundError":
      return "Микрофон не найден";
    case "NotReadableError":
      return "Микрофон занят другим приложением";
    default:
      return "Не удалось получить доступ к микрофону";
  }
}

function stopMediaStream() {
  if (!mediaStream) {
    return;
  }

  mediaStream.getTracks().forEach((track) => track.stop());
  mediaStream = null;
}

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

function encodeWav(audioBuffer) {
  if (audioBuffer.sampleRate !== TARGET_SAMPLE_RATE) {
    throw new Error(
      `Ожидалась частота ${TARGET_SAMPLE_RATE} Гц, получено ${audioBuffer.sampleRate} Гц`
    );
  }

  if (audioBuffer.numberOfChannels !== TARGET_CHANNELS) {
    throw new Error("Ожидался монофонический аудиобуфер");
  }

  const sampleRate = audioBuffer.sampleRate;
  const frameCount = audioBuffer.length;
  const channelCount = audioBuffer.numberOfChannels;
  const mono = new Float32Array(frameCount);

  for (let channel = 0; channel < channelCount; channel += 1) {
    const channelData = audioBuffer.getChannelData(channel);

    for (let i = 0; i < frameCount; i += 1) {
      mono[i] += channelData[i] / channelCount;
    }
  }

  const bytesPerSample = 2;
  const dataSize = frameCount * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;

  for (let i = 0; i < frameCount; i += 1) {
    const sample = Math.max(-1, Math.min(1, mono[i]));
    view.setInt16(
      offset,
      sample < 0 ? sample * 0x8000 : sample * 0x7fff,
      true
    );
    offset += bytesPerSample;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

async function convertToWav(blob) {
  if (!AudioContextClass) {
    throw new Error("Web Audio API недоступен");
  }

  if (!OfflineAudioContextClass) {
    throw new Error("OfflineAudioContext недоступен в этом браузере");
  }

  const arrayBuffer = await blob.arrayBuffer();
  const audioContext = new AudioContextClass();

  try {
    // Декодируем то, что записал MediaRecorder (обычно WebM/Opus),
    // и аппаратно пересэмплируем в 16 кГц моно через OfflineAudioContext.
    const decoded = await audioContext.decodeAudioData(arrayBuffer.slice(0));

    if (!decoded.length) {
      throw new Error("Запись не содержит аудио");
    }

    const frameCount = Math.max(
      1,
      Math.ceil(decoded.duration * TARGET_SAMPLE_RATE)
    );
    const offlineContext = new OfflineAudioContextClass(
      TARGET_CHANNELS,
      frameCount,
      TARGET_SAMPLE_RATE
    );
    const source = offlineContext.createBufferSource();
    source.buffer = decoded;
    source.connect(offlineContext.destination);
    source.start(0);

    const resampled = await offlineContext.startRendering();

    if (!resampled.length) {
      throw new Error("Не удалось пересэмплировать запись");
    }

    const wavBlob = encodeWav(resampled);
    console.log(
      `[voice] WAV подготовлен: ${wavBlob.size} байт, ` +
        `${TARGET_SAMPLE_RATE} Гц, моно, PCM 16 bit`
    );
    return wavBlob;
  } finally {
    await audioContext.close();
  }
}

async function startRecording() {
  if (isStarting || isRecording || isProcessing) {
    return;
  }

  isStarting = true;
  micButton.disabled = true;
  setStatus("Запрашиваю доступ к микрофону…");
  stopCurrentAudio();

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: TARGET_CHANNELS,
        sampleRate: TARGET_SAMPLE_RATE,
        sampleSize: 16,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const mimeType = getSupportedMimeType();
    mediaRecorder = mimeType
      ? new MediaRecorder(mediaStream, { mimeType })
      : new MediaRecorder(mediaStream);

    audioChunks = [];

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        audioChunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", () => {
      void handleRecordingStopped();
    });

    mediaRecorder.addEventListener("error", (event) => {
      console.error("Ошибка MediaRecorder:", event.error || event);
      setStatus("Не удалось записать аудио. Попробуйте ещё раз");
    });

    mediaStream.getAudioTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
          setStatus("Микрофон отключился");
          mediaRecorder.stop();
        }
      });
    });

    mediaRecorder.start();
    setRecordingUI(true);
    setStatus("Идёт запись… Нажмите на микрофон, чтобы остановить");
  } catch (error) {
    console.error("Не удалось начать запись:", error);
    stopMediaStream();
    setRecordingUI(false);
    mediaRecorder = null;
    setStatus(getMicrophoneErrorMessage(error));
    micButton.disabled = false;
  } finally {
    isStarting = false;

    if (isRecording) {
      micButton.disabled = false;
    }
  }
}

function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state !== "recording") {
    return;
  }

  setRecordingUI(false);
  setStatus("Завершаю запись…");
  isProcessing = true;
  micButton.disabled = true;

  try {
    mediaRecorder.stop();
  } catch (error) {
    console.error("Не удалось остановить запись:", error);
    stopMediaStream();
    mediaRecorder = null;
    audioChunks = [];
    setBusy(false);
    setStatus("Не удалось остановить запись. Попробуйте ещё раз");
  }
}

async function handleRecordingStopped() {
  setRecordingUI(false);
  stopMediaStream();

  const mimeType =
    mediaRecorder?.mimeType || audioChunks[0]?.type || "audio/webm";
  const recordedBlob = new Blob(audioChunks, { type: mimeType });

  mediaRecorder = null;
  audioChunks = [];

  if (recordedBlob.size === 0) {
    setBusy(false);
    setStatus("Запись получилась пустой. Попробуйте ещё раз");
    return;
  }

  setBusy(true);
  const userMessage = addMessage("user", "Голосовое сообщение…");
  const typingIndicator = showTypingIndicator();

  try {
    let wavBlob;

    try {
      wavBlob = await convertToWav(recordedBlob);
    } catch (error) {
      console.error("Не удалось преобразовать запись в WAV:", error);
      typingIndicator.remove();
      updateMessage(userMessage, "Не удалось обработать запись");
      addMessage("assistant", "Не удалось обработать запись", {
        isError: true,
      });
      setStatus("Попробуйте записать голос ещё раз");
      return;
    }

    if (!(wavBlob instanceof Blob) || wavBlob.size === 0) {
      throw new Error("Подготовленный WAV-файл пуст");
    }

    const formData = new FormData();
    formData.append("file", wavBlob, "voice.wav");

    const uploadPart = formData.get("file");
    console.log(
      `[voice] FormData: file=${uploadPart instanceof Blob ? "Blob" : typeof uploadPart}, ` +
        `size=${uploadPart?.size ?? 0} байт, type=${uploadPart?.type || "—"}`
    );

    if (!(uploadPart instanceof Blob) || uploadPart.size === 0) {
      throw new Error("В FormData не попал аудиофайл");
    }

    const analyzeStartedAt = performance.now();
    window.__assistantTiming = {
      ...(window.__assistantTiming || {}),
      analyzeRequestAt: analyzeStartedAt,
    };

    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      let detail = "";
      try {
        const data = await response.json();
        detail = typeof data.detail === "string" ? data.detail : "";
      } catch (error) {
        // Тело ответа может быть не JSON — используем статус.
      }
      throw new Error(detail || `Сервер вернул статус ${response.status}`);
    }

    const data = await response.json();
    const recognizedText =
      typeof data.text === "string" ? data.text.trim() : "";
    const emotion = typeof data.emotion === "string" ? data.emotion.trim() : "";
    const score = Number(data.score);
    const answer = typeof data.answer === "string" ? data.answer.trim() : "";

    window.__assistantTiming = {
      ...(window.__assistantTiming || {}),
      analyzeResponseAt: performance.now(),
      analyzeDurationMs: Math.round(performance.now() - analyzeStartedAt),
      recognizedText,
      answer,
      emotion,
    };

    if (!emotion || !Number.isFinite(score)) {
      throw new Error("Сервер вернул некорректный ответ");
    }

    updateMessage(
      userMessage,
      recognizedText || "Речь не распознана — попробуйте сказать ещё раз"
    );
    typingIndicator.remove();

    const formattedScore = Number(score.toFixed(4));
    const emotionLabel =
      EMOTION_LABELS[emotion.toLowerCase()] || emotion;
    const emotionMessage =
      `Я слышу, что ты испытываешь эмоцию: ${emotionLabel}. ` +
      `Уверенность: ${formattedScore}`;

    addMessage("assistant", emotionMessage);

    if (answer) {
      // Запускаем запрос озвучки сразу, не дожидаясь отрисовки сообщения.
      void playServerSpeech(answer, emotion);
      addMessage("assistant", answer);
      setStatus("Ассистент отвечает…");
    } else if (recognizedText) {
      addMessage(
        "assistant",
        "Не удалось получить ответ ассистента. Проверьте, что Ollama запущен и модель загружена.",
        { isError: true }
      );
      setStatus("Нажмите на микрофон, чтобы записать ещё раз");
    } else {
      addMessage(
        "assistant",
        "Не удалось распознать речь. Попробуйте записать голос ещё раз.",
        { isError: true }
      );
      setStatus("Нажмите на микрофон, чтобы записать ещё раз");
    }
  } catch (error) {
    console.error("Не удалось отправить аудио на сервер:", error);
    typingIndicator.remove();
    updateMessage(userMessage, "Голосовое сообщение");
    addMessage("assistant", error.message || "Ошибка сервера", {
      isError: true,
    });
    setStatus("Не удалось обработать запись. Попробуйте ещё раз");
  } finally {
    typingIndicator.remove();
    setBusy(false);
  }
}

const canRecord = Boolean(
  navigator.mediaDevices?.getUserMedia &&
    window.MediaRecorder &&
    AudioContextClass &&
    OfflineAudioContextClass
);

if (!canRecord) {
  micButton.disabled = true;
  micButton.setAttribute("aria-label", "Запись с микрофона недоступна");
  setStatus("Запись с микрофона не поддерживается этим браузером");

  if (appHint) {
    appHint.textContent =
      "Откройте страницу через localhost в Chrome или Edge, чтобы записывать голос.";
  }
} else {
  micButton.addEventListener("click", () => {
    if (isStarting) {
      return;
    }

    if (isRecording) {
      stopRecording();
      return;
    }

    if (!isProcessing) {
      void startRecording();
    }
  });
}

window.addEventListener("beforeunload", () => {
  stopCurrentAudio();
});
