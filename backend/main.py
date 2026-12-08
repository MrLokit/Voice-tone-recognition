import asyncio
import io
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

# Добавляем в PATH встроенный FFmpeg до импорта pydub, чтобы pydub
# сразу находил ffmpeg.exe и ffprobe.exe рядом с проектом.
_BASE_DIR = Path(__file__).resolve().parent
_BUNDLED_FFMPEG_DIR = _BASE_DIR / "tools" / "ffmpeg"
if (_BUNDLED_FFMPEG_DIR / "ffmpeg.exe").is_file():
    os.environ["PATH"] = (
        str(_BUNDLED_FFMPEG_DIR)
        + os.pathsep
        + os.environ.get("PATH", "")
    )

import librosa
import numpy as np
import ollama
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from piper_tts import PiperVoice
from pydantic import BaseModel, Field
from pydub import AudioSegment
from transformers import pipeline

load_dotenv(Path(__file__).with_name(".env"))

SER_MODEL_NAME = os.getenv(
    "SER_MODEL_NAME",
    "waveletdeboshir/whisper-base-ser-dusha",
)
WHISPER_MODEL_NAME = os.getenv(
    "WHISPER_MODEL_NAME",
    "dvislobokov/faster-whisper-large-v3-turbo-russian",
)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# Локальная модель Piper TTS. Загружается один раз при старте сервера.
PIPER_MODEL_DIR = Path(
    os.getenv(
        "PIPER_MODEL_DIR",
        str(_BASE_DIR / "models" / "piper" / "ru_RU-irina-medium"),
    )
).expanduser()
PIPER_MODEL_PATH = PIPER_MODEL_DIR / "model.onnx"
PIPER_CONFIG_PATH = Path(str(PIPER_MODEL_PATH) + ".json")
PIPER_SAMPLE_RATE = 22050

SAMPLE_RATE = 16000
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
WAV_SUFFIXES = {".wav", ".wave"}
AUDIO_SUFFIXES = WAV_SUFFIXES | {
    ".mp3",
    ".m4a",
    ".ogg",
    ".oga",
    ".webm",
    ".flac",
    ".aac",
    ".opus",
    ".mp4",
}

def _find_ffmpeg() -> str | None:
    """Ищет FFmpeg в переменной окружения, PATH или папке проекта."""
    candidates: list[Path] = []

    env_binary = os.getenv("FFMPEG_BINARY", "").strip()
    if env_binary:
        candidates.append(Path(env_binary).expanduser())

    system_binary = shutil.which("ffmpeg")
    if system_binary:
        candidates.append(Path(system_binary))

    candidates.extend(
        [
            _BUNDLED_FFMPEG_DIR / "ffmpeg.exe",
            _BUNDLED_FFMPEG_DIR / "ffmpeg",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return None


FFMPEG_BINARY = _find_ffmpeg()

if FFMPEG_BINARY:
    ffmpeg_dir = str(Path(FFMPEG_BINARY).parent)
    if ffmpeg_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = (
            ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
        )
    AudioSegment.converter = FFMPEG_BINARY

# Модель SER возвращает метки DUSHA. Приводим их к эмоциям ассистента.
EMOTION_LABELS = {
    "positive": "happy",
    "other": "neutral",
    "hap": "happy",
    "ang": "angry",
    "anger": "angry",
    "neu": "neutral",
}

VALID_EMOTIONS = {"happy", "sad", "angry", "neutral"}

# Параметры постобработки локального голоса Piper для каждой эмоции.
TTS_CONFIG = {
    "happy": {
        "speed": 1.15,
        "semitones": 2.0,
        "gain_db": 0.0,
    },
    "sad": {
        "speed": 0.80,
        "semitones": -2.0,
        "gain_db": 0.0,
    },
    "angry": {
        "speed": 1.10,
        "semitones": 0.0,
        "gain_db": 6.0,
    },
    "neutral": {
        "speed": 1.0,
        "semitones": 0.0,
        "gain_db": 0.0,
    },
}

EMOTION_TITLES_RU = {
    "happy": "радость",
    "sad": "грусть",
    "angry": "злость",
    "neutral": "нейтральное состояние",
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты — дружелюбный голосовой ассистент. "
    "ВАЖНО: Отвечай ТОЛЬКО на русском языке. Никогда не используй английский. "
    "Твой ответ должен быть кратким (1-2 предложения) и эмоциональным. "
    "Пиши не более 85 символов, не перечисляй свои возможности. "
    "Ответ будет озвучен голосом, поэтому не используй маркдаун, списки "
    "и сложные символы. Учитывай эмоцию пользователя и подстраивай тон."
)

# Локальный клиент Ollama. Соединение устанавливается только при запросе,
# поэтому сервер может запускаться даже до старта Ollama.
ollama_client = ollama.Client(host=OLLAMA_HOST)

# Модели SER и Whisper не гарантируют потокобезопасность, поэтому
# инференс и ленивую загрузку защищаем блокировками.
EMOTION_LOCK = threading.Lock()
WHISPER_LOAD_LOCK = threading.Lock()
WHISPER_INFER_LOCK = threading.Lock()
PIPER_LOCK = threading.Lock()


def _cors_origins() -> list[str]:
    """Возвращает список источников для CORS из переменной CORS_ORIGINS."""
    raw_origins = os.getenv("CORS_ORIGINS", "*")
    origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    return origins or ["*"]


def _warmup_audio_effects() -> None:
    """Компилирует numba-код librosa до первого запроса пользователя."""
    silence = np.zeros(4096, dtype=np.float32)
    librosa.effects.time_stretch(silence, rate=1.15)
    librosa.effects.pitch_shift(
        silence,
        sr=PIPER_SAMPLE_RATE,
        n_steps=2.0,
    )


def _warmup_piper(voice: PiperVoice) -> None:
    """Прогревает ONNX-модель Piper и аудиоэффекты librosa."""
    with PIPER_LOCK:
        list(voice.synthesize("Привет."))
    _warmup_audio_effects()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.emotion_classifier = None

    # Whisper large-v3-turbo весит много, поэтому загружаем его лениво:
    # при первом обращении к /api/transcribe или /api/analyze_voice.
    app.state.whisper_model = None
    app.state.piper_voice = None

    if FFMPEG_BINARY:
        logger.info("FFmpeg найден: %s", FFMPEG_BINARY)
    else:
        logger.warning(
            "FFmpeg не найден. Конвертация WebM/MP3/OGG в WAV будет "
            "недоступна. Установите FFmpeg или укажите FFMPEG_BINARY."
        )

    logger.info("Загрузка локальной модели Piper TTS: %s", PIPER_MODEL_PATH)
    if not PIPER_MODEL_PATH.is_file() or not PIPER_CONFIG_PATH.is_file():
        logger.error(
            "Файлы Piper не найдены: %s и %s. Озвучка будет недоступна.",
            PIPER_MODEL_PATH,
            PIPER_CONFIG_PATH,
        )
    else:
        try:
            piper_started = time.time()
            app.state.piper_voice = await asyncio.to_thread(
                PiperVoice.load,
                str(PIPER_MODEL_PATH),
                config_path=str(PIPER_CONFIG_PATH),
            )
            logger.info(
                "Piper загружен за %.3f с",
                time.time() - piper_started,
            )

            warmup_started = time.time()
            await asyncio.to_thread(
                _warmup_piper,
                app.state.piper_voice,
            )
            logger.info(
                "Piper и librosa прогреты за %.3f с",
                time.time() - warmup_started,
            )
        except Exception:
            logger.exception("Не удалось загрузить или прогреть Piper")
            app.state.piper_voice = None

    logger.info("Загрузка модели распознавания эмоций: %s", SER_MODEL_NAME)
    try:
        # Модель загружается один раз при старте и затем переиспользуется.
        app.state.emotion_classifier = pipeline(
            task="audio-classification",
            model=SER_MODEL_NAME,
            device=-1,
        )
        logger.info("Модель распознавания эмоций готова")
    except Exception:
        # Остальные функции (TTS, транскрипция) должны остаться доступными.
        logger.exception("Не удалось загрузить модель %s", SER_MODEL_NAME)

    logger.info(
        "Ассистент готов. Ollama: %s, модель: %s",
        OLLAMA_HOST,
        OLLAMA_MODEL,
    )
    yield


app = FastAPI(
    title="Voice Assistant API",
    description=(
        "Голосовой ассистент: распознавание речи локальным Whisper, "
        "определение эмоции и ответ локальной LLM через Ollama, "
        "локальная озвучка Piper TTS с эмоциональной постобработкой."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmotionResponse(BaseModel):
    emotion: str = Field(..., description="Распознанная эмоция", examples=["happy"])
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Уверенность модели от 0 до 1",
        examples=[0.85],
    )
    text: str = Field(
        "",
        description="Текст реплики, распознанный Whisper",
    )
    answer: str = Field(
        "",
        description="Ответ ассистента",
    )


class TranscriptionResponse(BaseModel):
    text: str = Field(..., description="Распознанный текст", examples=["Привет!"])


class SpeakRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Текст для озвучки",
        examples=["Привет! Как дела?"],
    )
    emotion: str = Field(
        "neutral",
        description="Эмоция, которая влияет на голос и темп речи",
        examples=["happy"],
    )


def _normalize_emotion(value: object) -> str:
    """Приводит метку модели или клиента к одной из четырёх эмоций."""
    label = str(value).strip().lower()
    label = EMOTION_LABELS.get(label, label)
    return label if label in VALID_EMOTIONS else "neutral"


def _build_llm_messages(emotion: str, text: str) -> list[dict[str, str]]:
    """Собирает сообщения для локальной LLM с учётом эмоции."""
    emotion_ru = EMOTION_TITLES_RU.get(emotion, emotion)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Пользователь сказал: «{text}». "
                f"Его эмоция: {emotion} ({emotion_ru}). "
                "Ответь ему кратко и с учётом настроения."
            ),
        },
    ]


def _extract_answer(response: Any) -> str:
    """Безопасно извлекает текст ответа из ответа Ollama или мока.

    Поддерживаются:
    - строка (некоторые мок-клиенты возвращают готовый текст);
    - объект ChatResponse / dict с полем message.content;
    - мок в стиле ChatCompletion с choices[0].message.content.

    Проверка isinstance выполняется до обращения к choices, поэтому
    строка больше не приводит к AttributeError.
    """
    answer: Any = None

    if isinstance(response, str):
        answer = response
    elif response is not None:
        message = (
            response.get("message")
            if isinstance(response, dict)
            else getattr(response, "message", None)
        )

        if isinstance(message, dict):
            answer = message.get("content")
        elif message is not None:
            answer = getattr(message, "content", None)

        # Совместимость с моками/клиентами в стиле ChatCompletion.
        if not isinstance(answer, str) or not answer.strip():
            choices = (
                response.get("choices")
                if isinstance(response, dict)
                else getattr(response, "choices", None)
            )
            if choices:
                first_choice = choices[0]
                choice_message = (
                    first_choice.get("message")
                    if isinstance(first_choice, dict)
                    else getattr(first_choice, "message", None)
                )
                if isinstance(choice_message, dict):
                    answer = choice_message.get("content")
                else:
                    answer = getattr(choice_message, "content", None)

    if not isinstance(answer, str) or not answer.strip():
        logger.error(
            "LLM вернула ответ без текста (тип %s): %r",
            type(response).__name__,
            response,
        )
        raise ValueError("Языковая модель вернула пустой ответ")

    return answer.strip()


MAX_ANSWER_CHARS = 85


def _limit_answer_length(answer: str) -> str:
    """Ограничивает ответ 1-2 короткими предложениями для быстрой озвучки."""
    cleaned = re.sub(r"[*_#`>]+", "", answer)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= MAX_ANSWER_CHARS:
        return cleaned

    # Собираем целые предложения, пока они помещаются в лимит.
    sentences = re.split(r"(?<=[.!?…])\s+", cleaned)
    selected = ""
    for sentence in sentences:
        candidate = f"{selected} {sentence}".strip()
        if len(candidate) <= MAX_ANSWER_CHARS:
            selected = candidate
        else:
            break

    # Если первое предложение слишком длинное, аккуратно режем по слову.
    if len(selected) < 80:
        selected = cleaned[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0]
        selected = selected.rstrip(" ,;:-") + "…"

    return selected.strip()


def _generate_answer(emotion: str, text: str) -> str:
    """Получает ответ локальной модели Ollama."""
    text = text.strip()
    if not text:
        return ""

    started_at = time.time()

    try:
        response = ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=_build_llm_messages(emotion, text),
            options={
                "temperature": 0.7,
                # Не больше 150 токенов: ответ короче и генерируется быстрее.
                "num_predict": 150,
            },
        )
        answer = _limit_answer_length(_extract_answer(response))
        logger.info(
            "Ollama generation took %.3f s (model=%s, answer=%d chars)",
            time.time() - started_at,
            OLLAMA_MODEL,
            len(answer),
        )
        return answer
    except Exception as exc:
        logger.exception("Ошибка при обращении к Ollama (%s)", OLLAMA_HOST)
        raise HTTPException(
            status_code=502,
            detail=(
                "Не удалось получить ответ от локальной модели. "
                f"Убедитесь, что Ollama запущен и модель '{OLLAMA_MODEL}' "
                f"загружена (ollama pull {OLLAMA_MODEL})."
            ),
        ) from exc


def _validate_upload(
    file: UploadFile,
    allowed_suffixes: set[str],
) -> str:
    """Проверяет расширение и MIME-тип загруженного файла."""
    suffix = Path(file.filename or "").suffix.lower()
    if not suffix:
        suffix = ".wav"

    if suffix not in allowed_suffixes:
        allowed = ", ".join(sorted(allowed_suffixes))
        raise HTTPException(
            status_code=400,
            detail=f"Ожидается аудиофайл одного из форматов: {allowed}",
        )

    content_type = (file.content_type or "").lower()
    if content_type and not (
        content_type.startswith("audio/")
        or content_type in {
            "application/octet-stream",
            "video/webm",
            "video/mp4",
        }
    ):
        raise HTTPException(
            status_code=400,
            detail="Загруженный файл не является аудиофайлом",
        )

    return suffix


def _save_upload(file: UploadFile, suffix: str) -> tuple[Path, int]:
    """Сохраняет UploadFile во временный файл с ограничением размера."""
    temp_path: Path | None = None
    total_size = 0

    try:
        with tempfile.NamedTemporaryFile(
            prefix="voice_",
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

            while chunk := file.file.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Файл слишком большой. "
                            "Максимальный размер — 25 МБ"
                        ),
                    )
                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail="Загруженный файл пуст")

        logger.info(
            "Получен аудиофайл %r: %d байт, content-type=%s",
            file.filename,
            total_size,
            file.content_type,
        )
        return temp_path, total_size
    except HTTPException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        logger.exception("Не удалось сохранить загруженный файл")
        raise HTTPException(
            status_code=500,
            detail="Не удалось сохранить аудиофайл",
        ) from exc


def _require_ffmpeg() -> str:
    """Возвращает путь к FFmpeg или выбрасывает понятную ошибку."""
    if not FFMPEG_BINARY:
        raise HTTPException(
            status_code=503,
            detail=(
                "FFmpeg не найден. Установите FFmpeg и добавьте его в PATH "
                "или укажите путь к ffmpeg.exe в переменной FFMPEG_BINARY. "
                "Без FFmpeg сервер не может преобразовать WebM/MP3/OGG "
                "в WAV для Whisper."
            ),
        )
    return FFMPEG_BINARY


def _convert_to_standard_wav(source_path: Path) -> Path:
    """Приводит любой входной файл к WAV 16 кГц, моно, PCM 16 bit."""
    _require_ffmpeg()

    file_descriptor, raw_target = tempfile.mkstemp(
        prefix="voice_norm_",
        suffix=".wav",
    )
    os.close(file_descriptor)
    target_path = Path(raw_target)

    try:
        # pydub вызывает FFmpeg для WebM/Opus, MP3, OGG, M4A и т.п.
        audio = AudioSegment.from_file(str(source_path))
        if len(audio) == 0:
            raise HTTPException(
                status_code=400,
                detail="Аудиофайл не содержит звука",
            )

        normalized = (
            audio.set_frame_rate(SAMPLE_RATE)
            .set_channels(1)
            .set_sample_width(2)
        )
        normalized.export(str(target_path), format="wav")

        output_size = target_path.stat().st_size
        if output_size <= 44:  # 44 байта — пустой WAV-заголовок
            raise HTTPException(
                status_code=400,
                detail="После конвертации аудиофайл оказался пустым",
            )

        logger.info(
            "Аудио преобразовано в WAV 16 kHz, mono, PCM 16 bit: %d байт",
            output_size,
        )
        return target_path
    except HTTPException:
        target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        logger.warning(
            "Не удалось декодировать аудио %s: %s",
            source_path,
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Не удалось декодировать аудиофайл. Поддерживаются WAV, "
                "WebM/Opus, MP3, OGG, M4A и FLAC."
            ),
        ) from exc


def _load_waveform(path: Path):
    """Читает аудиофайл в моно-сигнал 16 кГц для SER-модели."""
    try:
        waveform, _ = librosa.load(
            str(path),
            sr=SAMPLE_RATE,
            mono=True,
        )
    except Exception as exc:
        logger.warning("Не удалось прочитать аудиофайл: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Файл не является корректным аудиофайлом",
        ) from exc

    if waveform.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Аудиофайл не содержит данных",
        )

    return waveform


def _predict_emotion(request: Request, waveform) -> tuple[str, float]:
    """Запускает SER-модель и возвращает эмоцию и уверенность."""
    classifier = request.app.state.emotion_classifier
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Модель распознавания эмоций недоступна",
        )

    try:
        with EMOTION_LOCK:
            predictions = classifier(
                {"raw": waveform, "sampling_rate": SAMPLE_RATE},
                top_k=1,
            )
    except Exception as exc:
        logger.exception("Ошибка при работе модели распознавания эмоций")
        raise HTTPException(
            status_code=500,
            detail="Не удалось проанализировать аудио",
        ) from exc

    if not predictions:
        raise HTTPException(
            status_code=500,
            detail="Модель не вернула результат",
        )

    best = predictions[0]

    try:
        raw_emotion = str(best["label"]).lower()
        score = float(best["score"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.error("Неожиданный формат ответа модели: %r", predictions)
        raise HTTPException(
            status_code=500,
            detail="Модель вернула некорректный результат",
        ) from exc

    emotion = _normalize_emotion(raw_emotion)
    score = max(0.0, min(1.0, score))
    return emotion, round(score, 4)


def _get_whisper_model(request: Request) -> WhisperModel:
    """Лениво загружает faster-whisper и кэширует модель в app.state."""
    model = getattr(request.app.state, "whisper_model", None)
    if model is not None:
        return model

    with WHISPER_LOAD_LOCK:
        model = getattr(request.app.state, "whisper_model", None)
        if model is not None:
            return model

        logger.info(
            "Загрузка модели Whisper: %s. Первый запуск может занять "
            "несколько минут.",
            WHISPER_MODEL_NAME,
        )
        try:
            model = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type="int8",
            )
        except Exception as exc:
            logger.exception("Не удалось загрузить модель Whisper")
            raise HTTPException(
                status_code=503,
                detail=(
                    "Не удалось загрузить модель распознавания речи. "
                    "Проверьте подключение к Hugging Face и свободное место "
                    "на диске."
                ),
            ) from exc

        request.app.state.whisper_model = model
        logger.info("Модель Whisper готова")

    return model


def _transcribe_path(request: Request, path: Path) -> str:
    """Распознаёт речь в аудиофайле локальным faster-whisper."""
    model = _get_whisper_model(request)

    def run_transcription(vad_filter: bool) -> tuple[str, Any]:
        segments, info = model.transcribe(
            str(path),
            language="ru",
            beam_size=5,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )
        parts = [
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        ]
        return " ".join(parts).strip(), info

    try:
        with WHISPER_INFER_LOCK:
            text, info = run_transcription(vad_filter=True)

            # На коротких или тихих записях VAD иногда отбрасывает всю речь.
            # В этом случае повторяем распознавание без VAD.
            if not text:
                logger.info(
                    "Whisper не нашёл речь с VAD, повторяю без VAD: %s",
                    path,
                )
                text, info = run_transcription(vad_filter=False)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ошибка распознавания речи")
        raise HTTPException(
            status_code=502,
            detail="Не удалось распознать речь",
        ) from exc

    logger.info(
        "Whisper распознал %d символов (язык: %s, вероятность: %s)",
        len(text),
        getattr(info, "language", "ru"),
        getattr(info, "language_probability", None),
    )
    return text


def _render_piper_audio(
    voice: PiperVoice,
    text: str,
    emotion: str,
) -> bytes:
    """Синтезирует речь Piper и применяет эмоциональную постобработку."""
    started_at = time.time()

    try:
        with PIPER_LOCK:
            chunks = list(voice.synthesize(text))

        if not chunks:
            raise RuntimeError("Piper не вернул ни одного аудиофрагмента")

        sample_rate = chunks[0].sample_rate
        if len(chunks) == 1:
            audio = np.asarray(chunks[0].audio_float_array, dtype=np.float32)
        else:
            audio = np.concatenate(
                [
                    np.asarray(chunk.audio_float_array, dtype=np.float32)
                    for chunk in chunks
                ]
            )

        config = TTS_CONFIG[emotion]

        # libresample/STFT: меняем темп, не затрагивая питч.
        if config["speed"] != 1.0:
            audio = librosa.effects.time_stretch(
                audio,
                rate=config["speed"],
            )

        # Сдвигаем питч на полутона, сохраняя длительность.
        if config["semitones"] != 0.0:
            audio = librosa.effects.pitch_shift(
                audio,
                sr=sample_rate,
                n_steps=config["semitones"],
            )

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        segment = AudioSegment(
            pcm.tobytes(),
            frame_rate=sample_rate,
            sample_width=2,
            channels=1,
        )

        # angry: делаем голос громче.
        if config["gain_db"]:
            segment = segment + config["gain_db"]

        segment = (
            segment.set_frame_rate(PIPER_SAMPLE_RATE)
            .set_channels(1)
            .set_sample_width(2)
        )

        output = io.BytesIO()
        segment.export(output, format="wav")
        audio_bytes = output.getvalue()

        logger.info(
            "Piper generation took %.3f s "
            "(emotion=%s, %d bytes, %.2f s audio)",
            time.time() - started_at,
            emotion,
            len(audio_bytes),
            len(segment) / 1000.0,
        )
        return audio_bytes
    except Exception as exc:
        logger.exception("Ошибка локального синтеза Piper")
        raise HTTPException(
            status_code=500,
            detail="Не удалось синтезировать речь локальным Piper",
        ) from exc


@app.post(
    "/api/speak",
    summary="Озвучить текст локальным Piper с учётом эмоции",
)
async def speak(request: Request, payload: SpeakRequest) -> StreamingResponse:
    """Генерирует WAV 22050 Гц локальным Piper и возвращает аудиопоток."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Текст для озвучки пуст")

    voice = getattr(request.app.state, "piper_voice", None)
    if voice is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Локальная модель Piper TTS не загружена. "
                "Проверьте файлы backend/models/piper/ru_RU-irina-medium "
                "и перезапустите сервер."
            ),
        )

    emotion = _normalize_emotion(payload.emotion)
    audio_bytes = await asyncio.to_thread(
        _render_piper_audio,
        voice,
        text,
        emotion,
    )

    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="speech.wav"',
            "Content-Length": str(len(audio_bytes)),
            "Cache-Control": "no-store",
        },
    )


@app.post(
    "/api/transcribe",
    response_model=TranscriptionResponse,
    summary="Распознать речь локальным Whisper",
)
def transcribe(
    request: Request,
    file: UploadFile = File(..., description="Аудиофайл с записью голоса"),
) -> TranscriptionResponse:
    """Сохраняет аудио во временный файл и распознаёт его faster-whisper."""
    temp_path: Path | None = None
    normalized_path: Path | None = None

    try:
        suffix = _validate_upload(file, AUDIO_SUFFIXES)
        temp_path, _ = _save_upload(file, suffix)
        normalized_path = _convert_to_standard_wav(temp_path)
        text = _transcribe_path(request, normalized_path)
        return TranscriptionResponse(text=text)
    finally:
        file.file.close()
        for path in (temp_path, normalized_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Не удалось удалить временный файл %s",
                    path,
                    exc_info=True,
                )


@app.post(
    "/api/analyze_voice",
    response_model=EmotionResponse,
    summary="Распознать речь, определить эмоцию и ответить",
)
def analyze_voice(
    request: Request,
    file: UploadFile = File(..., description="Аудиофайл с записью голоса"),
    text: str = Form("", description="Готовый текст реплики (необязательно)"),
) -> EmotionResponse:
    """Анализирует голосовое сообщение целиком.

    Входной файл любого поддерживаемого формата сначала приводится
    к WAV 16 кГц/моно. Если текст не передан, запускается локальный
    Whisper, затем распознанный текст передаётся в Ollama с эмоцией.
    """
    temp_path: Path | None = None
    normalized_path: Path | None = None

    try:
        suffix = _validate_upload(file, AUDIO_SUFFIXES)
        temp_path, _ = _save_upload(file, suffix)
        normalized_path = _convert_to_standard_wav(temp_path)
        waveform = _load_waveform(normalized_path)

        recognized_text = text.strip()

        if not recognized_text:
            try:
                recognized_text = _transcribe_path(request, normalized_path)
            except HTTPException as exc:
                logger.error(
                    "Не удалось распознать речь в analyze_voice: %s",
                    exc.detail,
                )
                recognized_text = ""

        emotion, score = _predict_emotion(request, waveform)

        try:
            answer = _generate_answer(emotion, recognized_text)
        except HTTPException as exc:
            # Эмоцию всё равно показываем пользователю, даже если Ollama
            # не запущена. Ошибка остаётся в логах сервера.
            logger.error("LLM недоступна: %s", exc.detail)
            answer = ""

        logger.info(
            "analyze_voice: emotion=%s, score=%s, text=%d символов, "
            "answer=%d символов",
            emotion,
            score,
            len(recognized_text),
            len(answer),
        )

        return EmotionResponse(
            emotion=emotion,
            score=score,
            text=recognized_text,
            answer=answer,
        )

    finally:
        file.file.close()
        for path in (temp_path, normalized_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Не удалось удалить временный файл %s",
                    path,
                    exc_info=True,
                )
