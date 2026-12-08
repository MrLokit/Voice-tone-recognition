"""Автотест голосового сценария через Playwright и фейковый микрофон.

Требования:
- backend запущен на http://127.0.0.1:8000;
- frontend запущен на http://127.0.0.1:5500;
- установлен Google Chrome и Python-пакет playwright.

Запуск из корня проекта:
    .\\backend\\venv\\Scripts\\python.exe .\\backend\\tests\\browser_voice_check.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fake_mic_ru.wav"
RESULT_JSON = PROJECT_ROOT / "test-result.json"
SCREENSHOT = PROJECT_ROOT / "test-result.png"

FRONTEND_URL = "http://127.0.0.1:5500/"
ANALYZE_PATH = "/api/analyze_voice"
CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

# Перехватываем fetch страницы, чтобы проверить именно FormData и Blob,
# прочитать WAV-заголовок до отправки, а также поймать запрос/ответ /api/speak.
INIT_SCRIPT = r"""
(() => {
  window.__voiceUpload = null;
  window.__voiceUploadError = null;
  window.__speakRequest = null;
  window.__assistantTiming = {};

  const originalFetch = window.fetch.bind(window);

  function readWavHeader(buffer) {
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    return {
      riff: String.fromCharCode(...bytes.slice(0, 4)),
      wave: String.fromCharCode(...bytes.slice(8, 12)),
      audioFormat: view.getUint16(20, true),
      channels: view.getUint16(22, true),
      sampleRate: view.getUint32(24, true),
      bitsPerSample: view.getUint16(34, true),
    };
  }

  window.fetch = async (input, init) => {
    const url =
      typeof input === "string" ? input : (input && input.url) || "";
    const isSpeak = url.includes("/api/speak");

    try {
      if (init && init.body instanceof FormData) {
        const file = init.body.get("file");
        const info = {
          keys: Array.from(init.body.keys()),
          isBlob: file instanceof Blob,
          isFile: file instanceof File,
          size: file ? file.size : 0,
          type: file ? file.type : "",
          name: file ? file.name : "",
          sampleRate: null,
          channels: null,
          bitsPerSample: null,
          audioFormat: null,
          riff: null,
          wave: null,
        };

        if (file instanceof Blob && file.size >= 44) {
          const headerBuffer = await file.slice(0, 44).arrayBuffer();
          Object.assign(info, readWavHeader(headerBuffer));
        }

        window.__voiceUpload = info;
      }

      if (isSpeak && init && typeof init.body === "string") {
        window.__speakRequest = JSON.parse(init.body);
      }
    } catch (error) {
      window.__voiceUploadError = String(error);
    }

    return originalFetch(input, init);
  };
})();
"""


def find_browser() -> Path:
    for candidate in CHROME_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Не найден Chrome/Edge. Установите Google Chrome для запуска теста."
    )


def count_cyrillic_and_latin(text: str) -> tuple[int, int]:
    """Считает кириллические и латинские буквы для проверки языка ответа."""
    cyrillic = sum(
        1 for char in text if "А" <= char <= "я" or char in "Ёё"
    )
    latin = sum(
        1
        for char in text
        if "A" <= char <= "Z" or "a" <= char <= "z"
    )
    return cyrillic, latin


def parse_wav_header(data: bytes) -> dict[str, object]:
    """Разбирает первые 44 байта WAV-файла."""
    if len(data) < 44:
        return {}
    return {
        "riff": data[0:4].decode("ascii", errors="replace"),
        "wave": data[8:12].decode("ascii", errors="replace"),
        "audioFormat": int.from_bytes(data[20:22], "little"),
        "channels": int.from_bytes(data[22:24], "little"),
        "sampleRate": int.from_bytes(data[24:28], "little"),
        "bitsPerSample": int.from_bytes(data[34:36], "little"),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    browser_path = find_browser()
    if not FIXTURE.is_file():
        raise FileNotFoundError(f"Нет тестового аудиофайла: {FIXTURE}")

    result: dict[str, object] = {
        "passed": False,
        "errors": [],
        "url": FRONTEND_URL,
        "browser": str(browser_path),
        "fixture": str(FIXTURE),
        "console": [],
        "page_errors": [],
    }
    console_messages: list[dict[str, str]] = []
    page_errors: list[str] = []
    screenshot_saved = False

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(browser_path),
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={FIXTURE}",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 1000},
            permissions=["microphone"],
            locale="ru-RU",
        )
        page = context.new_page()
        page.add_init_script(INIT_SCRIPT)
        page.on(
            "console",
            lambda message: console_messages.append(
                {"type": message.type, "text": message.text}
            ),
        )
        page.on("pageerror", lambda error: page_errors.append(str(error)))

        speak_http_responses = []

        def track_speak_response(response) -> None:
            if "/api/speak" in response.url and response.request.method == "POST":
                speak_http_responses.append(response)

        page.on("response", track_speak_response)

        network_request: dict[str, object] = {}

        def inspect_analyze_request(route) -> None:
            """Перехватывает реальный сетевой запрос до отправки на сервер."""
            request = route.request
            if ANALYZE_PATH in request.url:
                body = request.post_data_buffer
                network_request.update(
                    {
                        "url": request.url,
                        "method": request.method,
                        "content_type": request.headers.get("content-type"),
                        "body_size": len(body) if body else 0,
                    }
                )
            route.continue_()

        context.route(f"**{ANALYZE_PATH}", inspect_analyze_request)

        try:
            page.goto(FRONTEND_URL, wait_until="domcontentloaded", timeout=30_000)
            page.wait_for_selector("#micButton:not([disabled])", timeout=20_000)
            page.wait_for_timeout(1_000)

            page.click("#micButton")
            page.wait_for_selector(
                '#micButton[aria-pressed="true"]',
                timeout=15_000,
            )
            result["recording_started"] = True

            # Слушаем «микрофон» 8 секунд: тестовая фраза длится ~7,4 с.
            page.wait_for_timeout(8_000)

            with page.expect_response(
                lambda response: ANALYZE_PATH in response.url,
                timeout=600_000,
            ) as response_info:
                # Кнопка постоянно анимируется во время записи, поэтому
                # Playwright не может дождаться её «стабильности».
                # force=True кликает по центру без этого ожидания.
                page.click("#micButton", force=True)

            response = response_info.value
            response_body = response.json()
            upload_info = page.evaluate("window.__voiceUpload")
            upload_error = page.evaluate("window.__voiceUploadError || null")

            request_body_size = int(network_request.get("body_size") or 0)
            if request_body_size <= 0:
                request_body = response.request.post_data_buffer
                request_body_size = len(request_body) if request_body else 0

            result.update(
                {
                    "http_status": response.status,
                    "network_request": network_request,
                    "request_body_size": request_body_size,
                    "upload": upload_info,
                    "upload_error": upload_error,
                    "response": response_body,
                }
            )

            answer = str(response_body.get("answer", "")).strip()
            if answer:
                page.wait_for_function(
                    """
                    (answerText) => Array.from(
                      document.querySelectorAll(".message__bubble")
                    ).some((element) => element.textContent.trim() === answerText)
                    """,
                    arg=answer,
                    timeout=30_000,
                )

            # Ждём, пока фронтенд получит WAV от Piper и начнёт воспроизведение.
            tts_wait_error: str | None = None
            try:
                page.wait_for_function(
                    """
                    () => {
                      const timing = window.__assistantTiming || {};
                      return Boolean(timing.ttsPlaying || timing.ttsError);
                    }
                    """,
                    timeout=120_000,
                )
            except Exception as exc:
                tts_wait_error = str(exc)

            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOT), full_page=True)
            screenshot_saved = True

            timing = page.evaluate("window.__assistantTiming || {}")
            speak_request = page.evaluate("window.__speakRequest || null")
            speak_response: dict[str, object] | None = None
            speak_response_error: str | None = None

            if speak_http_responses:
                try:
                    http_response = speak_http_responses[-1]
                    audio_body = http_response.body()
                    speak_response = {
                        "status": http_response.status,
                        "contentType": http_response.headers.get("content-type"),
                        "size": len(audio_body),
                        **parse_wav_header(audio_body),
                    }
                except Exception as exc:
                    speak_response_error = str(exc)
            else:
                speak_response_error = "Ответ /api/speak не перехвачен"

            result.update(
                {
                    "tts_request": speak_request,
                    "tts_response": speak_response,
                    "tts_response_error": speak_response_error,
                    "timing": timing,
                    "delay_to_tts_ms": (
                        timing.get("ttsPlayingAt", 0)
                        - timing.get("analyzeResponseAt", 0)
                        if timing.get("ttsPlayingAt")
                        and timing.get("analyzeResponseAt")
                        else None
                    ),
                }
            )

            errors: list[str] = []
            if response.status != 200:
                errors.append(f"HTTP {response.status}")
            if not upload_info:
                errors.append("FormData с полем file не перехвачена")
            else:
                if upload_info.get("keys") != ["file"]:
                    errors.append(
                        f"Ожидалось одно поле file, получено {upload_info.get('keys')}"
                    )
                if not upload_info.get("isBlob"):
                    errors.append("В FormData лежит не Blob")
                if not upload_info.get("isFile"):
                    errors.append("Blob не преобразовался в File")
                if int(upload_info.get("size") or 0) <= 0:
                    errors.append("Размер файла в FormData равен 0")
                if upload_info.get("type") != "audio/wav":
                    errors.append(
                        f"Неверный MIME-тип: {upload_info.get('type')}"
                    )
                if upload_info.get("riff") != "RIFF" or upload_info.get("wave") != "WAVE":
                    errors.append("Файл не является WAV (нет RIFF/WAVE)")
                if upload_info.get("audioFormat") != 1:
                    errors.append("WAV не в формате PCM")
                if upload_info.get("channels") != 1:
                    errors.append(
                        f"WAV не моно: {upload_info.get('channels')} каналов"
                    )
                if upload_info.get("sampleRate") != 16000:
                    errors.append(
                        f"WAV не 16 кГц: {upload_info.get('sampleRate')} Гц"
                    )
                if upload_info.get("bitsPerSample") != 16:
                    errors.append(
                        f"WAV не 16 bit: {upload_info.get('bitsPerSample')} bit"
                    )

            if request_body_size <= 0:
                errors.append("Тело запроса пустое")
            elif upload_info and request_body_size < int(
                upload_info.get("size") or 0
            ):
                errors.append(
                    "Размер сетевого тела меньше размера файла в FormData"
                )
            if not str(response_body.get("text", "")).strip():
                errors.append("Сервер вернул пустой text")
            if not str(response_body.get("answer", "")).strip():
                errors.append("Сервер вернул пустой answer")

            if answer:
                cyrillic, latin = count_cyrillic_and_latin(answer)
                if cyrillic == 0 or cyrillic <= latin:
                    errors.append(
                        "Ответ Ollama не на русском языке: "
                        f"кириллица={cyrillic}, латиница={latin}, "
                        f"текст={answer!r}"
                    )

            if tts_wait_error:
                errors.append(
                    "Озвучка не запустилась за 120 с: " + tts_wait_error
                )
            if not speak_request:
                errors.append("POST /api/speak не перехвачен")
            else:
                if speak_request.get("text") != answer:
                    errors.append(
                        "В /api/speak передан не тот текст ответа"
                    )
                if speak_request.get("emotion") != response_body.get("emotion"):
                    errors.append(
                        "В /api/speak передана эмоция, отличная от analyze_voice"
                    )

            if not speak_response:
                errors.append(
                    "Ответ /api/speak не перехвачен"
                    + (f": {speak_response_error}" if speak_response_error else "")
                )
            else:
                if speak_response.get("status") != 200:
                    errors.append(
                        f"/api/speak вернул HTTP {speak_response.get('status')}"
                    )
                if speak_response.get("contentType") != "audio/wav":
                    errors.append(
                        "Piper вернул не WAV: "
                        f"{speak_response.get('contentType')}"
                    )
                if int(speak_response.get("size") or 0) <= 0:
                    errors.append("Piper вернул пустой аудиофайл")
                if (
                    speak_response.get("riff") != "RIFF"
                    or speak_response.get("wave") != "WAVE"
                ):
                    errors.append("Аудио Piper не является WAV (нет RIFF/WAVE)")
                if speak_response.get("audioFormat") != 1:
                    errors.append("WAV Piper не в формате PCM")
                if speak_response.get("channels") != 1:
                    errors.append(
                        f"WAV Piper не моно: {speak_response.get('channels')}"
                    )
                if speak_response.get("sampleRate") != 22050:
                    errors.append(
                        "WAV Piper не 22050 Гц: "
                        f"{speak_response.get('sampleRate')}"
                    )
                if speak_response.get("bitsPerSample") != 16:
                    errors.append(
                        "WAV Piper не 16 bit: "
                        f"{speak_response.get('bitsPerSample')}"
                    )

            if timing.get("ttsError"):
                errors.append(
                    "Ошибка озвучки во фронтенде: "
                    f"{timing.get('ttsError')}"
                )
            if not timing.get("ttsPlaying"):
                errors.append("Аудио Piper не начало воспроизводиться")
            if not float(timing.get("ttsAudioDuration") or 0) > 0:
                errors.append("Неизвестна длительность воспроизводимого аудио")

            tts_duration_ms = timing.get("ttsDurationMs")
            if not isinstance(tts_duration_ms, (int, float)):
                errors.append("Нет замера времени генерации TTS")
            elif not 0 < tts_duration_ms < 1_000:
                errors.append(
                    "Генерация TTS заняла больше 1 с: "
                    f"{tts_duration_ms} мс"
                )

            delay_to_tts = result.get("delay_to_tts_ms")
            if not isinstance(delay_to_tts, (int, float)):
                errors.append("Нет замера задержки перед озвучкой")
            elif not 0 <= delay_to_tts < 1_000:
                errors.append(
                    "Задержка от ответа analyze_voice до старта аудио "
                    f"больше 1 с: {delay_to_tts:.0f} мс"
                )

            if not any(
                "FormData: file=Blob" in message["text"]
                for message in console_messages
            ):
                errors.append("В консоли нет сообщения с размером Blob")
            if not any(
                "TTS готово:" in message["text"]
                for message in console_messages
            ):
                errors.append("В консоли нет сообщения о готовности TTS")

            result["errors"] = errors
            result["passed"] = not errors
        except Exception:
            result["errors"] = [traceback.format_exc()]
            try:
                page.screenshot(path=str(SCREENSHOT), full_page=True)
                screenshot_saved = True
            except Exception:
                pass
        finally:
            result["console"] = console_messages
            result["page_errors"] = page_errors
            result["screenshot"] = str(SCREENSHOT) if screenshot_saved else None
            RESULT_JSON.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            browser.close()

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nScreenshot: {SCREENSHOT}")
    print(f"Result JSON: {RESULT_JSON}")
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
