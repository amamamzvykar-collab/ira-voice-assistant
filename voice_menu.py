# -*- coding: utf-8 -*-
"""Голосовая панель: голос -> Vosk (офлайн) -> Ollama (локальная модель) -> ответ в окошке поверх всех окон.

Запуск:  pythonw.exe voice_menu.py
Тест без окна:  python voice_menu.py --ask "Сколько будет два плюс два?"
"""
import base64
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / "config.json"

DEFAULT_CONFIG = {
    "ollama_url": "http://127.0.0.1:11434",
    "model": "qwen2.5vl:3b",
    "vosk_model": r"C:\ProgramData\VoiceMenu\vosk-model-small-ru-0.22",
    "input_device": None,
    "auto_stop_sec": 1.8,
    "system_prompt": (
        "Ты — голосовой помощник в маленькой панели поверх окон. "
        "Отвечай кратко и по делу на русском языке, 1–4 предложения, без markdown."
    ),
    "window_x": None,
    "window_y": None,
    "vision_model": "qwen2.5vl:3b",
    "screen_max_side": 1400,
    "vision_max_side": 1000,
    "dialog_follow_sec": 12.0,
    "dialog_silence_sec": 2.0,
    "auto_collapse_sec": 5.0,
    "always_screen": True,
    "screen_triggers": [
        "на экране", "на рабочем столе", "на рабочем", "скриншот", "скрин", "скриншотик",
        "посмотри", "глянь", "что показано", "что видно", "что открыто", "что на картинке",
        "что тут", "что там", "что нарисовано", "что за окно", "что там на", "видишь",
        "покажи экран", "посмотри на экран", "на экране",
    ],
    "agent_model": "qwen3-vl:4b",
    "agent_max_steps": 10,
    "action_triggers": [
        "нажм", "клик", "щелк", "перемест", "подвин", "напиш", "напечата", "введ", "набер",
        "откр", "запуст", "прокрут", "пролист", "полиста", "перетащ", "выдели", "скопир",
        "встав", "закр", "сверн", "разверн", "переключ", "заполни", "выбери", "поставь", "удали",
        "найди", "найти", "поищ", "файл", "папк", "документ", "прочита", "погод", "озвуч",
        "вслух", "скажи", "громкост", "громче", "тише", "пауза", "трек", "музык", "заблокир",
        "буфер", "который час", "сколько времени", "место на диске", "недавн", "систем",
        "мышк", "курсор", "кнопк", "наведи", "двойн", "правой кнопкой", "правую кнопку",
    ],
    "wake_word": "ира",
    "wake_variants": ["ира", "ире", "иру", "иры"],
    "wake_enabled": True,
    "wake_wait_sec": 8.0,
    "stt_engine": "sherpa",
    "sherpa_model_dir": r"C:\ProgramData\VoiceMenu\sherpa-onnx-zipformer-ru-int8-2025-04-20",
    "tts_enabled": True,
    "tts_engine": "silero",
    "tts_speaker": "baya",
    "tts_rate": 6,
    "tts_volume": 0,
    "tts_max_speakers": 3,
    "tts_silero_dir": r"C:\ProgramData\VoiceMenu\silero",
    "tts_sapi_voice": "Microsoft Irina Desktop",
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# --- память общения: профиль, факты и последний разговор ----------------------
MEMORY_FILE = APP_DIR / "memory.json"


def load_memory():
    mem = {"profile": {}, "facts": [], "history": []}
    try:
        if MEMORY_FILE.exists():
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if isinstance(data.get("profile"), dict):
                    mem["profile"].update(data["profile"])
                if isinstance(data.get("facts"), list):
                    mem["facts"] = data["facts"][-50:]
                if isinstance(data.get("history"), list):
                    mem["history"] = [m for m in data["history"][-16:]
                                      if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                                      and isinstance(m.get("content"), str)]
    except Exception:
        pass
    return mem


def save_memory(mem):
    try:
        data = {
            "profile": mem.get("profile") or {},
            "facts": (mem.get("facts") or [])[-50:],
            "history": (mem.get("history") or [])[-16:],
        }
        MEMORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def memory_text(mem):
    parts = []
    prof = (mem or {}).get("profile") or {}
    if prof.get("name"):
        parts.append("Пользователя зовут %s." % prof["name"])
    if prof.get("from"):
        parts.append("Он из %s." % prof["from"])
    facts = (mem or {}).get("facts") or []
    if facts:
        parts.append("Запомненные факты: " + "; ".join(str(f) for f in facts[-20:]) + ".")
    return " ".join(parts)


def grab_screen(path, max_side=1400):
    """Делает скриншот экрана, уменьшает до max_side по большей стороне и сохраняет PNG."""
    from PIL import ImageGrab
    img = ImageGrab.grab(all_screens=True)
    w, h = img.size
    if max(w, h) > max_side:
        k = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * k)), max(1, int(h * k))))
    img.save(path, "PNG")
    return path


def needs_screen(text, cfg):
    t = (text or "").lower().replace("ё", "е")
    return any(tr in t for tr in cfg.get("screen_triggers", DEFAULT_CONFIG["screen_triggers"]))


def needs_action(text, cfg):
    import re as _re2
    t = (text or "").lower().replace("ё", "е")
    for tr in cfg.get("action_triggers", DEFAULT_CONFIG["action_triggers"]):
        if tr == "скажи":
            # «скажи» как отдельное слово; «расскажи», «подскажи» — это не команда агенту
            if _re2.search(r"(?<![a-zа-яё])скажи", t):
                return True
        elif tr in t:
            return True
    return False


def _wake_find(text, variants):
    """Ищет слово-обращение в распознанном тексте. Возвращает (найдено, текст команды после него)."""
    words = (text or "").lower().replace("ё", "е").split()
    variants = set(str(w).lower() for w in variants)
    for i, w in enumerate(words):
        if w.strip(".,!?;:") in variants:
            return True, " ".join(words[i + 1:]).strip()
    return False, ""


# слова-команды для остановки речи: «Ира стоп», «стоп», «хватит» и т. п.
_STOP_SHORT = {"стоп", "хватит", "замолчи", "помолчи", "прекрати", "перестань", "заткнись"}
_STOP_ANY = _STOP_SHORT | {"тихо", "достаточно"}


def _is_stop_phrase(text, variants):
    """Распознанный текст — это команда остановить озвучку («Ира стоп», «стоп», «хватит»)."""
    words = [w.strip(".,!?;:—-–\"'«»") for w in (text or "").lower().replace("ё", "е").split()]
    words = [w for w in words if w]
    if not words:
        return False
    if len(words) <= 2 and any(w in _STOP_SHORT for w in words):
        return True
    variants = set(str(w).lower() for w in variants)
    for i, w in enumerate(words):
        if w in variants:
            near = words[i + 1:i + 3] + words[max(0, i - 2):i]
            if any(x in _STOP_ANY for x in near):
                return True
    return False


# --- озвучка ответов ---------------------------------------------------------
# Поток-воркер: синтез + воспроизведение по предложениям (чтобы голос звучал
# сразу, ещё пока модель дописывает ответ). Воспроизведение — через winsound
# (стандартное устройство Windows, тот же путь, что у SAPI), чтобы звук точно
# шёл туда же, куда шёл голос Ирины.
_TTS = {
    "model": None,
    "load_tried": False,
    "speaking": False,
    "gen": 0,            # поколение: старые элементы очереди выбрасываются
    "queue": queue.Queue(),
    "worker": None,
    "on_state": None,    # callback(busy) — вызывается из потока воркера
    "lock": threading.Lock(),
    "play": None,        # эталон играющего звука {ref: float32 16кГц} для эхоподавления
}


def _tts_split(buf):
    """Вырезает из буфера законченные предложения для озвучки.
    Возвращает (список предложений, остаток). Короткие реплики вроде «Да.»
    приклеиваются к следующему предложению."""
    import re as _re
    sents = []
    cut_from = 0
    for m in _re.finditer(r"[.!?…]+[\"»\)\]]*(?=\s|$)", buf):
        cand = buf[cut_from:m.end()].strip()
        if len(cand) >= 8:
            sents.append(cand)
            cut_from = m.end()
    rest = buf[cut_from:].lstrip()
    if len(rest) > 200:
        cut = rest.rfind(" ", 0, 200)
        if cut > 0:
            sents.append(rest[:cut].strip())
            rest = rest[cut:].lstrip()
    return sents, rest


def _tts_clean(text):
    import re as _re
    t = str(text or "")
    t = _re.sub(r"```.*?```", " ", t, flags=_re.S)
    t = _re.sub(r"[`*_#>|]+", " ", t)
    t = _re.sub(r"https?://\S+", "ссылка", t)
    return " ".join(t.split())


def _load_silero(cfg):
    if _TTS["model"] is not None:
        return _TTS["model"]
    with _TTS["lock"]:
        if _TTS["model"] is not None:
            return _TTS["model"]
        if _TTS["load_tried"]:
            return None
        _TTS["load_tried"] = True
        try:
            import torch
            try:
                torch.set_num_threads(8)
            except Exception:
                pass
            from pathlib import Path as _P
            d = cfg.get("tts_silero_dir") or r"C:\ProgramData\VoiceMenu\silero"
            if not (_P(d) / "src" / "silero" / "model" / "v4_ru.pt").exists():
                return None
            model, _ = torch.hub.load(repo_or_dir=d, model="silero_tts",
                                      language="ru", speaker="v4_ru", source="local")
            try:
                model.to("cpu")
            except Exception:
                pass
            _TTS["model"] = model
            return model
        except Exception:
            return None


def _wav_bytes(data, sr):
    """float32 [-1,1] -> WAV в памяти (PCM 16 бит, моно)."""
    import io
    import wave
    import numpy as _np
    arr = _np.asarray(data, dtype="float32")
    pcm = (arr * 32767.0).clip(-32768, 32767).astype("<i2")
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(int(sr))
    w.writeframes(pcm.tobytes())
    w.close()
    return buf.getvalue()


def _play_win(pcm_bytes):
    """Блокирующее воспроизведение WAV через стандартное устройство Windows."""
    import winsound
    winsound.PlaySound(pcm_bytes, winsound.SND_MEMORY | winsound.SND_NODEFAULT)


def _play_audio(data, sr):
    """Проигрывает массив float32 через sounddevice (его можно прервать через sd.stop()).
    На время воспроизведения публикует эталон в 16 кГц (_TTS["play"]) — по нему
    распознавание «Ира стоп» вычитает голос Иры из микрофона (эхоподавление).
    Если sd.play не сработал — резервно через winsound. Возвращает True, если звук проигран."""
    try:
        import numpy as _np
        arr = _np.asarray(data, dtype="float32")
        if int(sr) != 16000 and len(arr) > 1:
            n = max(1, int(round(len(arr) * 16000.0 / float(sr))))
            ref16 = _np.interp(_np.linspace(0, len(arr) - 1, n), _np.arange(len(arr)), arr).astype("float32")
        else:
            ref16 = arr
        _TTS["play"] = {"ref": ref16, "t0": time.time()}
    except Exception:
        _TTS["play"] = None
    try:
        import sounddevice as _sd
        _sd.play(data, sr)
        _sd.wait()
        return True
    except Exception:
        try:
            _play_win(_wav_bytes(data, sr))
            return True
        except Exception:
            return False
    finally:
        try:
            _TTS["play"] = None
        except Exception:
            pass


def _speak_sapi(text, cfg):
    import subprocess
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    ps = ("Add-Type -AssemblyName System.Speech; "
          "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.Rate={int(cfg.get('tts_rate', 0) or 0)}; "
          f"$s.Volume={100 + float(cfg.get('tts_volume', 0) or 0)}; "
          f"$s.SelectVoice('{cfg.get('tts_sapi_voice', 'Microsoft Irina Desktop')}') ; "
          "$s.SetOutputToDefaultAudioDevice(); "
          f"$s.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}')))")
    ps = ps.replace("') ;", "');")
    p = subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                         creationflags=0x08000000)
    p.wait()


def tts_interrupt():
    """Мгновенно останавливает озвучку и выбрасывает оставшиеся фразы из очереди."""
    _TTS["gen"] += 1
    _TTS["speaking"] = False
    try:
        import sounddevice as _sd
        _sd.stop()
    except Exception:
        pass


def _tts_worker():
    while True:
        gen, text, cfg = _TTS["queue"].get()
        if gen != _TTS["gen"]:
            continue  # устарело (новый вопрос или прервано)
        clean = _tts_clean(text)
        if not clean:
            continue
        sr = 48000
        data = None
        model = _load_silero(cfg) if str(cfg.get("tts_engine", "silero")).lower() == "silero" else None
        if model is not None:
            try:
                rate = float(cfg.get("tts_rate", 0) or 0)
                speed = max(0.7, min(1.4, 1.0 + rate / 40.0))
                audio = model.apply_tts(text=clean, speaker=cfg.get("tts_speaker", "baya"),
                                        sample_rate=sr, put_accent=True, put_yo=True)
                if isinstance(audio, tuple):
                    audio = audio[0]
                data = audio.numpy()
                if abs(speed - 1.0) > 0.01:
                    import numpy as _np
                    n = max(1, int(len(data) / speed))
                    data = _np.interp(_np.linspace(0, len(data) - 1, n),
                                      _np.arange(len(data)), data).astype("float32")
            except Exception:
                data = None
        if gen != _TTS["gen"]:
            continue
        cb = _TTS.get("on_state")
        _TTS["speaking"] = True
        if cb:
            try:
                cb(True)
            except Exception:
                pass
        try:
            if data is not None:
                _play_audio(data, sr)
            else:
                _speak_sapi(clean, cfg)
        except Exception:
            pass
        finally:
            # говорим «занято» только пока в очереди есть ещё текст и нас не прервали
            if gen == _TTS["gen"] and _TTS["queue"].empty():
                _TTS["speaking"] = False
                if cb:
                    try:
                        cb(False)
                    except Exception:
                        pass


def tts_enqueue(text, cfg=None):
    clean = _tts_clean(text)
    if not clean:
        return
    cfg = cfg or load_config()
    if _TTS["worker"] is None or not _TTS["worker"].is_alive():
        _TTS["worker"] = threading.Thread(target=_tts_worker, daemon=True)
        _TTS["worker"].start()
    _TTS["queue"].put((_TTS["gen"], clean, cfg))


def tts_preload(cfg):
    """Фоновая загрузка модели Silero, чтобы первые слова звучали быстрее."""
    threading.Thread(target=_load_silero, args=(cfg,), daemon=True).start()


def speak_text(text, cfg, interrupt=True, on_state=None):
    """Совместимая обёртка: озвучить текст через очередь (не блокирует)."""
    if interrupt:
        tts_interrupt()
    if on_state is not None:
        _TTS["on_state"] = on_state
    tts_enqueue(text, cfg)


def _screen_size():
    try:
        import pyautogui
        return pyautogui.size()
    except Exception:
        from PIL import ImageGrab
        return ImageGrab.grab().size


# --- распознавание речи (sherpa-onnx, zipformer-ru) ---------------------------
_STT = {"model": None, "tried": False, "lock": threading.Lock()}


def _sherpa_model_dir(cfg):
    return str(cfg.get("sherpa_model_dir")
               or r"C:\ProgramData\VoiceMenu\sherpa-onnx-zipformer-ru-int8-2025-04-20")


def load_sherpa(cfg):
    if _STT["model"] is not None:
        return _STT["model"]
    with _STT["lock"]:
        if _STT["model"] is not None:
            return _STT["model"]
        if _STT["tried"]:
            return None
        _STT["tried"] = True
        try:
            import sherpa_onnx
            d = _sherpa_model_dir(cfg)
            need = ["encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"]
            if not all(os.path.exists(os.path.join(d, n)) for n in need):
                return None
            model = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=os.path.join(d, "encoder.int8.onnx"),
                decoder=os.path.join(d, "decoder.onnx"),
                joiner=os.path.join(d, "joiner.int8.onnx"),
                tokens=os.path.join(d, "tokens.txt"),
                num_threads=8, sample_rate=16000, feature_dim=80,
                decoding_method="modified_beam_search", max_active_paths=4,
                provider="cpu",
            )
            _STT["model"] = model
            return model
        except Exception:
            return None


def sherpa_transcribe(pcm16, cfg, sr=16000):
    """Распознать записанный PCM (int16, 16 кГц, моно). None — если модель недоступна."""
    model = load_sherpa(cfg)
    if model is None or not pcm16:
        return None
    try:
        import numpy as _np
        x = _np.frombuffer(pcm16, dtype=_np.int16).astype("float32") / 32768.0
        if len(x) < int(sr * 0.2):
            return ""
        s = model.create_stream()
        s.accept_waveform(sr, x)
        model.decode_stream(s)
        return (s.result.text or "").strip()
    except Exception:
        return None


def refine_speech(pcm16, cfg, variants, fallback=""):
    """Уточняет текст голосовой команды через sherpa-onnx (точнее Vosk small).
    Если модель недоступна или текст пуст — возвращает fallback."""
    try:
        raw = pcm16 if isinstance(pcm16, (bytes, bytearray)) else bytes(pcm16)
        if len(raw) < 6400:
            return fallback
        txt = sherpa_transcribe(raw, cfg)
        if not txt:
            return fallback
        txt = " ".join(txt.replace("ё", "е").split())
        vset = set(str(v).lower().replace("ё", "е") for v in (variants or []))
        words = txt.split()
        for i, w in enumerate(words):
            if w.strip(".,!?;:").lower() in vset:
                rest = " ".join(words[i + 1:]).strip()
                return rest if rest else fallback
        return txt or fallback
    except Exception:
        return fallback


# --- «умные» быстрые помощники: фото, папки -----------------------------------
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
_GUI_HOOKS = {"photo": None, "cursor": None}


def _cursor_cmd(kind, data=None):
    """Сообщает интерфейсу о действии мыши (показать/двигать/клик/перетащить/колесо/скрыть)."""
    cb = _GUI_HOOKS.get("cursor")
    if cb:
        try:
            cb(kind, data)
        except Exception:
            pass

_RU_ENDINGS = ("ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ах", "ях",
               "ов", "ев", "ей", "ом", "ем", "ой", "ую", "юю", "ая", "яя", "ое", "ее",
               "ые", "ие", "ий", "ый", "а", "я", "у", "ю", "е", "ы", "и", "о", "ь")


def _stem(word):
    w = str(word or "").lower().replace("ё", "е").strip(" .,!?:;\"'")
    for e in _RU_ENDINGS:
        if w.endswith(e) and len(w) - len(e) >= 3:
            return w[:-len(e)]
    return w


def _photo_stems(subject):
    """Слова для поиска по имени файла: основы слов запроса + русские синонимы."""
    words = [w for w in (subject or "").lower().replace("ё", "е").split() if w]
    out = set()
    for w in words:
        s = _stem(w)
        if len(s) >= 3:
            out.add(s)
    if any(s.startswith(("кот", "кош")) for s in out):
        out |= {"кот", "кошк"}
    if any(s.startswith(("собак", "щен")) or s == "пес" for s in out):
        out |= {"собак", "щен"}
    return out


def find_photo_local(subject, time_budget=1.5):
    stems = _photo_stems(subject)
    if not stems:
        return None
    home = _home()
    roots = [os.path.join(home, d) for d in ("Pictures", "Desktop", "Downloads")]
    cands = []
    for p in _iter_files(roots, exts=PHOTO_EXTS, time_budget=time_budget):
        low = p.lower().replace("ё", "е")
        if any(st in low for st in stems):
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            if sz >= 4000:
                cands.append((sz, p))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


def _http_get(url, **kw):
    import requests
    hdr = {"User-Agent": "VoiceMenuIra/1.0 (Windows desktop voice assistant)"}
    kw.setdefault("timeout", 15)
    return requests.get(url, headers=hdr, **kw)


def _yandex_image_urls(subject, timeout=12):
    """Ссылки на картинки из выдачи Яндекс.Картинок (JSON внутри HTML-страницы)."""
    import html as _html
    import re as _re
    import requests
    hdr = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept-Language": "ru-RU,ru;q=0.9",
    }
    r = requests.get("https://yandex.ru/images/search", params={"text": subject},
                     headers=hdr, timeout=timeout)
    if r.status_code != 200:
        return []
    h = _html.unescape(r.text)
    urls = _re.findall(r'"origUrl":"(https?://[^"]+)"', h)
    urls2 = _re.findall(r'"img_href":"(https?://[^"]+)"', h)
    out = []
    for u in urls + urls2:
        if u not in out:
            out.append(u)
    return out


_BAD_IMG_HOSTS = ("magnific.com", "shutterstock", "depositphotos", "istockphoto", "gettyimages",
                  "dreamstime", "123rf", "alamy", "freepik", "vecteezy", "stock.adobe")


def fetch_photo_web(subject):
    """Находит фото в интернете по любому запросу: коты — TheCatAPI, затем Яндекс.Картинки,
    Википедия, Openverse, Wikimedia Commons, cataas (для котов)."""
    low = (subject or "").lower().replace("ё", "е")
    stems = _photo_stems(subject)
    is_cat = ("кот" in low or "кош" in low
              or any(s.startswith(("кот", "кош")) or s in ("kitt", "kitten", "cat") for s in stems))
    cache = APP_DIR / "photo-cache"
    cache.mkdir(exist_ok=True)
    slug = "".join(ch for ch in low if ch.isalnum() or ch == "-")[:20] or "photo"
    stamp = str(int(time.time()))

    def _download(url, timeout=12):
        try:
            r = _http_get(url, timeout=timeout)
            if r.status_code != 200:
                return None
            ct = str(r.headers.get("content-type") or "").lower()
            if "image" not in ct:
                return None
            data = r.content
            if len(data) < 5000:
                return None
            ext = ".jpg"
            for e, key in ((".png", "png"), (".webp", "webp"), (".gif", "gif")):
                if key in ct:
                    ext = e
                    break
            path = cache / f"{slug}-{stamp}{ext}"
            path.write_bytes(data)
            return str(path)
        except Exception:
            return None

    # 1. Коты — TheCatAPI (быстро и качественно)
    if is_cat:
        try:
            r = _http_get("https://api.thecatapi.com/v1/images/search?limit=5&size=full", timeout=12)
            for item in (r.json() or []):
                u = item.get("url")
                if u:
                    p = _download(u)
                    if p:
                        return p
        except Exception:
            pass

    # 2. Яндекс.Картинки — любые запросы, в том числе на русском
    try:
        for u in _yandex_image_urls(subject):
            low_u = u.lower()
            if any(b in low_u for b in _BAD_IMG_HOSTS):
                continue
            p = _download(u, timeout=8)
            if p:
                return p
    except Exception:
        pass

    # 3. Википедия (pageimages) — быстрый и точный поиск по любым темам, включая русские
    try:
        r = _http_get("https://ru.wikipedia.org/w/api.php", timeout=10, params={
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": subject or "природа", "gsrlimit": 6,
            "prop": "pageimages", "piprop": "original|thumbnail", "pithumbsize": 1600,
        })
        if r.status_code == 200:
            pages = ((r.json().get("query") or {}).get("pages") or {})
            ranked = sorted(pages.values(), key=lambda p: int(p.get("index", 999)))
            for p in ranked[:5]:
                cands = []
                orig = (p.get("original") or {})
                th = (p.get("thumbnail") or {})
                if orig.get("source"):
                    cands.append(orig["source"])
                if th.get("source"):
                    cands.append(th["source"])
                for u in cands:
                    path = _download(u)
                    if path:
                        return path
    except Exception:
        pass

    # 3. Openverse — общий поиск по любым темам (понимает и русские запросы)
    try:
        r = _http_get("https://api.openverse.org/v1/images/",
                      params={"q": subject or "природа", "page_size": 12}, timeout=15)
        if r.status_code == 200:
            res = (r.json() or {}).get("results") or []

            def _score(x):
                w = x.get("width") or 0
                h = x.get("height") or 0
                s = 0
                if w and h:
                    ar = w / float(h)
                    if 0.75 <= ar <= 2.2:
                        s += 2
                    if w >= 600:
                        s += 1
                if x.get("url"):
                    s += 1
                return -s

            for x in sorted(res, key=_score)[:5]:
                for u in (x.get("url"), x.get("thumbnail")):
                    if u:
                        p = _download(u)
                        if p:
                            return p
    except Exception:
        pass

    # 3. Wikimedia Commons (иногда медленный, но даёт точные совпадения)
    try:
        params = {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": "filetype:bitmap " + (subject or "природа"),
            "gsrnamespace": 6, "prop": "imageinfo",
            "iiprop": "url|mime", "iiurlwidth": 1600, "gsrlimit": 10,
        }
        r = _http_get("https://commons.wikimedia.org/w/api.php", params=params, timeout=7)
        pages = ((r.json().get("query") or {}).get("pages") or {})
        cands = []
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            u = ii.get("thumburl") or ii.get("url")
            mime = str(ii.get("mime") or "")
            if u and ("image/jpeg" in mime or "image/png" in mime or "image/webp" in mime):
                cands.append((int(p.get("index", 999)), u))
        cands.sort()
        for _, u in cands[:4]:
            p = _download(u)
            if p:
                return p
    except Exception:
        pass

    # 4. Запасной вариант для котов
    if is_cat:
        p = _download("https://cataas.com/cat?width=1200")
        if p:
            return p
    return None


def create_desktop_folder(name):
    desktop = Path(os.environ.get("USERPROFILE") or _home()) / "Desktop"
    p = Path(str(desktop)) / name
    if p.exists():
        return None, str(p)
    p.mkdir(parents=True, exist_ok=True)
    return str(p), None


# --- музыка / видео / гифки ----------------------------------------------------
def yt_search(query, n=6):
    """Поиск на YouTube через yt-dlp (без скачивания). Список dict: title, url, id, duration, channel."""
    try:
        import yt_dlp
    except Exception:
        return []
    opts = {"quiet": True, "no_warnings": True, "skip_download": True,
            "extract_flat": True, "noplaylist": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    except Exception:
        return []
    out = []
    for e in (info or {}).get("entries") or []:
        if not e:
            continue
        vid = e.get("id") or ""
        url = e.get("webpage_url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
        if not url:
            continue
        out.append({"id": vid, "title": e.get("title") or "", "url": url,
                    "duration": e.get("duration") or 0,
                    "channel": e.get("channel") or e.get("uploader") or ""})
    return out


def yt_pick(results, prefer_music=True):
    """Выбирает из результатов поиска самый подходящий ролик (по длительности/названию)."""
    best, best_score = None, None
    for i, r in enumerate(results or []):
        url = r.get("url") or ""
        if not url or "youtube.com/channel" in url or "youtube.com/@" in url or "youtube.com/playlist" in url:
            continue
        d = r.get("duration") or 0
        t = (r.get("title") or "").lower()
        s = 0
        if prefer_music:
            if 30 <= d <= 600:
                s += 3
            elif 600 < d <= 1800:
                s += 2
            elif 0 < d < 30:
                s -= 2
            elif d > 3600:
                s -= 1
            if any(k in t for k in ("official", "официальный", "клип", "lyrics", "text", "audio", "song", "music", "track", "премьера")):
                s += 1
            if any(k in t for k in ("mix", "микс", "compilation", "сборник", "1 hour", "час", "loop")):
                s -= 1
        else:
            if d > 0:
                s += 1
        score = (s, -i)
        if best_score is None or score > best_score:
            best_score, best = score, r
    if best is None and results:
        best = results[0]
    return best


def fetch_gif_web(subject):
    """Скачивает гифку по запросу из выдачи Яндекс.Картинок (в основном Tenor)."""
    q = (subject or "").strip() or "смешная"
    query = q if "гифк" in q.lower() else (q + " гифка")
    try:
        urls = _yandex_image_urls(query)
    except Exception:
        urls = []
    gifs = [u for u in urls if ".gif" in u.lower()]
    if not gifs:
        gifs = [u for u in urls if "tenor.com" in u.lower()]
    cache = APP_DIR / "photo-cache"
    cache.mkdir(exist_ok=True)
    slug = "".join(ch for ch in q.lower() if ch.isalnum() or ch == "-")[:20] or "gif"
    stamp = str(int(time.time()))
    for u in gifs[:6]:
        try:
            r = _http_get(u, timeout=10)
            if r.status_code != 200:
                continue
            ct = str(r.headers.get("content-type") or "").lower()
            data = r.content
            if "image" not in ct and not u.lower().split("?")[0].endswith(".gif"):
                continue
            if len(data) < 5000:
                continue
            path = cache / f"{slug}-gif-{stamp}.gif"
            path.write_bytes(data)
            return str(path)
        except Exception:
            continue
    return None


# --- веб-поиск (Google через headless Edge/Chrome) -----------------------------
_HEADLESS_BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def _find_headless_browser():
    for p in _HEADLESS_BROWSERS:
        if os.path.exists(p):
            return p
    return None


def google_search_html(query, timeout=45):
    """DOM страницы результатов Google через headless-браузер (Edge/Chrome)."""
    import subprocess
    import tempfile
    import urllib.parse
    browser = _find_headless_browser()
    if not browser:
        return ""
    profile = os.path.join(tempfile.gettempdir(), "ira_headless_profile")
    try:
        os.makedirs(profile, exist_ok=True)
    except Exception:
        pass
    url = "https://www.google.com/search?hl=ru&udm=14&q=" + urllib.parse.quote(query)
    cmd = [browser, "--headless=new", "--disable-gpu", "--disable-extensions", "--no-first-run",
           "--virtual-time-budget=9000", f"--user-data-dir={profile}", "--dump-dom", url]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return p.stdout.decode("utf-8", "ignore")
    except Exception:
        return ""


def parse_google_results(dom, limit=8):
    """Заголовки/ссылки/сниппеты из DOM выдачи Google."""
    import html as _html
    import re
    results = []
    anchors = list(re.finditer(r'<a\b[^>]*\bjsname="UWckNb"[^>]*>', dom))
    for i, m in enumerate(anchors):
        tag = m.group(0)
        hm = re.search(r'href="([^"]+)"', tag)
        if not hm:
            continue
        url = _html.unescape(hm.group(1))
        if not (url.startswith("http") or url.startswith("/goto")):
            continue
        end = anchors[i + 1].start() if i + 1 < len(anchors) else min(len(dom), m.end() + 5000)
        block = dom[m.end():end]
        h3 = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)
        title = _html.unescape(re.sub(r"<[^>]+>", " ", h3.group(1))).strip() if h3 else ""
        title = " ".join(title.split())
        if not title:
            continue
        sn = ""
        sm = re.search(r'<div[^>]*class="[^"]*(?:VwiC3b|IsZvec|s3v9rd|lEBKkf)[^"]*"[^>]*>(.*?)</div>', block, re.S)
        if sm:
            sn = " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", sm.group(1))).split())
        results.append({"title": title, "url": url, "snippet": sn[:300]})
    seen, out = set(), []
    for r in results:
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        out.append(r)
        if len(out) >= limit:
            break
    return out


def _resolve_google_link(href, session):
    import requests
    if href.startswith("http"):
        return href
    try:
        r = session.get("https://www.google.com" + href, allow_redirects=False, timeout=10)
        loc = r.headers.get("location") or ""
        if loc.startswith("http"):
            return loc
    except Exception:
        pass
    return ""


def web_search(query, limit=5):
    """Поиск в Google (headless Edge). Возвращает [{title, url, snippet}]."""
    import requests
    dom = google_search_html(query)
    if not dom:
        return []
    raw = parse_google_results(dom, limit=limit + 4)
    if not raw:
        return []
    sess = requests.Session()
    sess.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept-Language": "ru-RU,ru;q=0.9",
    })
    try:
        sess.get("https://www.google.com/", timeout=8)
    except Exception:
        pass
    out, seen = [], set()
    for r in raw:
        u = _resolve_google_link(r["url"], sess)
        if not u or u in seen:
            continue
        seen.add(u)
        out.append({"title": r["title"], "url": u, "snippet": r.get("snippet", "")})
        if len(out) >= limit:
            break
    return out


def pick_best_result(results, query=""):
    """Выбирает лучший вариант: приоритет «скачать/download/официальный сайт», без явного мусора."""
    if not results:
        return None
    q = (query or "").lower()
    best, best_score = None, None
    for i, r in enumerate(results):
        t = ((r.get("title") or "") + " " + (r.get("snippet") or "")).lower()
        u = (r.get("url") or "").lower()
        s = 0
        if any(k in t for k in ("скачать", "download", "бесплатно", "официальный сайт", "official")):
            s += 2
        if "скачать" in q or "download" in q:
            if "скачать" in t or "download" in t:
                s += 2
            if "торрент" in t or "torrent" in t:
                s += 1
        if any(k in u for k in ("youtube.com", "vk.com/video", "rutube", "dzen.ru", "zen.yandex")):
            s -= 1
        if any(k in u for k in ("play.google.com",)) and ("пк" in q or "pc" in q or "windows" in q or "компьютер" in q):
            s -= 2
        score = (s, -i)
        if best_score is None or score > best_score:
            best_score, best = score, r
    return best or results[0]


# --- инструменты управления компьютером (function calling) --------------------
ACTION_TOOLS = [
    {"type": "function", "function": {
        "name": "move_mouse",
        "description": "Переместить курсор мыши в точку (x, y) на скриншоте.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]}}},
    {"type": "function", "function": {
        "name": "click",
        "description": "Клик мышью в точке (x, y) скриншота. button: 'left' — левая кнопка (нажать, выбрать, открыть), 'right' — правая кнопка (открыть контекстное меню), 'middle' — средняя. clicks: 1 — один клик, 2 — двойной клик (открыть файл, папку, ярлык, выделить слово). Если x, y не указаны — клик в текущей позиции курсора.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"},
            "button": {"type": "string"}, "clicks": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "type_text",
        "description": "Напечатать текст с клавиатуры в активном окне (русский и английский).",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "press_key",
        "description": "Нажать клавишу или комбинацию, например: enter, tab, esc, backspace, ctrl+c, ctrl+v, alt+tab, win+r, win+d.",
        "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}}},
    {"type": "function", "function": {
        "name": "scroll",
        "description": "Прокрутить колесо мыши: положительное число — вверх, отрицательное — вниз. Можно указать x, y — над каким местом крутить колесо (по умолчанию — где сейчас курсор).",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "integer"}, "x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["amount"]}}},
    {"type": "function", "function": {
        "name": "drag",
        "description": "Перетащить мышью из точки (x1, y1) в точку (x2, y2) скриншота: выделить область, перенести файл или окно, потянуть ползунок. button: 'left' (по умолчанию) или 'right'. duration — длительность в секундах (по умолчанию 0.5).",
        "parameters": {"type": "object", "properties": {
            "x1": {"type": "integer"}, "y1": {"type": "integer"},
            "x2": {"type": "integer"}, "y2": {"type": "integer"},
            "button": {"type": "string"}, "duration": {"type": "number"}},
            "required": ["x1", "y1", "x2", "y2"]}}},
    {"type": "function", "function": {
        "name": "wait",
        "description": "Подождать указанное число секунд.",
        "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]}}},
    {"type": "function", "function": {
        "name": "launch",
        "description": "Запустить программу, файл или веб-адрес, например notepad, calc, mspaint или https://...",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}},
    {"type": "function", "function": {
        "name": "find_files",
        "description": "Найти файлы на компьютере по части имени или маске (например 'договор', '*.pdf'). Ищет на рабочем столе, в документах, загрузках, изображениях, музыке и видео. Можно указать folder — конкретную папку.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "folder": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "Показать содержимое папки (файлы и папки). Без path — папка пользователя.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Прочитать текстовый файл (txt, md, csv, json, log, docx и др.) по полному пути.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "max_chars": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search_in_files",
        "description": "Найти файлы, внутри которых встречается заданный текст (по рабочему столу, документам, загрузкам).",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "folder": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "recent_files",
        "description": "Показать недавно изменённые файлы (рабочий стол, документы, загрузки).",
        "parameters": {"type": "object", "properties": {"count": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "say",
        "description": "Произнести текст вслух голосом Ирины (озвучка).",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "weather",
        "description": "Узнать текущую погоду в городе (по умолчанию Москва).",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "get_time",
        "description": "Текущие дата, время и день недели.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "clipboard",
        "description": "Прочитать буфер обмена (action=get) или записать туда текст (action=set, text=...).",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"}, "text": {"type": "string"}}, "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "volume",
        "description": "Громкость: action = up (громче), down (тише), mute (выключить/включить звук).",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"}, "steps": {"type": "integer"}}, "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "media",
        "description": "Управление воспроизведением: playpause (пауза/продолжить), next (следующий трек), prev (предыдущий).",
        "parameters": {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "lock_pc",
        "description": "Заблокировать компьютер (Win+L).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "system_info",
        "description": "Сведения о компьютере: ядра CPU, свободное место на диске, занятая память.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "show_photo",
        "description": "Найти и показать фото/картинку поверх всех окон (например query='кот'). Ищет в файлах пользователя, иначе — в интернете.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "create_folder",
        "description": "Создать папку на рабочем столе (name — имя папки).",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "create_file",
        "description": "Создать текстовый файл с содержимым (например, заметку или список). name — имя файла (по умолчанию на рабочем столе), content — текст внутри, folder — папка (необязательно; можно указать, например, 'C:\\Users\\...\\Desktop' или 'Документы').",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}, "content": {"type": "string"}, "folder": {"type": "string"}},
            "required": ["name"]}}},
]


# --- файловые помощники -------------------------------------------------------
SKIP_DIR_NAMES = {"appdata", "node_modules", ".git", "__pycache__", "$recycle.bin",
                  "windows", "program files", "program files (x86)", "programdata",
                  "system volume information", "venv", ".venv", "site-packages",
                  "temp", "tmp", ".cache", ".ollama"}

TEXT_EXTS = {".txt", ".md", ".log", ".csv", ".json", ".py", ".ini", ".cfg", ".xml",
             ".html", ".htm", ".yaml", ".yml", ".srt", ".bat", ".ps1"}


def _home():
    return str(Path.home())


def _expand(path):
    p = os.path.expandvars(os.path.expanduser(str(path or "").strip().strip('"').strip("'")))
    return p or _home()


def _human_size(n):
    n = float(n)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "Б" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} ТБ"


def _default_roots():
    return [os.path.join(_home(), d) for d in
            ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music")] + [_home()]


def _iter_files(roots, exts=None, time_budget=6.0):
    t0 = time.time()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in SKIP_DIR_NAMES and not d.startswith(".")]
            for fn in filenames:
                if exts and os.path.splitext(fn)[1].lower() not in exts:
                    continue
                yield os.path.join(dirpath, fn)
            if time.time() - t0 > time_budget:
                return


def _decode_text(path, limit=2 * 1024 * 1024):
    raw = open(path, "rb").read(limit)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251", "ignore")


def _read_docx(path):
    import zipfile
    import re as _re
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("</w:p>", "\n")
    return _re.sub(r"<[^>]+>", "", xml)


def _exec_action(name, args, sx=1.0, sy=1.0):
    import pyautogui
    import pyperclip
    pyautogui.PAUSE = 0.15

    def X(v):
        return int(round(float(v) * sx))

    def Y(v):
        return int(round(float(v) * sy))

    def _cpos():
        try:
            p = pyautogui.position()
            return int(p.x), int(p.y)
        except Exception:
            return 0, 0

    def _norm_button(b):
        b = str(b or "left").lower().strip()
        if b.startswith("r") or "прав" in b or b in ("пкм", "right"):
            return "right"
        if b.startswith("m") or "сред" in b or "колес" in b:
            return "middle"
        return "left"

    def _goto(px, py):
        """Плавно наводит видимую мышку Иры и настоящий курсор на точку."""
        px, py = int(px), int(py)
        cx, cy = _cpos()
        d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
        if d > 2:
            dur = max(0.16, min(0.55, d / 2200.0))
            _cursor_cmd("show", (cx, cy))
            _cursor_cmd("move", (px, py, dur))
            pyautogui.moveTo(px, py, duration=dur)
            time.sleep(0.04)
        else:
            _cursor_cmd("show", (px, py))
        return px, py

    try:
        if name == "move_mouse":
            px, py = _goto(X(args["x"]), Y(args["y"]))
            return "курсор наведён на (%d, %d)" % (px, py)
        if name == "click":
            x, y = args.get("x"), args.get("y")
            button = _norm_button(args.get("button", "left"))
            try:
                clicks = max(1, min(3, int(args.get("clicks", 1) or 1)))
            except Exception:
                clicks = 1
            if x is not None and y is not None:
                px, py = _goto(X(x), Y(y))
            else:
                px, py = _cpos()
                _cursor_cmd("show", (px, py))
            _cursor_cmd("click", (px, py, button, clicks))
            time.sleep(0.06)
            pyautogui.click(button=button, clicks=clicks, interval=0.12)
            label = {"left": "левая кнопка", "right": "правая кнопка", "middle": "средняя кнопка"}[button]
            more = (" ×%d" % clicks) if clicks > 1 else ""
            return "клик (%s%s) в (%d, %d)" % (label, more, px, py)
        if name == "type_text":
            text = str(args.get("text", ""))
            if not text:
                return "пустой текст"
            pyperclip.copy(text)
            time.sleep(0.05)
            pyautogui.hotkey("ctrl", "v")
            return "введён текст (%d симв.)" % len(text)
        if name == "press_key":
            keys = str(args.get("keys", "")).lower().replace(" ", "")
            parts = [p for p in keys.split("+") if p]
            if not parts:
                return "не указаны клавиши"
            if len(parts) == 1:
                pyautogui.press(parts[0])
            else:
                pyautogui.hotkey(*parts)
            return "нажато: " + "+".join(parts)
        if name == "scroll":
            try:
                amt = int(args.get("amount", 0) or 0)
            except Exception:
                amt = 0
            x, y = args.get("x"), args.get("y")
            if x is not None and y is not None:
                px, py = _goto(X(x), Y(y))
            else:
                px, py = _cpos()
                _cursor_cmd("show", (px, py))
            _cursor_cmd("scroll", (px, py, amt))
            time.sleep(0.05)
            try:
                # pyautogui.scroll в некоторых версиях не доставляет колесо — шлём событие напрямую
                import ctypes
                ctypes.windll.user32.mouse_event(0x0800, 0, 0, int(amt) * 120, 0)
            except Exception:
                pyautogui.scroll(amt)
            return "прокручено на %d" % amt
        if name == "drag":
            button = _norm_button(args.get("button", "left"))
            try:
                dur = max(0.2, min(4.0, float(args.get("duration", 0.5) or 0.5)))
            except Exception:
                dur = 0.5
            x1, y1, x2, y2 = X(args["x1"]), Y(args["y1"]), X(args["x2"]), Y(args["y2"])
            _goto(x1, y1)
            _cursor_cmd("drag", (x1, y1, x2, y2, dur, button))
            time.sleep(0.08)
            pyautogui.moveTo(x1, y1)
            pyautogui.dragTo(x2, y2, duration=dur, button=button)
            time.sleep(0.05)
            return "перетащено из (%d, %d) в (%d, %d)" % (x1, y1, x2, y2)
        if name == "wait":
            time.sleep(float(args.get("seconds", 1)))
            return "подождал"
        if name == "launch":
            target = str(args.get("target", "")).strip()
            os.startfile(target)
            return "запущено: " + target

        # --- файлы ---------------------------------------------------------
        if name == "find_files":
            query = str(args.get("query", "") or "").strip().lower()
            if not query:
                return "не указан запрос"
            folder = args.get("folder") or ""
            roots = [_expand(folder)] if folder else _default_roots()
            import fnmatch
            wild = any(ch in query for ch in "*?")
            found = []
            for p in _iter_files(roots, time_budget=6.0):
                fn = os.path.basename(p).lower()
                if (fnmatch.fnmatch(fn, query) if wild else query in fn):
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    found.append((p, st.st_size, time.strftime("%d.%m.%Y", time.localtime(st.st_mtime))))
                    if len(found) >= 25:
                        break
            if not found:
                return "файлы не найдены"
            lines = [f"{p} ({_human_size(sz)}, {dt})" for p, sz, dt in found]
            return "найдено %d:\n%s" % (len(found), "\n".join(lines))

        if name == "list_dir":
            path = _expand(args.get("path") or "")
            if not os.path.isdir(path):
                return "папка не найдена: " + path
            try:
                entries = sorted(os.scandir(path), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError as e:
                return "ошибка: %s" % e
            out = []
            for e in entries[:80]:
                try:
                    if e.is_dir():
                        out.append(e.name + "/")
                    else:
                        out.append(f"{e.name} ({_human_size(e.stat().st_size)})")
                except OSError:
                    out.append(e.name)
            return f"{path}:\n" + "\n".join(out)

        if name == "read_file":
            path = _expand(args.get("path") or "")
            lim = int(args.get("max_chars", 4000) or 4000)
            if not os.path.isfile(path):
                return "файл не найден: " + path
            size = os.path.getsize(path)
            ext = os.path.splitext(path)[1].lower()
            if ext == ".docx":
                try:
                    text = _read_docx(path)
                except Exception as e:  # noqa: BLE001
                    return "не удалось прочитать docx: %s" % e
            elif ext in TEXT_EXTS:
                if size > 3 * 1024 * 1024:
                    return "файл слишком большой (%s)" % _human_size(size)
                try:
                    text = _decode_text(path)
                except OSError as e:
                    return "ошибка чтения: %s" % e
            else:
                return "не текстовый файл (%s, %s)" % (ext or "без расширения", _human_size(size))
            text = text.strip()
            if len(text) > lim:
                return text[:lim] + f"\n…(обрезано, всего {len(text)} симв.)"
            return text or "(пусто)"

        if name == "search_in_files":
            query = str(args.get("query", "") or "").strip()
            if len(query) < 2:
                return "слишком короткий запрос"
            folder = args.get("folder") or ""
            roots = [_expand(folder)] if folder else _default_roots()
            ql = query.lower()
            hits = []
            for p in _iter_files(roots, exts=TEXT_EXTS, time_budget=6.0):
                try:
                    if os.path.getsize(p) > 2 * 1024 * 1024:
                        continue
                    content = _decode_text(p)
                except OSError:
                    continue
                idx = content.lower().find(ql)
                if idx >= 0:
                    ls = content.rfind("\n", 0, idx) + 1
                    le = content.find("\n", idx)
                    if le < 0:
                        le = len(content)
                    hits.append(f"{p}: {content[ls:le].strip()[:200]}")
                    if len(hits) >= 15:
                        break
            return "\n".join(hits) if hits else "совпадений не найдено"

        if name == "recent_files":
            count = int(args.get("count", 10) or 10)
            files = []
            for root in [os.path.join(_home(), d) for d in ("Desktop", "Documents", "Downloads")]:
                for dp, dn, fns in os.walk(root):
                    dn[:] = [d for d in dn if d.lower() not in SKIP_DIR_NAMES and not d.startswith(".")]
                    if dp.count(os.sep) - root.count(os.sep) > 3:
                        dn[:] = []
                        continue
                    for fn in fns:
                        p = os.path.join(dp, fn)
                        try:
                            st = os.stat(p)
                            files.append((st.st_mtime, st.st_size, p))
                        except OSError:
                            pass
            files.sort(reverse=True)
            files = files[:count]
            if not files:
                return "файлов не найдено"
            return "\n".join(f"{p} ({_human_size(sz)}, {time.strftime('%d.%m %H:%M', time.localtime(mt))})"
                             for mt, sz, p in files)

        # --- прикольные функции -------------------------------------------
        if name == "say":
            text = str(args.get("text", "") or "").strip()
            if not text:
                return "нечего сказать"
            speak_text(text, load_config())
            return "произношу вслух"

        if name == "weather":
            city = str(args.get("city") or "Москва").strip()
            import requests
            import urllib.parse
            r = requests.get("https://wttr.in/" + urllib.parse.quote(city) + "?format=3&lang=ru", timeout=10)
            r.raise_for_status()
            return r.text.strip()

        if name == "get_time":
            days = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
            now = time.localtime()
            return time.strftime("%d.%m.%Y %H:%M", now) + ", " + days[now.tm_wday]

        if name == "clipboard":
            action = str(args.get("action", "get")).lower()
            if action == "set":
                pyperclip.copy(str(args.get("text", "")))
                return "скопировано в буфер обмена"
            txt = pyperclip.paste()
            return txt[:2000] if txt else "буфер обмена пуст"

        if name == "volume":
            action = str(args.get("action", "up")).lower()
            if action == "up":
                for _ in range(max(1, min(int(args.get("steps", 5) or 5), 50))):
                    pyautogui.press("volumeup")
            elif action == "down":
                for _ in range(max(1, min(int(args.get("steps", 5) or 5), 50))):
                    pyautogui.press("volumedown")
            elif action == "mute":
                pyautogui.press("volumemute")
            else:
                return "неизвестное действие: " + action
            return "громкость: " + action

        if name == "media":
            action = str(args.get("action", "playpause")).lower()
            key = {"playpause": "playpause", "play": "playpause", "pause": "playpause",
                   "next": "nexttrack", "prev": "prevtrack", "stop": "stop"}.get(action)
            if not key:
                return "неизвестное действие: " + action
            pyautogui.press(key)
            return "медиа: " + action

        if name == "lock_pc":
            import ctypes
            ctypes.windll.user32.LockWorkStation()
            return "компьютер заблокирован"

        if name == "show_photo":
            q = str(args.get("query", "") or "").strip()
            if not q:
                return "не указано, что показать"
            path = find_photo_local(q) or fetch_photo_web(q)
            if not path:
                return "фото не найдено"
            cb = _GUI_HOOKS.get("photo")
            if cb:
                cb(path, q)
            return "показано фото: " + os.path.basename(path)

        if name == "create_folder":
            nm = str(args.get("name", "") or "").strip() or "Новая папка"
            created, existed = create_desktop_folder(nm)
            if existed:
                return "папка уже существует: " + existed
            return "создана папка: " + created

        if name == "create_file":
            raw = str(args.get("path") or args.get("name") or "").strip().strip('"') or "Новый документ.txt"
            content = str(args.get("content") or "")
            if not os.path.splitext(os.path.basename(raw))[1]:
                raw += ".txt"
            if os.path.isabs(raw):
                path2 = _expand(raw)
            else:
                folder = str(args.get("folder") or "").strip()
                if folder:
                    fl = folder.lower()
                    if fl in ("рабочий стол", "desktop", "на рабочем столе"):
                        base = os.path.join(_home(), "Desktop")
                    elif fl in ("документы", "documents"):
                        base = os.path.join(_home(), "Documents")
                    elif fl in ("загрузки", "downloads"):
                        base = os.path.join(_home(), "Downloads")
                    else:
                        base = _expand(folder)
                else:
                    base = os.path.join(_home(), "Desktop")
                path2 = os.path.join(base, raw)
            os.makedirs(os.path.dirname(path2) or ".", exist_ok=True)
            stem, ext = os.path.splitext(path2)
            n = 2
            while os.path.exists(path2):
                path2 = "%s (%d)%s" % (stem, n, ext)
                n += 1
            with open(path2, "w", encoding="utf-8") as f:
                f.write(content)
            return "создан файл: " + path2

        if name == "system_info":
            import shutil
            du = shutil.disk_usage("C:\\")
            mem = ""
            try:
                import ctypes

                class MS(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

                m = MS()
                m.dwLength = ctypes.sizeof(MS)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
                mem = f"ОЗУ занято {m.dwMemoryLoad}%, свободно {m.ullAvailPhys // (1024 ** 3)} ГБ из {m.ullTotalPhys // (1024 ** 3)} ГБ. "
            except Exception:
                pass
            return f"CPU: {os.cpu_count()} логических ядер. Диск C:: свободно {du.free // (1024 ** 3)} ГБ из {du.total // (1024 ** 3)} ГБ. {mem}"
    except Exception as e:  # noqa: BLE001
        return "ошибка: %s" % e
    return "неизвестное действие: " + str(name)


def agent_chat(text, cfg, on_note=None):
    """Агентный цикл: модель видит скриншот, вызывает инструменты, получает новые скриншоты."""
    import requests
    from PIL import Image
    screen_w, screen_h = _screen_size()
    max_side = int(cfg.get("screen_max_side", 1400))

    def snap():
        p = grab_screen(str(APP_DIR / "last-screen.png"), max_side)
        return base64.b64encode(open(p, "rb").read()).decode("ascii"), Image.open(p).size

    img_b64, (iw, ih) = snap()
    sxp, syp = screen_w / float(iw), screen_h / float(ih)
    mem_txt = memory_text(load_memory())
    sys_text = (
        cfg["system_prompt"] +
        ((" " + mem_txt) if mem_txt else "") +
        " Ты — агент управления компьютером Windows 11. Ты умеешь работать с мышью, клавиатурой, "
        "файлами и программами через инструменты: мышь (move_mouse, click, drag, scroll), клавиатура (type_text, press_key), "
        "запуск программ и сайтов (launch), поиск и чтение файлов (find_files, list_dir, read_file, search_in_files, recent_files), "
        "создание папок и файлов (create_folder, create_file), погода (weather), время (get_time), буфер обмена (clipboard), "
        "громкость (volume), медиа (media), озвучка (say), блокировка ПК (lock_pc), сведения о системе (system_info), "
        "показ фото (show_photo).\n"
        "У тебя есть СВОЯ ВИДИМАЯ МЫШКА: когда ты вызываешь move_mouse, click, drag или scroll, на экране появляется "
        "курсор-стрелка Иры, плавно едет к цели и показывает нажатие (ЛКМ — синий круг, ПКМ — оранжевый, колесо — «колесо ↑/↓»). "
        "Пользователь видит, куда ты нажимаешь.\n"
        "КАК РАБОТАТЬ С МЫШКОЙ:\n"
        "1. Смотри на скриншот и определяй координаты центра нужной кнопки, пункта меню, иконки, файла — в пикселях скриншота "
        f"(ширина {iw}, высота {ih}). Только видимая часть экрана: {iw}×{ih}.\n"
        "2. move_mouse(x, y) — навести курсор. click(x, y, button, clicks): button='left' — левая кнопка (нажать кнопку, выбрать пункт, "
        "поставить галочку); button='right' — правая кнопка (открыть контекстное меню, например на рабочем столе: «Создать → Папку»); "
        "button='middle' — средняя; clicks=2 — двойной клик (открыть файл, папку, ярлык, выделить слово).\n"
        "3. drag(x1, y1, x2, y2) — перетаскивание (выделить рамкой, перенести файл или окно, подвинуть ползунок) — зажми ЛКМ в (x1, y1) и веди в (x2, y2).\n"
        "4. scroll(amount, x, y) — колесо мыши над точкой (x, y): плюс — вверх, минус — вниз.\n"
        "5. После каждого действия жди появления нового скриншота (он приходит автоматически через пару секунд) и проверяй результат: "
        "открылось ли меню, появилось ли окно. Промахнулся или пункт не тот — наведи и попробуй ещё раз. "
        "Не кликай наугад и не жми много раз подряд в одно место.\n"
        "6. Для ввода текста в поля: сначала кликни в поле, затем type_text. Клавиши: press_key('enter', 'esc', 'tab', 'ctrl+c', 'ctrl+v', 'alt+tab', 'win', 'win+e', 'ctrl+shift+n' и т. п.).\n"
        "7. Если пользователь просит что-то создать (папку, файл, документ) или открыть программу — можешь использовать и прямые инструменты "
        "(create_folder, create_file, launch), и мышь с клавиатурой, если так надёжнее. В Проводнике и меню Windows всё на русском.\n"
        "Не удаляй файлы и не выполняй необратимых действий, если пользователь прямо об этом не просил. "
        "После выполнения действий кратко ответь по-русски."
    )
    messages = [{"role": "system", "content": sys_text},
                {"role": "user", "content": text, "images": [img_b64]}]
    model = cfg.get("agent_model") or cfg.get("vision_model", "qwen3-vl:4b")
    final = ""
    for _ in range(int(cfg.get("agent_max_steps", 10))):
        r = requests.post(
            cfg["ollama_url"].rstrip("/") + "/api/chat",
            json={"model": model, "messages": messages, "tools": ACTION_TOOLS, "stream": False,
                  "keep_alive": "30m",
                  "options": {"num_ctx": 8192}},
            timeout=(5, 900),
        )
        if r.status_code >= 400:
            raise RuntimeError("Ollama %d: %s" % (r.status_code, r.text[:300]))
        j = r.json()
        msg = j.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            final = (msg.get("content") or "").strip()
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
        screen_tools = {"move_mouse", "click", "drag", "scroll", "type_text", "press_key", "launch", "wait"}
        used = set()
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            used.add(name)
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if on_note:
                _notes = {"move_mouse": "навожу мышку", "click": "клик мышкой", "drag": "перетаскиваю",
                          "scroll": "прокручиваю колесом", "type_text": "печатаю текст",
                          "press_key": "нажимаю клавиши", "launch": "запускаю", "wait": "жду",
                          "create_folder": "создаю папку", "create_file": "создаю файл"}
                on_note("› " + _notes.get(name, name))
            res = _exec_action(name, args, sxp, syp)
            messages.append({"role": "tool", "content": str(res)[:4000], "tool_name": name})
        if used & screen_tools:
            time.sleep(0.4)
            img_b64, (iw, ih) = snap()
            sxp, syp = screen_w / float(iw), screen_h / float(ih)
            messages.append({"role": "user", "content": f"Скриншот после действия ({iw}x{ih}).",
                             "images": [img_b64]})
    return final or "Готово."


def cli_act(text, cfg=None):
    cfg = cfg or load_config()
    print(agent_chat(text, cfg, on_note=lambda s: print(s)))


def cli_ask(text, cfg=None, screen=False):
    import requests
    cfg = cfg or load_config()
    mem_txt = memory_text(load_memory())
    system_prompt = cfg["system_prompt"] + ((" " + mem_txt) if mem_txt else "")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    model = cfg["model"]
    if screen or needs_screen(text, cfg):
        img_path = grab_screen(str(APP_DIR / "last-screen.png"), int(cfg.get("vision_max_side", 1000)))
        messages[-1]["images"] = [base64.b64encode(open(img_path, "rb").read()).decode("ascii")]
        messages[0]["content"] += " Пользователь приложил скриншот экрана — ответь на вопрос по нему."
        model = cfg.get("vision_model", "qwen2.5vl:3b")
    r = requests.post(
        cfg["ollama_url"].rstrip("/") + "/api/chat",
        json={"model": model, "messages": messages, "stream": False, "keep_alive": "30m",
              "options": {"num_ctx": 4096}},
        timeout=300,
    )
    r.raise_for_status()
    print(r.json()["message"]["content"])


def _make_cursor(root, tk, colors):
    """Видимая мышка-помощник Иры: прозрачное окно поверх всех окон со стрелкой,
    плавным наведением, вспышками кликов (ЛКМ/ПКМ/колесо) и подписями."""
    ACC = colors.get("ACC", "#7c9cff")
    ACC2 = colors.get("ACC2", "#a78bfa")
    GOOD = colors.get("GOOD", "#3ddc97")
    KEY = "#0b0d13"          # цвет фона окна — вокруг фигуры он прозрачный
    CW, CH = 180, 132        # окно-оверлей (сама фигура его не занимает целиком)
    TX, TY = 30, 30          # носик стрелки — это и есть точка клика

    class _Cursor:
        def __init__(self):
            self.win = None
            self.canvas = None
            self.shown = False
            self.has_pos = False
            self.x, self.y = 0, 0
            self.anim_job = None
            self.hide_job = None
            self.badge_job = None
            self.ripple_job = None

        # --- окно и отрисовка ---
        def _build(self):
            if self.win is not None:
                return
            w = tk.Toplevel(root)
            w.withdraw()
            w.overrideredirect(True)
            w.attributes("-topmost", True)
            w.configure(bg=KEY)
            cv = tk.Canvas(w, width=CW, height=CH, bg=KEY, highlightthickness=0, bd=0)
            cv.pack()
            self.win, self.canvas = w, cv
            self._draw_pointer()

        def _draw_pointer(self):
            cv = self.canvas
            cv.delete("ptr")
            cv.create_oval(TX - 10, TY - 10, TX + 10, TY + 10, outline=ACC, width=1, tags="ptr")
            pts = [TX, TY, TX, TY + 21, TX + 5.5, TY + 16, TX + 9.5, TY + 24.5,
                   TX + 13, TY + 22.8, TX + 9, TY + 14.5, TX + 16, TY + 14.5]
            cv.create_polygon(pts, fill="#ffffff", outline=ACC, width=2, tags="ptr")

        def _click_through(self):
            """Делает окно «прозрачным» для мыши: клики проходят сквозь него."""
            try:
                import ctypes
                from ctypes import wintypes
                user32 = ctypes.windll.user32
                user32.GetParent.restype = wintypes.HWND
                user32.GetParent.argtypes = [wintypes.HWND]
                hwnd = user32.GetParent(self.win.winfo_id())
                GWL_EXSTYLE = -20
                WS_EX_LAYERED = 0x80000
                WS_EX_TRANSPARENT = 0x20
                WS_EX_TOOLWINDOW = 0x80
                WS_EX_NOACTIVATE = 0x08000000
                get = user32.GetWindowLongPtrW
                put = user32.SetWindowLongPtrW
                get.restype = ctypes.c_void_p
                get.argtypes = [wintypes.HWND, ctypes.c_int]
                put.restype = ctypes.c_void_p
                put.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                ex = get(hwnd, GWL_EXSTYLE) or 0
                ex |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
                put(hwnd, GWL_EXSTYLE, ctypes.c_void_p(ex))
            except Exception:
                pass

        def _reveal(self):
            self._build()
            if self.shown:
                return
            w = self.win
            try:
                w.deiconify()
                w.update_idletasks()
                self._click_through()
                w.attributes("-transparentcolor", KEY)
                w.attributes("-topmost", True)
                w.lift()
            except Exception:
                pass
            self.shown = True

        # --- позиция ---
        def _place(self, x, y):
            self.x, self.y = int(round(x)), int(round(y))
            try:
                self.win.geometry("+%d+%d" % (self.x - TX, self.y - TY))
            except Exception:
                pass

        @staticmethod
        def _real_pos():
            try:
                import ctypes
                from ctypes import wintypes
                pt = wintypes.POINT()
                ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                return int(pt.x), int(pt.y)
            except Exception:
                return 0, 0

        def _touch(self, delay=2300):
            if self.win is None:
                return
            if self.hide_job:
                try:
                    self.win.after_cancel(self.hide_job)
                except Exception:
                    pass
            self.hide_job = self.win.after(int(delay), self.hide)

        def _cancel_anim(self):
            if self.anim_job:
                try:
                    self.win.after_cancel(self.anim_job)
                except Exception:
                    pass
                self.anim_job = None

        def _animate_to(self, tx, ty, dur):
            self._cancel_anim()
            sx, sy = self.x, self.y
            tx, ty = int(tx), int(ty)
            dist = ((tx - sx) ** 2 + (ty - sy) ** 2) ** 0.5
            if dist < 2 or dur <= 0.01:
                self._place(tx, ty)
                return
            steps = max(4, int(dur * 1000 / 16))

            def step(i):
                k = i / float(steps)
                k = k * k * (3 - 2 * k)
                self._place(sx + (tx - sx) * k, sy + (ty - sy) * k)
                if i < steps:
                    self.anim_job = self.win.after(16, step, i + 1)
                else:
                    self.anim_job = None

            self.anim_job = self.win.after(16, step, 1)

        def _ripple(self, color, r0=8, r1=26, frames=9, ms=28):
            cv = self.canvas

            def frame(i):
                cv.delete("ripple")
                if i > frames:
                    return
                k = i / float(frames)
                r = r0 + (r1 - r0) * k
                wd = max(1, int(round(3 - 2 * k)))
                cv.create_oval(TX - r, TY - r, TX + r, TY + r, outline=color, width=wd, tags="ripple")
                self.ripple_job = self.win.after(ms, frame, i + 1)

            frame(0)

        def _clear_badge(self):
            try:
                if self.canvas is not None:
                    self.canvas.delete("badge")
            except Exception:
                pass

        def _badge(self, text, color, ms=950):
            cv = self.canvas
            cv.delete("badge")
            t = cv.create_text(TX + 22, TY + 34, text=text, anchor="w", fill=color,
                               font=("Segoe UI Semibold", 9), tags="badge")
            bx = cv.bbox(t)
            if bx:
                r = cv.create_rectangle(bx[0] - 7, bx[1] - 3, bx[2] + 7, bx[3] + 3,
                                        fill="#12141d", outline=color, width=1, tags="badge")
                cv.tag_lower(r, t)
            if self.badge_job:
                try:
                    self.win.after_cancel(self.badge_job)
                except Exception:
                    pass
            self.badge_job = self.win.after(int(ms), self._clear_badge)

        # --- команды ---
        def show(self, x=None, y=None):
            self._reveal()
            if x is not None and y is not None:
                self._place(x, y)
                self.has_pos = True
            elif not self.has_pos:
                rx, ry = self._real_pos()
                self._place(rx, ry)
                self.has_pos = True
            self._touch()

        def move(self, x, y, dur=0.3):
            self._reveal()
            if not self.has_pos:
                rx, ry = self._real_pos()
                self._place(rx, ry)
                self.has_pos = True
            try:
                dur = float(dur or 0.3)
            except Exception:
                dur = 0.3
            self._animate_to(x, y, dur)
            self._touch(int(dur * 1000) + 2300)

        def click(self, x, y, button="left", clicks=1):
            self._reveal()
            if x is not None and y is not None:
                self._place(x, y)
                self.has_pos = True
            self._touch()
            color = {"right": "#ffb454", "middle": GOOD}.get(button, ACC)
            label = {"right": "ПКМ", "middle": "колесо"}.get(button, "ЛКМ")
            try:
                if button == "left" and clicks and int(clicks) > 1:
                    label = "ЛКМ ×%d" % int(clicks)
            except Exception:
                pass
            self._ripple(color)
            self._badge(label, color)

        def drag(self, x1, y1, x2, y2, dur=0.5, button="left"):
            self._reveal()
            self._place(x1, y1)
            self.has_pos = True
            try:
                dur = float(dur or 0.5)
            except Exception:
                dur = 0.5
            color = "#ffb454" if button == "right" else ACC2
            self._animate_to(x2, y2, dur)
            self._ripple(color, 6, 14, 5, 30)
            self._badge("тяну", color, int(dur * 1000) + 500)
            self._touch(int(dur * 1000) + 2500)

        def scroll(self, x, y, amount=0):
            self._reveal()
            self._place(x, y)
            self.has_pos = True
            self._touch()
            try:
                up = int(amount or 0) >= 0
            except Exception:
                up = True
            self._ripple(ACC2, 8, 20, 6, 30)
            self._badge("колесо ↑" if up else "колесо ↓", ACC2)

        def hide(self):
            if self.win is None or not self.shown:
                return
            self._cancel_anim()
            try:
                self.canvas.delete("ripple")
                self.canvas.delete("badge")
                self.win.withdraw()
            except Exception:
                pass
            self.shown = False
            self.hide_job = None

        def close(self):
            try:
                if self.win is not None:
                    self.win.destroy()
            except Exception:
                pass
            self.win = None
            self.canvas = None
            self.shown = False
            self.has_pos = False

    return _Cursor()


def _make_pointer(root, tk, colors):
    """Рамка-указка Иры: поверх всех окон обводит объект прямоугольником,
    рисует подпись со стрелкой, не мешает кликам и сама исчезает."""
    AMBER = "#ffd24a"
    KEY = "#0b0d13"

    class _Pointer:
        def __init__(self):
            self.win = None
            self.canvas = None
            self.shown = False
            self.hide_job = None

        def _build(self):
            if self.win is not None:
                return
            w = tk.Toplevel(root)
            w.withdraw()
            w.overrideredirect(True)
            w.attributes("-topmost", True)
            w.configure(bg=KEY)
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            cv = tk.Canvas(w, width=sw, height=sh, bg=KEY, highlightthickness=0, bd=0)
            cv.pack()
            w.geometry("%dx%d+0+0" % (sw, sh))
            self.win, self.canvas = w, cv

        def _click_through(self):
            try:
                import ctypes
                from ctypes import wintypes
                user32 = ctypes.windll.user32
                user32.GetParent.restype = wintypes.HWND
                user32.GetParent.argtypes = [wintypes.HWND]
                hwnd = user32.GetParent(self.win.winfo_id())
                GWL_EXSTYLE = -20
                WS_EX_LAYERED = 0x80000
                WS_EX_TRANSPARENT = 0x20
                WS_EX_TOOLWINDOW = 0x80
                WS_EX_NOACTIVATE = 0x08000000
                get = user32.GetWindowLongPtrW
                put = user32.SetWindowLongPtrW
                get.restype = ctypes.c_void_p
                get.argtypes = [wintypes.HWND, ctypes.c_int]
                put.restype = ctypes.c_void_p
                put.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                ex = get(hwnd, GWL_EXSTYLE) or 0
                ex |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
                put(hwnd, GWL_EXSTYLE, ctypes.c_void_p(ex))
            except Exception:
                pass

        def _reveal(self):
            self._build()
            if self.shown:
                return
            w = self.win
            try:
                w.deiconify()
                w.update_idletasks()
                self._click_through()
                w.attributes("-transparentcolor", KEY)
                w.attributes("-topmost", True)
                w.lift()
            except Exception:
                pass
            self.shown = True

        @staticmethod
        def _rrect(cv, x1, y1, x2, y2, r, color, width):
            d = 2 * r
            cv.create_arc(x1, y1, x1 + d, y1 + d, start=90, extent=90, style="arc", outline=color, width=width)
            cv.create_arc(x2 - d, y1, x2, y1 + d, start=0, extent=90, style="arc", outline=color, width=width)
            cv.create_arc(x2 - d, y2 - d, x2, y2, start=270, extent=90, style="arc", outline=color, width=width)
            cv.create_arc(x1, y2 - d, x1 + d, y2, start=180, extent=90, style="arc", outline=color, width=width)
            cv.create_line(x1 + r, y1, x2 - r, y1, fill=color, width=width)
            cv.create_line(x1 + r, y2, x2 - r, y2, fill=color, width=width)
            cv.create_line(x1, y1 + r, x1, y2 - r, fill=color, width=width)
            cv.create_line(x2, y1 + r, x2, y2 - r, fill=color, width=width)

        def show(self, box, label="", ttl=10000, boxes=None):
            try:
                x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            except Exception:
                return
            self._reveal()
            cv = self.canvas
            cv.delete("all")
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            pad = 6
            extra = []
            for b in (boxes or []):
                try:
                    ex1, ey1, ex2, ey2 = [int(round(float(v))) for v in b]
                except Exception:
                    continue
                ex1 = max(0, min(sw - 6, ex1))
                ey1 = max(0, min(sh - 6, ey1))
                ex2 = max(ex1 + 8, min(sw - 2, ex2))
                ey2 = max(ey1 + 8, min(sh - 2, ey2))
                extra.append((ex1, ey1, ex2, ey2))
            x1 = max(0, min(sw - 6, x1))
            y1 = max(0, min(sh - 6, y1))
            x2 = max(x1 + 8, min(sw - 2, x2))
            y2 = max(y1 + 8, min(sh - 2, y2))
            bx1, by1 = max(1, x1 - pad), max(1, y1 - pad)
            bx2, by2 = min(sw - 2, x2 + pad), min(sh - 2, y2 + pad)
            seen = {(bx1, by1, bx2, by2)}
            for ex1, ey1, ex2, ey2 in extra:
                eb = (max(1, ex1 - pad), max(1, ey1 - pad), min(sw - 2, ex2 + pad), min(sh - 2, ey2 + pad))
                if eb in seen:
                    continue
                seen.add(eb)
                self._rrect(cv, eb[0] - 2, eb[1] - 2, eb[2] + 2, eb[3] + 2, 12, "#5e5121", 8)
                self._rrect(cv, eb[0], eb[1], eb[2], eb[3], 10, AMBER, 3)
            self._rrect(cv, bx1 - 2, by1 - 2, bx2 + 2, by2 + 2, 12, "#5e5121", 8)
            self._rrect(cv, bx1, by1, bx2, by2, 10, AMBER, 3)
            lab = " ".join(str(label or "").split()) or "вот здесь"
            if len(lab) > 42:
                lab = lab[:40].rstrip() + "…"
            fnt = ("Segoe UI Semibold", 11)
            above = by1 > 96
            ty = (by1 - 60) if above else (by2 + 40)
            tt = cv.create_text(bx1 + 16, ty, text=lab, anchor="w", fill="#14120a", font=fnt)
            bb = cv.bbox(tt)
            if bb:
                rid = cv.create_rectangle(bb[0] - 10, bb[1] - 6, bb[2] + 10, bb[3] + 6,
                                          fill=AMBER, outline="")
                cv.tag_lower(rid, tt)
                ax = max(bx1 + 14, bb[0] + 2)
                if above:
                    cv.create_line(ax, bb[3] + 10, ax, by1 - 3, fill=AMBER, width=4,
                                   arrow="last", arrowshape=(12, 14, 7))
                else:
                    cv.create_line(ax, bb[1] - 10, ax, by2 + 3, fill=AMBER, width=4,
                                   arrow="last", arrowshape=(12, 14, 7))
            try:
                self.win.lift()
            except Exception:
                pass
            if self.hide_job:
                try:
                    self.win.after_cancel(self.hide_job)
                except Exception:
                    pass
            self.hide_job = self.win.after(int(ttl), self.hide)

        def hide(self):
            if self.win is None or not self.shown:
                return
            try:
                if self.hide_job:
                    self.win.after_cancel(self.hide_job)
            except Exception:
                pass
            self.hide_job = None
            try:
                self.canvas.delete("all")
                self.win.withdraw()
            except Exception:
                pass
            self.shown = False

        def close(self):
            try:
                if self.win is not None:
                    self.win.destroy()
            except Exception:
                pass
            self.win = None
            self.canvas = None
            self.shown = False

    return _Pointer()


def _desktop_icon_rects():
    """Значки рабочего стола: [(имя, (x1, y1, x2, y2))] в экранных координатах (Win32 ListView)."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.FindWindowExW.restype = wintypes.HWND
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_ssize_t, ctypes.c_ssize_t]
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    found = []

    def cb(h, l):
        try:
            buf = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(h, buf, 64)
            if buf.value in ("WorkerW", "Progman"):
                dv = user32.FindWindowExW(h, None, "SHELLDLL_DefView", None)
                if dv:
                    lv = user32.FindWindowExW(dv, None, "SysListView32", None)
                    if lv and lv not in found:
                        found.append(lv)
        except Exception:
            pass
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if not found:
        return []
    lv = found[0]
    try:
        count = int(user32.SendMessageW(lv, 0x1004, 0, 0))  # LVM_GETITEMCOUNT
        if count <= 0 or count > 2000:
            return []
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(lv, ctypes.byref(pid))
        kernel32.OpenProcess.restype = ctypes.c_void_p
        hproc = kernel32.OpenProcess(0x0008 | 0x0010 | 0x0020 | 0x0400, False, pid.value)
        if not hproc:
            return []
        kernel32.VirtualAllocEx.restype = ctypes.c_void_p
        kernel32.VirtualAllocEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                            wintypes.DWORD, wintypes.DWORD]
        kernel32.WriteProcessMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        kernel32.ReadProcessMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        remote = kernel32.VirtualAllocEx(hproc, None, 8192, 0x3000, 0x04)
        if not remote:
            kernel32.CloseHandle(hproc)
            return []
        pt0 = wintypes.POINT(0, 0)
        user32.ClientToScreen(lv, ctypes.byref(pt0))
        ox, oy = pt0.x, pt0.y

        class LVITEMW(ctypes.Structure):
            _fields_ = [
                ("mask", wintypes.UINT), ("iItem", ctypes.c_int), ("iSubItem", ctypes.c_int),
                ("state", wintypes.UINT), ("stateMask", wintypes.UINT),
                ("pszText", ctypes.c_void_p), ("cchTextMax", ctypes.c_int), ("iImage", ctypes.c_int),
                ("lParam", ctypes.c_ssize_t), ("iIndent", ctypes.c_int), ("iGroupId", ctypes.c_int),
                ("cColumns", wintypes.UINT), ("puColumns", ctypes.c_void_p), ("piColFmt", ctypes.c_void_p),
                ("iGroup", ctypes.c_int),
            ]

        rect_addr = remote
        item_addr = remote + 64
        text_addr = remote + 512

        def rd(addr, size):
            buf = (ctypes.c_char * size)()
            n = ctypes.c_size_t()
            kernel32.ReadProcessMemory(hproc, addr, buf, size, ctypes.byref(n))
            return bytes(buf)

        def wr(addr, data):
            n = ctypes.c_size_t()
            kernel32.WriteProcessMemory(hproc, addr, data, len(data), ctypes.byref(n))

        out = []
        for i in range(count):
            try:
                wr(rect_addr, (ctypes.c_byte * 16)())
                user32.SendMessageW(lv, 0x100E, i, rect_addr)  # LVM_GETITEMRECT
                rr = rd(rect_addr, 16)
                l, t, r, b = [ctypes.c_long.from_buffer_copy(rr[k * 4:(k + 1) * 4]).value for k in range(4)]
                item = LVITEMW()
                item.mask = 0x0001
                item.iItem = i
                item.iSubItem = 0
                item.pszText = text_addr
                item.cchTextMax = 260
                wr(item_addr, bytes(item))
                wr(text_addr, (ctypes.c_byte * 520)())
                user32.SendMessageW(lv, 0x1073, i, item_addr)  # LVM_GETITEMTEXTW
                name = rd(text_addr, 520).decode("utf-16-le", "ignore").split("\x00", 1)[0].strip()
                if name and (r - l) > 4 and (b - t) > 4:
                    out.append((name, (int(l + ox), int(t + oy), int(r + ox), int(b + oy))))
            except Exception:
                continue
        kernel32.CloseHandle(hproc)
        return out
    except Exception:
        return []


def _locate_on_screen(query):
    """Ищет объект на экране: сначала среди открытых окон (по заголовку),
    потом среди значков рабочего стола. Возвращает {"box": (x1,y1,x2,y2), "label", "kind"} или None."""
    import ctypes
    from ctypes import wintypes
    import re as _re
    skip = {"на", "в", "у", "во", "с", "и", "а", "меня", "мне", "мой", "моя", "мое", "мой", "этот", "эта", "это",
            "тот", "та", "то", "тут", "здесь", "экран", "экране", "рабочем", "столе", "стол", "пожалуйста"}
    s = str(query or "").lower().replace("ё", "е")
    s = _re.sub(r"[«»\"'`.,!?;:()\[\]{}<>—–\-_/\\]+", " ", s)
    qwords = [w for w in s.split() if len(w) >= 2 and w not in skip]
    if not qwords:
        return None

    def _match(name):
        nl = str(name or "").lower().replace("ё", "е")
        if not nl:
            return 0
        for w in qwords:
            if w in nl:
                continue
            if len(w) >= 6 and w[:-2] in nl:
                continue
            return 0
        return len(qwords)

    user32 = ctypes.windll.user32
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    wins = []

    def cb(hwnd, lparam):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            ln = user32.GetWindowTextLengthW(hwnd)
            if ln <= 0:
                return True
            buf = ctypes.create_unicode_buffer(ln + 2)
            user32.GetWindowTextW(hwnd, buf, ln + 2)
            title = buf.value.strip()
            cls = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls, 128)
            if cls.value in ("TkTopLevel", "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
                             "Cua.AgentCursorOverlay", "Windows.UI.Core.CoreWindow"):
                return True
            r = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            w, h = r.right - r.left, r.bottom - r.top
            if w < 60 or h < 60 or r.right <= 0 or r.bottom <= 0:
                return True
            if _match(title) > 0:
                wins.append((title, (r.left, r.top, r.right, r.bottom)))
        except Exception:
            pass
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if wins:
        title, box = wins[0]
        return {"box": box, "label": title, "kind": "window"}

    best = None
    for name, box in _desktop_icon_rects():
        if _match(name) > 0:
            if best is None or len(name) < len(best[0]):
                best = (name, box)
    if best is not None:
        return {"box": best[1], "label": best[0], "kind": "icon"}
    return None


def _vision_locate(query, cfg, image=None):
    """Находит произвольный видимый объект на экране (игра, картинка, фото в окне).
    Слабая локальная модель-зрение не даёт координат, поэтому кадр делится на плитки 3×3,
    по каждой спрашиваем «есть ли <объект>? да/нет», затем найденные клетки дробим ещё на 3×3.
    Возвращает {"box", "boxes", "label", "kind": "vision"} или None."""
    try:
        import io
        import requests
        from PIL import Image, ImageGrab
    except Exception:
        return None
    q = str(query or "").strip().strip(" .?!…")
    if not q:
        return None
    base = str(cfg.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
    model = str(cfg.get("vision_model") or "qwen2.5vl:3b")
    try:
        if image is None:
            image = ImageGrab.grab(all_screens=True)
        image = image.convert("RGB")
        sw, sh = image.size
        if sw < 60 or sh < 60:
            return None
        img = image
        iw, ih = sw, sh
    except Exception:
        return None

    def ask(prompt, tile):
        try:
            buf = io.BytesIO()
            tile.save(buf, "PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            body = {"model": model, "stream": False, "keep_alive": "30m",
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                    "options": {"num_ctx": 4096, "temperature": 0, "num_predict": 8}}
            if "qwen3" in model.lower():
                body["think"] = False
            r = requests.post(base + "/api/chat", json=body, timeout=(5, 90))
            r.raise_for_status()
            return str((r.json().get("message") or {}).get("content") or "").strip()
        except Exception:
            return ""

    def is_yes(ans):
        a = str(ans or "").lower().replace("ё", "е")
        if not a:
            return False
        if "нет" in a or "no" in a:
            return False
        return ("да" in a) or ("yes" in a)

    # проверка кандидата: «что изображено?» → ответ должен совпасть с запросом (кот ≈ кошка, корова ≈ коровы)
    import re as _vre
    _skip = {"на", "в", "у", "во", "с", "и", "а", "это", "этот", "эта", "то", "тот", "из", "по", "для", "мне", "меня", "мой", "моя"}
    _groups = (
        ("кот", "кот", "кош", "котят", "котен", "котик", "котяр"),
        ("собака", "собак", "пес", "щен", "собач"),
        ("корова", "коров", "бык", "быч", "телен", "тёлка", "телка", "телок"),
        ("овца", "овц", "овец", "баран", "ягнен"),
        ("свинья", "свин", "кабан", "поросен"),
        ("курица", "кур", "петух", "цыплен"),
        ("лошадь", "лошад", "конь", "коня", "жеребен"),
        ("кролик", "кролик", "крольч"),
        ("заяц", "заяц", "зайц", "зайч"),
        ("мышь", "мыш", "мышк"),
        ("медведь", "медвед", "мишк"),
        ("лиса", "лис", "лисиц", "лисен"),
        ("волк", "волк", "волч"),
    )

    def _words(s):
        return [w for w in _vre.findall(r"[a-zа-я0-9]+", str(s or "").lower().replace("ё", "е")) if w]

    def _canon(w):
        for grp in _groups:
            for st in grp[1:]:
                if w.startswith(st) or (len(st) >= 4 and st in w):
                    return grp[0]
        return w

    qwords = [w for w in _words(q) if len(w) >= 2 and w not in _skip]

    def name_matches(answer):
        aw = _words(answer)
        if not aw or not qwords:
            return False
        for a in aw:
            ca = _canon(a)
            for qw in qwords:
                if ca == _canon(qw):
                    return True
                if len(qw) >= 4 and len(a) >= 4:
                    if qw in a or a in qw:
                        return True
                    n = 0
                    for x, y in zip(qw, a):
                        if x != y:
                            break
                        n += 1
                    if n >= 4:
                        return True
        return False

    def sub_boxes(reg):
        x0, y0, x1, y1 = reg
        bw, bh = x1 - x0, y1 - y0
        out = []
        for r in range(3):
            for c in range(3):
                out.append((x0 + bw * c // 3, y0 + bh * r // 3,
                            x0 + bw * (c + 1) // 3, y0 + bh * (r + 1) // 3))
        return out

    def up(tile, target):
        # приводим плитку примерно к размеру, на котором модель отвечает устойчиво (~640 для 1-го уровня, ~320 для 2-го)
        f = target / float(max(1, max(tile.size)))
        if f <= 1.05:
            return tile
        f = max(2, int(round(f)))
        return tile.resize((tile.size[0] * f, tile.size[1] * f), Image.LANCZOS)

    prompt_a = ("Это фрагмент скриншота экрана. Есть ли на этом фрагменте %s? "
                "Ответь одним словом: да или нет." % q)
    prompt_b = "На этом фрагменте есть %s? Ответь одним словом: да или нет." % q
    prompt_g = "Что изображено на этом фрагменте? Ответь одним словом."
    yes_cells = []
    for tb in sub_boxes((0, 0, iw, ih)):
        if is_yes(ask(prompt_a, up(img.crop(tb), 640))):
            yes_cells.append(tb)
    if not yes_cells:
        return None

    def to_box(sb):
        ex1, ey1, ex2, ey2 = sb[0], sb[1], sb[2], sb[3]
        padx = max(16.0, (ex2 - ex1) * 0.18)
        pady = max(16.0, (ey2 - ey1) * 0.18)
        return (max(0, int(ex1 - padx)), max(0, int(ey1 - pady)),
                min(sw, int(ex2 + padx)), min(sh, int(ey2 + pady)))

    boxes = []
    fallback = []
    for tb in yes_cells[:2]:
        sub_yes = []
        for sb in sub_boxes(tb):
            tile = up(img.crop(sb), 320)
            # две формулировки «да/нет»; затем ответ на «что изображено?» должен совпасть с запросом
            if is_yes(ask(prompt_a, tile)) or is_yes(ask(prompt_b, tile)):
                if name_matches(ask(prompt_g, tile)):
                    sub_yes.append(sb)
        if not sub_yes:
            fallback.append(tb)
            continue
        for sb in sub_yes:
            bx = to_box(sb)
            if not any(abs(bx[0] - u[0]) < 16 and abs(bx[1] - u[1]) < 16 for u in boxes):
                boxes.append(bx)
    if not boxes:
        # уточнить не удалось — показываем одну клетку, ближайшую к центру экрана
        cx, cy = iw / 2.0, ih / 2.0
        tb = min(fallback, key=lambda b: (b[0] + b[2] - 2 * cx) ** 2 + (b[1] + b[3] - 2 * cy) ** 2)
        boxes.append(to_box(tb))
    # сливаем пересекающиеся/касающиеся рамки в одну (несколько клеток одного объекта → одна рамка)
    merged = []
    for bx in sorted(boxes, key=lambda b: (b[1], b[0])):
        cur = bx
        changed = True
        while changed:
            changed = False
            rest = []
            for u in merged:
                if not (cur[2] < u[0] - 8 or cur[0] > u[2] + 8 or cur[3] < u[1] - 8 or cur[1] > u[3] + 8):
                    cur = (min(cur[0], u[0]), min(cur[1], u[1]), max(cur[2], u[2]), max(cur[3], u[3]))
                    changed = True
                else:
                    rest.append(u)
            merged = rest
        merged.append(cur)
    boxes = sorted(merged, key=lambda b: (b[1], b[0]))[:4]
    if not boxes:
        return None
    return {"box": boxes[0], "boxes": boxes, "label": q, "kind": "vision"}


# ----------------------------------------------------------------------------- GUI
def run_gui():
    import tkinter as tk

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    import sounddevice as sd
    from vosk import Model, KaldiRecognizer, SetLogLevel

    SetLogLevel(-1)

    cfg = load_config()

    # чёрно-белая «аниме-манга» палитра: уголь, бумага и тушь
    BG = "#070709"
    BG2 = "#101012"
    BG3 = "#242428"
    FG = "#f4f4f4"
    DIM = "#8e8e95"
    ACC = "#ffffff"
    ACC2 = "#e2e2e2"
    GOOD = "#ffffff"
    ERR = "#bdbdbd"
    BORDER = "#4a4a52"
    INK = "#16161a"

    WIDTH = 372
    WIDTH_MINI = 152
    BAR_H = 48
    EXPANDED_H = 320
    R_PILL = BAR_H // 2      # форма «капсулы» в свёрнутом виде
    R_CARD = 16              # скругление в развёрнутом виде

    root = tk.Tk()
    root.title("Ира — голосовой помощник")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.98)
    root.configure(bg=BG)

    _shape = {"w": WIDTH_MINI, "h": BAR_H, "r": R_PILL}

    def _rounded_rect(cv, x1, y1, x2, y2, r, outline, width=1):
        d = 2 * r
        cv.create_arc(x1, y1, x1 + d, y1 + d, start=90, extent=90, style="arc", outline=outline, width=width)
        cv.create_arc(x2 - d, y1, x2, y1 + d, start=0, extent=90, style="arc", outline=outline, width=width)
        cv.create_arc(x2 - d, y2 - d, x2, y2, start=270, extent=90, style="arc", outline=outline, width=width)
        cv.create_arc(x1, y2 - d, x1 + d, y2, start=180, extent=90, style="arc", outline=outline, width=width)
        cv.create_line(x1 + r, y1, x2 - r, y1, fill=outline, width=width)
        cv.create_line(x1 + r, y2, x2 - r, y2, fill=outline, width=width)
        cv.create_line(x1, y1 + r, x1, y2 - r, fill=outline, width=width)
        cv.create_line(x2, y1 + r, x2, y2 - r, fill=outline, width=width)

    bg_canvas = tk.Canvas(root, bg=BG, highlightthickness=0, bd=0)
    bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)
    try:
        root.tk.call("lower", bg_canvas._w)
    except Exception:
        pass

    def _draw_frame(w, h, r):
        try:
            bg_canvas.delete("all")
            w, h = int(w), int(h)
            r = max(0, min(int(r), h // 2, w // 2))
            if w < 4 or h < 4 or r < 2:
                return
            # лёгкая тень-подложка + белый контур «тушью»
            _rounded_rect(bg_canvas, 2, 2, w - 1, h - 1, max(r - 1, 1), "#1c1c20", 2)
            _rounded_rect(bg_canvas, 1, 1, w - 2, h - 2, max(r - 1, 2), BORDER, 1)
            # блик сверху — как блик на глянцевой аниме-панели
            if w > 40:
                bg_canvas.create_line(22, 2, w - 22, 2, fill="#d8d8d8", width=1)
            # косые штрихи «манга» в правом верхнем углу
            if w > 150 and h > 44:
                bg_canvas.create_line(w - 34, 7, w - 26, 3, fill="#8e8e95", width=1)
                bg_canvas.create_line(w - 27, 9, w - 16, 3, fill="#5c5c64", width=1)
        except Exception:
            pass

    def _apply_region(w, h, r):
        """Обрезает окно по скруглённому контуру (работает и без Windows 11)."""
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            user32.GetParent.restype = wintypes.HWND
            user32.GetParent.argtypes = [wintypes.HWND]
            hwnd = user32.GetParent(root.winfo_id())
            gdi32.CreateRoundRectRgn.restype = ctypes.c_void_p
            gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 6
            user32.SetWindowRgn.restype = ctypes.c_int
            user32.SetWindowRgn.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.BOOL]
            rgn = gdi32.CreateRoundRectRgn(0, 0, int(w) + 1, int(h) + 1, int(r) * 2, int(r) * 2)
            if rgn:
                user32.SetWindowRgn(hwnd, rgn, True)
            try:
                pref = ctypes.c_int(2)  # DWMWCP_ROUND — дополнительно просим DWM (Windows 11)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
            except Exception:
                pass
        except Exception:
            pass

    def _set_shape(w, h, r=None):
        r = _shape["r"] if r is None else r
        _shape.update(w=int(w), h=int(h), r=int(r))
        _apply_region(w, h, r)
        _draw_frame(w, h, r)

    def _radius_for(h):
        # в свёрнутом виде — «капсула», в развёрнутом — карточка
        if h <= BAR_H + 1:
            return R_PILL
        if h >= EXPANDED_H - 1:
            return R_CARD
        k = (h - BAR_H) / float(max(1, EXPANDED_H - BAR_H))
        return int(round(R_PILL + (R_CARD - R_PILL) * k))

    def _on_canvas_resize(e):
        _draw_frame(e.width, e.height, _shape["r"])

    bg_canvas.bind("<Configure>", _on_canvas_resize)
    root.after(60, lambda: _set_shape(WIDTH_MINI, BAR_H, R_PILL))

    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    x = cfg.get("window_x")
    y = cfg.get("window_y")
    if not isinstance(x, int) or not isinstance(y, int):
        x = sw - WIDTH - 40
        y = 90
    x = max(0, min(x, sw - WIDTH))
    y = max(0, min(y, sh - EXPANDED_H))
    # в свёрнутом виде маленькая капсула прижата к правому краю будущей карточки
    x = max(0, min(x + (WIDTH - WIDTH_MINI), sw - WIDTH_MINI))

    state = {
        "expanded": False,
        "recording": False,
        "model": None,
        "history": list((load_memory().get("history") or [])[-16:]),
        "cur_answer": "",
        "stop_requested": False,
        "last_voice": 0.0,
        "had_voice": False,
        "final_parts": [],
        "partial": "",
        "hotkey": "Ctrl+Alt+Space",
        "screen_mode": False,
        "action_mode": False,
        "tts_buf": "",
        "pcm_parts": [],
        "last_answer": "",
        "photo_win": None,
        "memory": load_memory(),
        "busy": False,
        "follow_until": 0.0,
        "follow_silence": 0.0,
        "dialog_arm_pending": False,
        "wake_armed_until": 0.0,
        "idle_since": 0.0,
        "ui_active_until": 0.0,
        "speech_stopped": False,
        "hidden": False,
    }
    events = queue.Queue()
    _TTS["on_state"] = lambda b: events.put(("speaking", b))

    # --- виджеты -----------------------------------------------------------
    bar = tk.Frame(root, bg=BG, height=BAR_H)
    bar.pack(fill="x", side="top")
    bar.pack_propagate(False)

    # круглая аниме-аватарка вместо кнопки микрофона: клик — говорить
    _imgs = []
    try:
        _av = tk.PhotoImage(file=str(APP_DIR / "ira_avatar_bar.png"))
        _imgs.append(_av)
    except Exception:
        _av = None
    mic_cv = tk.Canvas(bar, width=36, height=36, bg=BG, highlightthickness=0, bd=0, cursor="hand2")
    mic_cv.pack(side="left", padx=(6, 6), pady=6)
    if _av is not None:
        mic_cv.create_image(18, 18, image=_av)
    mic_ring = mic_cv.create_oval(1, 1, 35, 35, outline="#6f6f77", width=1)
    mic_badge = mic_cv.create_oval(26, 26, 34, 34, fill="#6f6f77", outline=BG, width=1)
    mic_cv.bind("<Button-1>", lambda e: toggle_recording())

    def set_mic(mode):
        # mode: "idle" | "rec" | "speaking"
        try:
            if mode == "rec":
                mic_cv.itemconfig(mic_ring, outline=ACC, width=2)
                mic_cv.itemconfig(mic_badge, fill=ACC)
            elif mode == "speaking":
                mic_cv.itemconfig(mic_ring, outline=ACC, width=1)
                mic_cv.itemconfig(mic_badge, fill=ACC)
            else:
                mic_cv.itemconfig(mic_ring, outline="#6f6f77", width=1)
                mic_cv.itemconfig(mic_badge, fill="#6f6f77")
        except Exception:
            pass

    title_lbl = tk.Label(bar, text="ИРА", bg=BG, fg=ACC, font=("Bahnschrift SemiBold", 11))
    title_lbl.pack(side="left", padx=(0, 6))

    status_dot = tk.Canvas(bar, width=8, height=8, bg=BG, highlightthickness=0, bd=0)
    dot = status_dot.create_oval(1, 1, 7, 7, fill=ACC, outline="")
    status_dot.pack(side="left", padx=(0, 4))

    status_lbl = tk.Label(bar, text="Загрузка…", anchor="w", bg=BG, fg=DIM,
                          font=("Segoe UI", 9))
    status_lbl.pack(side="left", fill="x", expand=True, pady=10)

    def _bar_button(text, cmd, fg=DIM, font=("Segoe UI Symbol", 10), secondary=False):
        cv = tk.Canvas(bar, width=26, height=26, bg=BG, highlightthickness=0, bd=0, cursor="hand2")
        circ = cv.create_oval(1, 1, 25, 25, fill="", outline="")
        ic = cv.create_text(13, 13, text=text, font=font, fill=fg)
        cv._c = fg
        cv._circ = circ
        cv._ic = ic
        cv.bind("<Button-1>", lambda e: cmd())
        cv.bind("<Enter>", lambda e: cv.itemconfig(circ, fill=BG3))
        cv.bind("<Leave>", lambda e: cv.itemconfig(circ, fill=""))
        if not secondary:
            cv.pack(side="right", padx=(0, 3), pady=11)
        return cv

    def _paint_btn(b, active):
        b._c = ACC if active else DIM
        b.itemconfig(b._ic, fill=b._c)

    def _btn_text(b, text):
        b.itemconfig(b._ic, text=text)

    close_btn = _bar_button("✕", lambda: on_close(), fg=DIM)
    expand_btn = _bar_button("▴", lambda: toggle_expand(), fg=DIM)
    clear_btn = _bar_button("⌫", lambda: clear_chat(), fg=DIM, secondary=True)
    eye_btn = _bar_button("◉", lambda: toggle_screen_mode(), fg=DIM, secondary=True)
    action_btn = _bar_button("◎", lambda: toggle_action_mode(), fg=DIM, secondary=True)
    # кнопка «скрыть панель» видна всегда (и в мини-виде): панель убирается, голос работает
    hide_btn = _bar_button("—", lambda: hide_panel(), fg=DIM)
    hide_btn.pack_configure(padx=(0, 6), pady=11)

    def _show_tools(show):
        # свёрнутая панель — только микрофон, «Ира» и «Готов»; остальное — в развёрнутой карточке
        for b in (close_btn, expand_btn, clear_btn, eye_btn, action_btn):
            if show:
                b.pack(side="right", padx=(0, 3), pady=11)
            else:
                b.pack_forget()
        if show:
            status_dot.pack(side="left", padx=(0, 4), before=status_lbl)
        else:
            status_dot.pack_forget()

    _show_tools(False)

    chat_frame = tk.Frame(root, bg=BG)
    chat_text = tk.Text(
        chat_frame, height=10, wrap="word", bg=BG2, fg=FG, insertbackground=FG,
        font=("Segoe UI", 9), relief="flat", padx=10, pady=8, bd=0,
        highlightthickness=0,
        spacing1=2, spacing3=2, selectbackground="#3a3a42",
    )
    chat_text.tag_configure("me", foreground=ACC, font=("Segoe UI Semibold", 9))
    chat_text.tag_configure("ai", foreground=FG)
    chat_text.tag_configure("err", foreground=ERR)
    chat_text.tag_configure("dim", foreground=DIM)
    chat_text.configure(state="disabled")
    chat_text.pack(side="left", fill="both", expand=True, padx=(8, 8), pady=(0, 8))
    chat_text.bind("<MouseWheel>", lambda e: chat_text.yview_scroll(int(-e.delta / 120), "units"))

    placeholder = {"on": False}

    def _put_placeholder():
        chat_text.configure(state="normal")
        chat_text.delete("1.0", "end")
        chat_text.insert("end", "Скажите «Ира» — и задайте вопрос…", "dim")
        chat_text.configure(state="disabled")
        placeholder["on"] = True

    def chat_append(text, tag=None):
        chat_text.configure(state="normal")
        if placeholder["on"]:
            chat_text.delete("1.0", "end")
            placeholder["on"] = False
        chat_text.insert("end", text, tag or ())
        chat_text.see("end")
        chat_text.configure(state="disabled")

    # --- перетаскивание окна ----------------------------------------------
    drag = {"x": 0, "y": 0, "moved": False}

    def drag_start(e):
        drag["x"], drag["y"] = e.x_root - root.winfo_x(), e.y_root - root.winfo_y()
        drag["moved"] = False

    def drag_move(e):
        nx, ny = e.x_root - drag["x"], e.y_root - drag["y"]
        root.geometry(f"+{nx}+{ny}")
        drag["moved"] = True

    for w in (bar, title_lbl, status_lbl, status_dot):
        w.bind("<ButtonPress-1>", drag_start)
        w.bind("<B1-Motion>", drag_move)

    def _animate_height(target):
        cur_h = root.winfo_height() or (EXPANDED_H if state["expanded"] else BAR_H)
        cur_w = root.winfo_width() or (WIDTH if state["expanded"] else WIDTH_MINI)
        right = state.get("_anim_right")
        y_pos = state.get("_anim_y")
        if right is None:
            right = root.winfo_x() + cur_w
            y_pos = root.winfo_y()
            state["_anim_right"] = right
            state["_anim_y"] = y_pos
        step = 36 if target > cur_h else -36
        nxt_h = cur_h + step
        done = abs(cur_h - target) < 3
        if not done and ((step > 0 and nxt_h > target) or (step < 0 and nxt_h < target)):
            nxt_h = target
            done = True
        k = (nxt_h - BAR_H) / float(max(1, EXPANDED_H - BAR_H))
        k = max(0.0, min(1.0, k))
        nxt_w = int(round(WIDTH_MINI + (WIDTH - WIDTH_MINI) * k))
        if done:
            nxt_h = target
            nxt_w = WIDTH if target >= EXPANDED_H else WIDTH_MINI
            root.geometry(f"{nxt_w}x{nxt_h}+{int(right) - nxt_w}+{int(y_pos)}")
            root.update_idletasks()
            _set_shape(nxt_w, nxt_h, _radius_for(nxt_h))
            state["_anim_right"] = None
            state["_anim_y"] = None
            return
        root.geometry(f"{nxt_w}x{nxt_h}+{int(right) - nxt_w}+{int(y_pos)}")
        root.update_idletasks()
        _set_shape(nxt_w, nxt_h, _radius_for(nxt_h))
        root.after(10, lambda: _animate_height(target))

    def toggle_expand():
        state["expanded"] = not state["expanded"]
        state["idle_since"] = 0.0
        _show_tools(state["expanded"])
        if state["expanded"]:
            chat_frame.pack(fill="both", expand=True)
            _btn_text(expand_btn, "▾")
            _animate_height(EXPANDED_H)
            state["ui_active_until"] = time.time() + 1.0
        else:
            chat_frame.pack_forget()
            _btn_text(expand_btn, "▴")
            _animate_height(BAR_H)
            set_status(ready_status_text())

    def hide_panel():
        """Убрать панель с экрана совсем. Прослушивание «Ира» и голосовые ответы продолжаются."""
        try:
            if state.get("expanded"):
                state["expanded"] = False
                chat_frame.pack_forget()
                _show_tools(False)
                _btn_text(expand_btn, "▴")
                state["_anim_right"] = None
                state["_anim_y"] = None
            state["hidden"] = True
            state["idle_since"] = 0.0
            root.withdraw()
        except Exception:
            pass

    def show_panel():
        """Вернуть скрытую панель на экран."""
        if not state.get("hidden"):
            return
        state["hidden"] = False
        state["idle_since"] = time.time()
        try:
            root.deiconify()
            root.attributes("-topmost", True)
            root.lift()
            root.update_idletasks()
            w = root.winfo_width() or WIDTH_MINI
            h = root.winfo_height() or BAR_H
            _set_shape(w, h, _radius_for(h))
        except Exception:
            pass
        set_status(ready_status_text())

    def _collapse_busy():
        """Идёт запись, ответ, озвучка или Ира ждёт продолжения разговора."""
        if state.get("recording") or state.get("busy") or _TTS.get("speaking"):
            return True
        if state.get("dialog_arm_pending"):
            return True
        now = time.time()
        if float(state.get("wake_armed_until", 0.0) or 0.0) > now:
            return True
        fu = float(state.get("follow_until", 0.0) or 0.0)
        fs = float(state.get("follow_silence", 0.0) or 0.0)
        if fu > now:
            end = min(fu, fs) if 0 < fs < fu else fu
            if end > now:
                return True
        return False

    def _bump_ui(_e=None):
        state["ui_active_until"] = time.time() + 1.2

    for _evname in ("<Motion>", "<Button-1>", "<ButtonRelease-1>", "<MouseWheel>", "<Key>"):
        try:
            root.bind(_evname, _bump_ui, add="+")
        except Exception:
            pass

    def set_status(text, color=DIM):
        text = str(text)
        if not state.get("expanded") and text.startswith("Готов"):
            text = "Готов"
        status_lbl.configure(text=text, fg=color)
        try:
            status_dot.itemconfig(dot, fill=ERR if color == ERR else (GOOD if color == GOOD else ACC))
        except Exception:
            pass

    def toggle_screen_mode():
        state["screen_mode"] = not state["screen_mode"]
        _paint_btn(eye_btn, state["screen_mode"])
        if state["screen_mode"]:
            set_status("Режим экрана: следующий вопрос — со скриншотом", ACC)
        else:
            set_status(f"Готов · {state['hotkey']}")

    def toggle_action_mode():
        state["action_mode"] = not state["action_mode"]
        _paint_btn(action_btn, state["action_mode"])
        if state["action_mode"]:
            set_status("Режим действий: следующий вопрос — управление мышью/клавиатурой", ACC)
        else:
            set_status(f"Готов · {state['hotkey']}")

    def clear_chat():
        state["history"].clear()
        mem = state.get("memory")
        if mem is not None:
            mem["history"] = []
            save_memory(mem)
        chat_text.configure(state="normal")
        chat_text.delete("1.0", "end")
        chat_text.configure(state="disabled")
        _put_placeholder()
        set_status("Готов")

    def on_close():
        # window_x храним для развёрнутой ширины, чтобы позиция не «уползала» между запусками
        try:
            cfg["window_x"] = root.winfo_x() + root.winfo_width() - WIDTH
        except Exception:
            cfg["window_x"] = root.winfo_x()
        cfg["window_y"] = root.winfo_y()
        save_config(cfg)
        try:
            _GUI_HOOKS["cursor"] = None
            cursor.hide()
            cursor.close()
            pointer.close()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    # --- загрузка модели Vosk в фоне --------------------------------------
    def load_vosk():
        try:
            m = Model(cfg["vosk_model"])
            events.put(("model_loaded", m))
        except Exception as e:  # noqa: BLE001
            events.put(("model_error", str(e)))

    threading.Thread(target=load_vosk, daemon=True).start()

    # --- запись и распознавание -------------------------------------------
    audio_q = queue.Queue()
    stream_holder = {"stream": None}
    rec_holder = {"rec": None, "thread": None}

    def audio_cb(indata, frames, time_info, status):
        audio_q.put(bytes(indata))

    def _full_transcript():
        parts = list(state["final_parts"])
        if state["partial"]:
            parts.append(state["partial"])
        return " ".join(p for p in parts if p).strip()

    def rec_worker():
        rec = rec_holder["rec"]
        while True:
            try:
                data = audio_q.get(timeout=0.1)
            except queue.Empty:
                if state["stop_requested"]:
                    break
                continue
            if data is None:
                break
            state["pcm_parts"].append(data)
            # громкость для авто-остановки
            try:
                import array
                arr = array.array("h")
                arr.frombytes(data)
                if arr:
                    rms = math.sqrt(sum(x * x for x in arr) / len(arr))
                    if rms > 450:
                        state["last_voice"] = time.time()
                        state["had_voice"] = True
            except Exception:
                pass
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                txt = (res.get("text") or "").strip()
                if txt:
                    state["final_parts"].append(txt)
                state["partial"] = ""
                events.put(("partial", _full_transcript()))
            else:
                res = json.loads(rec.PartialResult())
                p = (res.get("partial") or "").strip()
                if p != state["partial"]:
                    state["partial"] = p
                    events.put(("partial", _full_transcript()))
        # финал
        try:
            res = json.loads(rec.FinalResult())
            txt = (res.get("text") or "").strip()
            if txt:
                state["final_parts"].append(txt)
        except Exception:
            pass
        full = " ".join(state["final_parts"]).strip()
        # Улучшенное распознавание: прогоняем запись через sherpa-onnx zipformer-ru
        if str(cfg.get("stt_engine", "sherpa")).lower() == "sherpa":
            try:
                raw = b"".join(state.get("pcm_parts") or [])
                txt2 = sherpa_transcribe(raw, cfg)
                if txt2 is not None and txt2.strip():
                    full = txt2.strip()
            except Exception:
                pass
        events.put(("final", full))

    def start_recording():
        if state["recording"]:
            return
        if state["model"] is None:
            set_status("Модель ещё загружается…", DIM)
            return
        try:
            rec = KaldiRecognizer(state["model"], 16000)
        except Exception as e:  # noqa: BLE001
            set_status(f"Ошибка Vosk: {e}", ERR)
            return
        state.update(recording=True, stop_requested=False, final_parts=[], partial="",
                     had_voice=False, last_voice=time.time(), pcm_parts=[])
        rec_holder["rec"] = rec
        try:
            st = sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                                device=cfg.get("input_device"), blocksize=1600,
                                callback=audio_cb)
            st.start()
        except Exception as e:  # noqa: BLE001
            state["recording"] = False
            set_status(f"Микрофон недоступен: {e}", ERR)
            return
        stream_holder["stream"] = st
        th = threading.Thread(target=rec_worker, daemon=True)
        rec_holder["thread"] = th
        th.start()
        set_mic("rec")
        set_status("Слушаю… говорите", ACC)
        if not state["expanded"] and not state.get("hidden"):
            toggle_expand()

    def stop_recording():
        if not state["recording"]:
            return
        state["recording"] = False
        state["stop_requested"] = True
        audio_q.put(None)
        st = stream_holder.get("stream")
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
            stream_holder["stream"] = None
        set_mic("idle")
        set_status("Распознаю…")

    def toggle_recording():
        if state["recording"]:
            stop_recording()
        else:
            start_recording()

    # --- отправка в Ollama -------------------------------------------------
    def _sys_prompt():
        mem_txt = memory_text(state.get("memory") or {})
        return cfg["system_prompt"] + (" " + mem_txt if mem_txt else "")

    def _looks_like_loop(s):
        """Текст выглядит как зацикливание модели: один символ подряд или повтор фразы."""
        t = "".join(str(s or "").split())
        if len(t) < 8:
            return False
        if len(set(t)) == 1:
            return True
        if len(t) >= 30:
            for L in range(1, 12):
                if t == (t[:L] * (len(t) // L + 1))[:len(t)]:
                    return True
        return False

    def _ollama_unload(model):
        """Сбросить «залипшую» модель из памяти (лечит сбой token repeat limit)."""
        try:
            import requests
            requests.post(cfg["ollama_url"].rstrip("/") + "/api/generate",
                          json={"model": model, "keep_alive": 0}, timeout=30)
        except Exception:
            pass

    def ask_ollama(text, with_screen=False):
        state["history"].append({"role": "user", "content": text})
        state["cur_answer"] = ""
        state["busy"] = True
        if with_screen:
            set_status("Смотрю на экран…", ACC)
        else:
            set_status("Думаю…", ACC)
        chat_append("\n", None)

        def worker():
            import requests
            base = cfg["ollama_url"].rstrip("/")
            try:
                messages = [{"role": "system", "content": _sys_prompt()}] + state["history"][-16:]
                model = cfg["model"]
                if with_screen:
                    try:
                        img_path = grab_screen(str(APP_DIR / "last-screen.png"),
                                               int(cfg.get("vision_max_side", 1000)))
                        img_b64 = base64.b64encode(open(img_path, "rb").read()).decode("ascii")
                        messages = [dict(m) for m in messages]
                        messages[-1]["images"] = [img_b64]
                        messages[0]["content"] += " Пользователь приложил скриншот экрана — ответь на вопрос по нему."
                        model = cfg.get("vision_model", "qwen2.5vl:3b")
                    except Exception as e:  # noqa: BLE001
                        events.put(("error", "скриншот: %s" % e))
                        return
                for attempt in (1, 2):
                    retry = False
                    acc = ""
                    flushed = False
                    r = requests.post(
                        base + "/api/chat",
                        json={"model": model, "messages": messages, "stream": True, "keep_alive": "30m",
                              "options": {"num_ctx": 4096}},
                        stream=True,
                        timeout=(5, 900),
                    )
                    r.raise_for_status()
                    for line in r.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        try:
                            j = json.loads(line)
                        except Exception:
                            continue
                        if j.get("error"):
                            retry = True
                            break
                        msg = j.get("message") or {}
                        piece = msg.get("content") or ""
                        if piece:
                            acc += piece
                            if not flushed:
                                if _looks_like_loop(acc):
                                    retry = True
                                    break
                                if len(acc) >= 16:
                                    flushed = True
                                    events.put(("delta", acc))
                                continue
                            events.put(("delta", piece))
                        if j.get("done"):
                            break
                    if not retry and not flushed and acc:
                        if _looks_like_loop(acc):
                            retry = True
                        else:
                            events.put(("delta", acc))
                    if retry:
                        if attempt == 1:
                            # сброс «залипшей» модели и одна повторная попытка
                            _ollama_unload(model)
                            time.sleep(1.0)
                            continue
                        events.put(("error", "модель зациклилась, попробуйте ещё раз"))
                        return
                    events.put(("done", ""))
                    return
            except Exception as e:  # noqa: BLE001
                events.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def ask_agent(text):
        state["history"].append({"role": "user", "content": text})
        state["cur_answer"] = ""
        state["busy"] = True
        set_status("Выполняю…", ACC)
        chat_append("\n", None)

        def worker():
            try:
                answer = agent_chat(text, cfg, on_note=lambda note: events.put(("note", note)))
                events.put(("delta", answer))
                events.put(("done", ""))
            except Exception as e:  # noqa: BLE001
                events.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # --- просмотр фото поверх всех окон ------------------------------------
    def close_photo():
        w = state.get("photo_win")
        if w is not None:
            try:
                w.destroy()
            except Exception:
                pass
            state["photo_win"] = None

    def show_photo(path, caption=""):
        try:
            from PIL import Image, ImageTk
            close_photo()
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            img = Image.open(path)
            if getattr(img, "is_animated", False):
                try:
                    img.seek(0)
                except Exception:
                    pass
            img = img.convert("RGB")
            w0, h0 = img.size
            mw, mh = int(sw * 0.78), int(sh * 0.78)
            k = min(mw / float(w0), mh / float(h0), 1.0)
            if k < 1.0:
                img = img.resize((max(1, int(w0 * k)), max(1, int(h0 * k))), Image.LANCZOS)
            elif max(w0, h0) < 500:
                k2 = min(600.0 / max(w0, h0), 2.0)
                img = img.resize((max(1, int(w0 * k2)), max(1, int(h0 * k2))), Image.LANCZOS)
            w, h = img.size
            imgtk = ImageTk.PhotoImage(img)
            win = tk.Toplevel(root)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.configure(bg=BG)
            x = (sw - w) // 2
            y = max(0, (sh - h) // 2 - 12)
            win.geometry(f"{w}x{h}+{x}+{y}")
            lbl = tk.Label(win, image=imgtk, bd=0, bg=BG)
            lbl.image = imgtk
            lbl.pack(fill="both", expand=True)
            cap = tk.Label(win, text=("  " + (caption or "фото") + "   ·   клик — закрыть  "),
                           bg=BG2, fg=FG, font=("Segoe UI", 9), pady=4)
            cap.place(relx=0.0, rely=1.0, anchor="sw")
            for wdg in (lbl, cap, win):
                wdg.bind("<Button-1>", lambda e: close_photo())
            win.bind("<Escape>", lambda e: close_photo())
            win.focus_force()
            win.lift()
            win.after(150, lambda: (win.attributes("-topmost", True), win.lift()))
            state["photo_win"] = win
            return True
        except Exception as e:
            events.put(("error", "фото: %s" % e))
            return False

    _GUI_HOOKS["photo"] = lambda path, caption="": events.put(("photo", (path, caption or "")))

    # --- видимая мышка Иры ---------------------------------------------------
    cursor = _make_cursor(root, tk, {"ACC": ACC, "ACC2": ACC2, "GOOD": GOOD})
    _GUI_HOOKS["cursor"] = lambda kind, data: events.put(("cursor", (kind, data)))
    # --- рамка-указка «вот здесь» -------------------------------------------
    pointer = _make_pointer(root, tk, {"ACC": ACC, "ACC2": ACC2})

    def _cursor_event(kind, data):
        try:
            if kind == "show":
                if data:
                    cursor.show(data[0], data[1])
                else:
                    cursor.show()
            elif kind == "move":
                cursor.move(data[0], data[1], data[2] if len(data) > 2 else 0.3)
            elif kind == "click":
                cursor.click(data[0], data[1], data[2] if len(data) > 2 else "left",
                             data[3] if len(data) > 3 else 1)
            elif kind == "drag":
                cursor.drag(data[0], data[1], data[2], data[3],
                            data[4] if len(data) > 4 else 0.5,
                            data[5] if len(data) > 5 else "left")
            elif kind == "scroll":
                cursor.scroll(data[0], data[1], data[2] if len(data) > 2 else 0)
            elif kind == "hide":
                cursor.hide()
        except Exception:
            pass

    def show_gif(path, caption=""):
        """Показывает анимированную гифку поверх всех окон (как фото)."""
        try:
            from PIL import Image, ImageTk
            close_photo()
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            img = Image.open(path)
            frames = []
            try:
                n = getattr(img, "n_frames", 1)
            except Exception:
                n = 1
            durations = []
            for i in range(min(int(n or 1), 120)):
                img.seek(i)
                fr = img.convert("RGB")
                w0, h0 = fr.size
                mw, mh = int(sw * 0.6), int(sh * 0.6)
                k = min(mw / float(w0), mh / float(h0), 1.0)
                if k < 1.0:
                    fr = fr.resize((max(1, int(w0 * k)), max(1, int(h0 * k))), Image.LANCZOS)
                frames.append(ImageTk.PhotoImage(fr))
                try:
                    durations.append(max(20, int(img.info.get("duration", 100))))
                except Exception:
                    durations.append(100)
            if not frames:
                return False
            win = tk.Toplevel(root)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.configure(bg=BG)
            w, h = frames[0].width(), frames[0].height()
            x = (sw - w) // 2
            y = max(0, (sh - h) // 2 - 12)
            win.geometry(f"{w}x{h}+{x}+{y}")
            lbl = tk.Label(win, image=frames[0], bd=0, bg=BG)
            lbl.image = frames[0]
            lbl.pack(fill="both", expand=True)
            cap = tk.Label(win, text=("  " + (caption or "гифка") + "   ·   клик — закрыть  "),
                           bg=BG2, fg=FG, font=("Segoe UI", 9), pady=4)
            cap.place(relx=0.0, rely=1.0, anchor="sw")
            for wdg in (lbl, cap, win):
                wdg.bind("<Button-1>", lambda e: close_photo())
            win.bind("<Escape>", lambda e: close_photo())
            win.focus_force()
            win.lift()
            win.after(150, lambda: (win.attributes("-topmost", True), win.lift()))
            state["photo_win"] = win

            def _anim(i=0):
                try:
                    if state.get("photo_win") is not win:
                        return
                    lbl.configure(image=frames[i])
                    lbl.image = frames[i]
                    win.after(durations[i], _anim, (i + 1) % len(frames))
                except Exception:
                    pass

            if len(frames) > 1:
                win.after(durations[0], _anim, 1 % len(frames))
            return True
        except Exception as e:
            events.put(("error", "гифка: %s" % e))
            return False

    # --- быстрые локальные команды (без ИИ, мгновенно) ---------------------
    import re as _re

    def _play_music(query, mode="music"):
        """Ищет на YouTube и запускает воспроизведение (музыка или видео)."""
        q = (query or "").strip()
        if not q:
            return None
        set_status("Ищу на YouTube…", ACC)
        results = yt_search(q, 6)
        if not results:
            return None
        pick = yt_pick(results, prefer_music=(mode == "music"))
        if not pick or not pick.get("url"):
            return None
        state["last_media"] = pick
        vurl = pick["url"]
        if mode == "music":
            vurl = vurl + ("&" if "?" in vurl else "?") + "autoplay=1"
        try:
            import webbrowser
            webbrowser.open(vurl)
        except Exception:
            pass
        title = (pick.get("title") or "").strip()
        return f"Включаю: {title}."

    def _search_media_worker(mode, query):
        try:
            if mode == "gif":
                path = fetch_gif_web(query)
                events.put(("gif_result", (query, path)))
            else:
                reply = _play_music(query, mode)
                events.put(("media_result", (mode, query, reply)))
        except Exception as e:
            events.put(("media_result", (mode, query, "ошибка поиска: %s" % e)))

    def _web_search_worker(query):
        try:
            res = web_search(query, 5)
            events.put(("web_result", (query, res)))
        except Exception:
            events.put(("web_result", (query, [])))

    def _warm_vision(cfg):
        """Прогрев модели зрения в фоне после старта: первый реальный вызов тогда не ждёт загрузку.
        Держим модель горячей: каждые 25 минут на всякий случай шлём лёгкий запрос (keep_alive 30m)."""
        try:
            import io
            import requests
            from PIL import Image
            base = str(cfg.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
            model = str(cfg.get("vision_model") or "qwen2.5vl:3b")
            body = {"model": model, "stream": False, "keep_alive": "30m",
                    "messages": [{"role": "user", "content": "Ответь одним словом: нет.",
                                  "images": [base64.b64encode(open(str(APP_DIR / "last-screen.png"), "rb").read()).decode("ascii")]}],
                    "options": {"num_ctx": 4096, "temperature": 0, "num_predict": 2}}
            if "qwen3" in model.lower():
                body["think"] = False
            r = requests.post(base + "/api/chat", json=body, timeout=(5, 60))
            if r.status_code != 200:
                raise RuntimeError("warmup %s" % r.status_code)
            (r.json().get("message") or {}).get("content")
        except Exception:
            pass

    def _ensure_vision_warm(cfg):
        """Если модель зрения давно не грели (или её не греем вообще), запросим лёгкий ответ, чтобы включить слой."""
        _warm_vision(cfg)

    def _fast_screen_answer(text):
        """Быстрый короткий ответ про экран без тяжёлого зрения: «что видно» → просто сообщить, что экран смотрит."""
        t = (text or "").lower().replace("ё", "е")
        tk = " ".join(t.replace(",", " ").split())
        for kw in ("посмотри", "посмотрю", "погляд", "что на экране", "что видно", "что показано", "покажи экран", "что открыто", "картинка"):
            if kw in tk:
                return "Смотрю на экран."
        return None

    def _where_worker(query, orig_text):
        try:
            res = _locate_on_screen(query)
            if not res:
                _ensure_vision_warm(cfg)
                # окно/значок не нашли — ищем среди видимых объектов (игра, картинка, фото) зрением
                try:
                    res = _vision_locate(query, cfg)
                except Exception:
                    res = None
                if not res:
                    res = {"not_found": True, "label": query, "kind": "vision"}
            events.put(("where_result", (query, orig_text, res)))
        except Exception:
            events.put(("where_result", (query, orig_text, None)))

    def _num_from_word(w):
        w = str(w or "").lower().replace("ё", "е")
        try:
            return int(w)
        except Exception:
            pass
        m = {"один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
             "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
             "пятнадцать": 15, "двадцать": 20, "тридцать": 30, "сорок": 40,
             "пятьдесят": 50, "шестьдесят": 60, "полчаса": 30, "минуту": 1, "минутку": 1}
        return m.get(w)

    def _parse_timer_sec(t):
        m = _re.search(r"(?:на|через)\s+([а-яa-z0-9]+)(?:\s+(минут[а-я]*|мин|час[а-я]*|секунд[а-я]*|сек))?", t)
        if m:
            val = _num_from_word(m.group(1))
            unit = m.group(2) or "минут"
        else:
            m = _re.search(r"(\d+)\s*(минут[а-я]*|мин|час[а-я]*|секунд[а-я]*|сек)", t)
            if not m:
                return None
            val = int(m.group(1))
            unit = m.group(2) or "минут"
        if not val:
            return None
        if unit.startswith("час"):
            return val * 3600
        if unit.startswith("сек"):
            return val
        return val * 60

    def _timer_fire():
        try:
            import winsound
            for f in (880, 1100, 880, 1100):
                winsound.Beep(f, 140)
        except Exception:
            pass
        chat_append("\n⏰ Таймер!", "ai")
        try:
            tts_enqueue("Время вышло!", cfg)
        except Exception:
            pass
        set_status(ready_status_text())

    _OPEN_APPS = {"блокнот": "notepad", "калькулятор": "calc", "проводник": "explorer",
                  "paint": "mspaint", "пейнт": "mspaint", "диспетчер задач": "taskmgr",
                  "настройки": "ms-settings:", "терминал": "wt", "консоль": "cmd",
                  "камера": "microsoft.windows.camera:", "камеру": "microsoft.windows.camera:",
                  "word": "winword", "ворд": "winword", "excel": "excel", "эксель": "excel"}
    _OPEN_SITES = {"ютуб": "https://www.youtube.com", "youtube": "https://www.youtube.com",
                   "вконтакте": "https://vk.com", "вк": "https://vk.com",
                   "яндекс": "https://ya.ru", "гугл": "https://google.com", "google": "https://google.com",
                   "телеграм": "https://web.telegram.org", "телеграмм": "https://web.telegram.org",
                   "дискорд": "https://discord.com/app", "почта": "https://mail.ru", "почту": "https://mail.ru"}

    def fast_handle(text):
        """Быстрые команды: выполняются локально, без ожидания ИИ. None — не команда."""
        t = (text or "").lower().replace("ё", "е").strip().strip(" .!?,")
        if not t:
            return None
        # стоп-озвучка
        if t in ("замолчи", "помолчи", "тихо", "стоп", "хватит", "заткнись",
                 "перестань", "прекрати", "достаточно", "стоп стоп"):
            state["speech_stopped"] = True
            tts_interrupt()
            if not state.get("busy") and not state.get("recording"):
                set_status(ready_status_text())
            return ""
        if t in ("привет", "привет ира", "здравствуй", "добрый день", "доброе утро", "добрый вечер"):
            return "Привет! Я на связи."
        if t in ("спасибо", "благодарю", "спасибо ира"):
            return "Пожалуйста!"
        if any(k in t for k in ("что ты умеешь", "что умеешь", "список команд", "помощь", "команды")):
            return ("Я умею управлять музыкой и громкостью, показывать фото и гифки, искать в интернете, "
                    "показывать на экране, где что находится (обвожу рамкой), создавать папки, ставить таймер, "
                    "делать скриншот и открывать программы. Кнопка «—» прячет панель — голосом я продолжаю "
                    "отвечать; вернуть: «Ира, покажи панель». Попробуйте: «где Яндекс Браузер», "
                    "«покажи гифку кота», «таймер на пять минут».")
        # --- скрыть / вернуть панель ---
        if any(k in t for k in ("скрой панель", "скройся", "спрячь панель", "спрячься", "убери панель",
                                "скрой окно", "спрячь окно")):
            if not state.get("hidden"):
                hide_panel()
            return "Хорошо, я спряталась. Скажите «Ира», когда понадоблюсь."
        if any(k in t for k in ("покажи панель", "верни панель", "открой панель", "покажись", "вернись",
                                "покажи окно", "открой окно", "верни окно", "покажи себя")):
            show_panel()
            return "Вот я."
        if t in ("повтори", "повтори еще раз", "скажи еще раз"):
            last = state.get("last_answer") or ""
            if last:
                tts_enqueue(last, cfg)
            return ""
        # --- память о пользователе ---
        m_name = _re.search(r"меня зовут\s+([а-яa-z-]+)", t)
        if m_name:
            nm = m_name.group(1).strip().capitalize()
            mem = state.get("memory") or {}
            mem.setdefault("profile", {})["name"] = nm
            state["memory"] = mem
            save_memory(mem)
            return f"Запомнила, вас зовут {nm}."
        m_from = _re.search(r"\bя\s+из\s+(.+)", t)
        if m_from:
            fr = m_from.group(1).strip(" .")
            if fr and len(fr) <= 60:
                fr = fr[0].upper() + fr[1:]
                mem = state.get("memory") or {}
                mem.setdefault("profile", {})["from"] = fr
                state["memory"] = mem
                save_memory(mem)
                return f"Запомнила: вы из {fr}."
        if t.startswith(("запомни", "запомнить")):
            fact = _re.sub(r"^запомни(ть)?[\s,:.-]*", "", t).strip(" .")
            if fact:
                fact = fact[0].upper() + fact[1:]
                mem = state.get("memory") or {}
                mem.setdefault("facts", []).append(fact)
                state["memory"] = mem
                save_memory(mem)
                return f"Запомнила: {fact}."
        if any(k in t for k in ("как меня зовут", "как меня звать")):
            nm = ((state.get("memory") or {}).get("profile") or {}).get("name")
            return f"Вас зовут {nm}." if nm else "Я пока не знаю, как вас зовут."
        if any(k in t for k in ("что ты обо мне знаешь", "что ты про меня знаешь",
                                "что ты помнишь", "что обо мне помнишь", "что ты обо мне помнишь")):
            txt = memory_text(state.get("memory") or {}).strip()
            return txt if txt else "Пока я мало о вас знаю."
        # --- поиск в интернете ---
        m_open = _re.search(r"открой\s+(перв|втор|трет|четверт|пят|[1-5])", t)
        if m_open and state.get("web_results"):
            key = m_open.group(1)
            idx = {"перв": 0, "1": 0, "втор": 1, "2": 1, "трет": 2, "3": 2, "четверт": 3, "4": 3, "пят": 4, "5": 4}.get(key, 0)
            res = state["web_results"]
            if 0 <= idx < len(res):
                r = res[idx]
                try:
                    import webbrowser
                    webbrowser.open(r["url"])
                except Exception:
                    pass
                return f"Открываю: {r['title']}."
        web_q = None
        m = _re.search(r"(?:найди|поищи|поискать|посмотри|узнай|глянь)\s+(?:мне\s+)?(?:в\s+)?(?:интернете|сети|браузере|гугле|гугл|яндексе|google|yandex)\s*(.*)", t)
        if m and m.group(1).strip(" .,"):
            web_q = m.group(1).strip(" .,")
        if not web_q:
            m = _re.search(r"^(?:загугли|погугли)\s+(.+)", t)
            if m:
                web_q = m.group(1).strip(" .,")
        if not web_q:
            m = _re.search(r"(?:где|как)\s+(?:мне\s+)?(?:можно\s+)?скачать\s+(.+)", t)
            if m:
                web_q = "скачать " + m.group(1).strip(" .,")
        if not web_q:
            m = _re.search(r"(?:мне\s+)?(?:нужно|надо|хочу)\s+(?:что-нибудь\s+|что нибудь\s+)?скачать\s+(.+)", t)
            if m:
                web_q = "скачать " + m.group(1).strip(" .,")
        if not web_q:
            m = _re.match(r"скачай\s+(.+)", t)
            if m:
                web_q = "скачать " + m.group(1).strip(" .,")
        if web_q:
            state["busy"] = True
            chat_append("ИИ: ", "ai")
            chat_append("Ищу в интернете…\n", "dim")
            set_status("Ищу в интернете…", ACC)
            threading.Thread(target=_web_search_worker, args=(web_q,), daemon=True).start()
            return ""
        # --- музыка / медиа ---
        has_music_word = any(k in t for k in ("музык", "трек", "песн", "плейлист", "песенк"))
        play_words = any(k in t for k in ("включ", "поставь", "заиграй", "найди", "найти", "поищи", "найди мне",
                                          "дай мне", "хочу послушать", "послушать", "послушай", "можно"))
        if has_music_word and any(k in t for k in ("найди", "найти", "поищи", "хочу послушать", "послушать",
                                                   "послушай", "включ", "поставь", "заиграй", "дай мне", "напиши")):
            m = _re.search(r"(?:музык[ауеу]?|трек|песн[юия]?|плейлист|песенк[ауи]?)\s*(?:с названием|под названием)?\s*(.*)", t)
            q = (m.group(1) if m else "").strip(" .")
            q = _re.sub(r"^(?:мне|пожалуйста|какую-нибудь|какую нибудь|что-нибудь|что нибудь|или чё|или че|по типу|типа)\s*", "", q).strip()
            q = _re.sub(r"\s*(?:вот такую вот|вот такую|вот такую музыку)\s*$", "", q).strip(" .")
            if q:
                state["busy"] = True
                chat_append("ИИ: ", "ai")
                chat_append("Ищу на YouTube…\n", "dim")
                threading.Thread(target=_search_media_worker, args=("music", q), daemon=True).start()
                return ""
            if "моргенштерн" in t or "morgenshtern" in t:
                state["busy"] = True
                chat_append("ИИ: ", "ai")
                chat_append("Ищу на YouTube…\n", "dim")
                threading.Thread(target=_search_media_worker, args=("music", "Моргенштерн"), daemon=True).start()
                return ""
        if (has_music_word or t in ("пауза", "играй", "продолжи", "останови", "дальше", "следующий", "предыдущий")
                or t.startswith(("продолжи", "останови", "выключи"))):
            if any(k in t for k in ("следующ", "дальше", "переключ", "другой")):
                _exec_action("media", {"action": "next"})
                return "Следующий трек."
            if any(k in t for k in ("предыдущ", "назад")):
                _exec_action("media", {"action": "prev"})
                return "Предыдущий трек."
            if any(k in t for k in ("пауз", "останов", "стоп", "выключ", "хватит")):
                _exec_action("media", {"action": "playpause"})
                return "Пауза."
            if any(k in t for k in ("продолж", "играй", "включ", "заиграй", "поставь", "давай")):
                _exec_action("media", {"action": "playpause"})
                return "Продолжаю."
            return None
        # --- видео ---
        if ((any(k in t for k in ("видео", "ролик", "смотреть", "посмотреть", "видеоролик"))
                and any(k in t for k in ("найди", "включ", "поставь", "покажи", "найти", "запусти", "дай")))
                or (any(k in t for k in ("найди", "включ", "поставь"))
                    and any(k in t for k in ("на ютубе", "на youtube", "ютубе", "youtube")))):
            q = t
            q = _re.sub(r"^(?:найди|найти|включи|включ|поставь|покажи|запусти)\s+(?:мне\s+)?", "", q)
            q = _re.sub(r"\b(?:видео|видеоролик|ролик|на ютубе|на youtube|ютубе|youtube|посмотреть|смотреть|пожалуйста)\b", " ", q)
            q = " ".join(q.split()).strip(" .")
            if q:
                state["busy"] = True
                chat_append("ИИ: ", "ai")
                chat_append("Ищу видео на YouTube…\n", "dim")
                threading.Thread(target=_search_media_worker, args=("video", q), daemon=True).start()
                return ""
        # --- гифки ---
        if _re.search(r"гиф|гивк|гипк|gif", t):
            if any(k in t for k in ("закрой", "убери", "спрячь")):
                close_photo()
                return "Закрыла."
            q = _re.sub(r"\b(?:найди|найти|покажи|включи|открой|дай|поищи|мне|пожалуйста|про|с|"
                        r"смешн\w*|гифк\w*|гиф\w*|гивк\w*|гипк\w*|gif\w*|ира)\b", " ", t)
            q = " ".join(q.split()).strip(" .,")
            state["busy"] = True
            chat_append("ИИ: ", "ai")
            chat_append("Ищу гифку…\n", "dim")
            threading.Thread(target=_search_media_worker, args=("gif", q or "смешная"), daemon=True).start()
            return ""
        # --- «где ...?» — найти на экране и обвести рамкой со стрелкой ---
        tw = " ".join(t.replace(",", " ").split())
        mw = None
        mw = _re.match(
            r"^(?:покажи|найди|подскажи)\s+(?:мне\s+)?где(?:\s+(?:находится|находятся|находить|найти|тут|здесь|"
            r"на\s+экране|на\s+рабочем\s+столе|у\s+меня))*\s+(.+)$", tw)
        if not mw:
            mw = _re.match(
                r"^где(?:\s+(?:находится|находятся|находить|найти|тут|здесь|на\s+экране|"
                r"на\s+рабочем\s+столе|у\s+меня))*\s+(.+)$", tw)
        if not mw:
            mw = _re.match(r"^(?:покажи|найди)\s+(?:мне\s+)?на\s+экране\s+(.+)$", tw)
        if mw:
            wq = (mw.group(1) or "").strip(" .")
            wq = _re.sub(r"^(?:мне|пожалуйста)\s+", "", wq).strip(" .")
            if wq and "скачать" not in wq:
                # быстрый ответ сразу: ОС-поиск (окна/значки) почти мгновенный; зрение — в фоне с ранним статусом
                state["busy"] = True
                quick = ("Ищу на экране…", "Смотрю на экран…")
                chat_append("ИИ: ", "ai")
                chat_append(quick[0] + "\n", "dim")
                set_status(quick[1], ACC)
                threading.Thread(target=_where_worker, args=(wq, text), daemon=True).start()
                return ""
        # --- громкость ---
        if "громче" in t or ("громкост" in t and any(k in t for k in ("увелич", "подним", "прибав", "больше", "наверх"))):
            _exec_action("volume", {"action": "up", "steps": 5})
            return "Сделала громче."
        if "тише" in t or ("громкост" in t and any(k in t for k in ("убав", "сниз", "уменьш", "меньше", "вниз"))):
            _exec_action("volume", {"action": "down", "steps": 5})
            return "Сделала тише."
        if any(k in t for k in ("выключи звук", "без звука", "включи звук", "мут")):
            _exec_action("volume", {"action": "mute"})
            return "Переключила звук."
        # --- скриншот ---
        if "скриншот" in t or ("скрин" in t and "сделай" in t):
            try:
                outdir = Path(_home()) / "Pictures" / "Screenshots"
                outdir.mkdir(parents=True, exist_ok=True)
                fn = outdir / time.strftime("screenshot_%H-%M-%S.png")
                grab_screen(str(fn), 2560)
                return "Скриншот сохранён в Изображения."
            except Exception as e:
                return "Не получилось сделать скриншот: %s" % e
        # --- время и дата ---
        if any(k in t for k in ("который час", "сколько времени", "который сейчас час")) or t == "время":
            lt = time.localtime()
            return "Сейчас %d:%02d." % (lt.tm_hour, lt.tm_min)
        if any(k in t for k in ("какое сегодня число", "какое число", "какая сегодня дата", "какая дата", "какое сегодня")):
            lt = time.localtime()
            months = ["января", "февраля", "марта", "апреля", "мая", "июня",
                      "июля", "августа", "сентября", "октября", "ноября", "декабря"]
            days = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
            return "Сегодня %d %s %d года, %s." % (lt.tm_mday, months[lt.tm_mon - 1], lt.tm_year, days[lt.tm_wday])
        # --- папка на рабочем столе ---
        if "папк" in t and any(k in t for k in ("создай", "сделай", "создать", "организуй", "новая", "заведи")):
            m = _re.search(r"папк[ауе]?(?:\s+(?:с названием|под названием|названием))?\s*(.*)", t)
            name = (m.group(1) if m else "").strip()
            name = _re.sub(r"\s*(?:на|в)\s+(?:рабочем столе|десктопе|рабочем|столе)\b.*$", "", name).strip(" .")
            if not name:
                name = "Новая папка"
            name = name[0].upper() + name[1:]
            try:
                desktop = Path(os.environ.get("USERPROFILE") or _home()) / "Desktop"
                p = desktop / name
                if p.exists():
                    return f"Папка «{name}» уже есть на рабочем столе."
                p.mkdir(parents=True, exist_ok=True)
                return f"Создала папку «{name}» на рабочем столе."
            except Exception as e:
                return "Не получилось создать папку: %s" % e
        # --- фото ---
        wants_photo = any(k in t for k in ("фотк", "фото", "картинк", "изображени", "снимок"))
        if wants_photo and any(k in t for k in ("закрой", "убери", "спрячь")):
            close_photo()
            return "Закрыла."
        if "рабочий стол" in t and any(k in t for k in ("покажи", "открой", "сверни")):
            _exec_action("press_key", {"keys": "win+d"})
            return "Показала рабочий стол."
        subject = None
        if wants_photo and any(k in t for k in ("найди", "покажи", "открой", "найти", "дай")):
            m = _re.search(r"(?:фотк[уиа]|фото|картинк[уиа]|изображени[ея]|снимок)\s*(?:с\s+)?(.+)", t)
            if m:
                subject = m.group(1).strip()
        if subject is None and any(k in t for k in ("покажи", "найди")):
            m = _re.search(r"(?:покажи|найди)\s+(?:мне\s+)?(.+)", t)
            if m:
                cand = m.group(1).strip()
                if not any(k in cand for k in ("рабочий стол", "экран", "погоду", "погода", "файл", "папк", "документ")):
                    subject = cand
        if subject:
            subject = _re.sub(r"\b(мне|пожалуйста|животного|зверя)\b", "", subject).strip(" .")
            subject = _re.sub(r"^(?:в интернете|в сети)\s+", "", subject).strip()
            if subject and len(subject) <= 40:
                # ищем в фоне, чтобы окно не подвисало
                state["busy"] = True
                set_status("Ищу фото…", ACC)

                def _photo_worker(subj=subject):
                    path = None
                    try:
                        path = find_photo_local(subj) or fetch_photo_web(subj)
                    except Exception:
                        path = None
                    events.put(("photo_result", (subj, path)))

                threading.Thread(target=_photo_worker, daemon=True).start()
                return f"Секунду, ищу фото: {subject}."
        # --- открыть программу или сайт ---
        if t.startswith(("открой", "запусти", "включи ")) and "музык" not in t:
            target = _re.sub(r"^(открой|запусти|включи)\s+", "", t).strip()
            for k, v in _OPEN_APPS.items():
                if k in target:
                    try:
                        os.startfile(v)
                        return f"Открываю {k}."
                    except Exception as e:
                        return "Не получилось открыть: %s" % e
            for k, v in _OPEN_SITES.items():
                if k in target:
                    try:
                        import webbrowser
                        webbrowser.open(v)
                        return f"Открываю {k}."
                    except Exception as e:
                        return "Не получилось открыть: %s" % e
        # --- блокировка ---
        if any(k in t for k in ("заблокируй", "заблокировать")) and any(k in t for k in ("компьютер", "пк", "экран", "систему")):
            _exec_action("lock_pc", {})
            return "Блокирую компьютер."
        # --- таймер ---
        if any(k in t for k in ("таймер", "напомни", "напоминание")):
            sec = _parse_timer_sec(t)
            if sec and sec > 0:
                sec = min(sec, 12 * 3600)
                root.after(int(sec * 1000), _timer_fire)
                if sec >= 3600 and sec % 3600 == 0:
                    return f"Таймер на {sec // 3600} ч."
                if sec >= 60 and sec % 60 == 0:
                    return f"Таймер на {sec // 60} мин."
                return f"Таймер на {sec} сек."
        return None

    def on_final(text):
        text = (text or "").strip()
        if not text:
            set_status("Не расслышал — попробуйте ещё раз")
            return
        state["busy"] = False
        tts_interrupt()
        try:
            pointer.hide()
        except Exception:
            pass
        state["speech_stopped"] = False
        state["tts_buf"] = ""
        state["cur_answer"] = ""
        state["history"] = state["history"][-16:]
        with_action = state.get("action_mode", False) or needs_action(text, cfg)
        if state.get("action_mode"):
            state["action_mode"] = False
            _paint_btn(action_btn, False)
        with_screen = (state.get("screen_mode", False) or needs_screen(text, cfg)
                       or bool(cfg.get("always_screen", True)))
        if state.get("screen_mode"):
            state["screen_mode"] = False
            _paint_btn(eye_btn, False)
        chat_append("\n\n", None)
        chat_append("Вы: ", "me")
        chat_append(text + "\n", "me")
        reply = fast_handle(text)
        if reply is not None:
            # быстрая локальная команда — без ИИ
            if reply:
                chat_append("ИИ: ", "ai")
                chat_append(reply, "ai")
                state["history"].append({"role": "user", "content": text})
                state["history"].append({"role": "assistant", "content": reply})
                state["history"] = state["history"][-16:]
                state["cur_answer"] = reply
                state["last_answer"] = reply
                mem = state.get("memory")
                if mem is not None:
                    mem["history"] = state["history"][-16:]
                    save_memory(mem)
                if cfg.get("tts_enabled", True):
                    state["dialog_arm_pending"] = True
                    tts_enqueue(reply, cfg)
                elif float(cfg.get("dialog_follow_sec", 12.0) or 0) > 0:
                    arm_dialog()
            if reply and not state.get("dialog_arm_pending") and not (state.get("follow_until", 0) > time.time()):
                set_status(ready_status_text())
            return
        if with_action or with_screen:
            chat_append(("◎" if with_action else "◉") + "\n", "dim")
        chat_append("ИИ: ", "ai")
        if with_action:
            ask_agent(text)
        else:
            ask_ollama(text, with_screen=with_screen)

    # --- глобальная горячая клавиша ---------------------------------------
    def hotkey_thread():
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_NOREPEAT = 0x0001, 0x0002, 0x0004, 0x4000
        combos = [
            ("Ctrl+Alt+Space", MOD_CONTROL | MOD_ALT, 0x20),
            ("Ctrl+Alt+V", MOD_CONTROL | MOD_ALT, 0x56),
            ("Ctrl+Shift+Space", MOD_CONTROL | MOD_SHIFT, 0x20),
        ]
        ok = False
        for name, mods, vk in combos:
            if user32.RegisterHotKey(None, 1, mods | MOD_NOREPEAT, vk):
                state["hotkey"] = name
                events.put(("hotkey_ok", name))
                ok = True
                break
        if not ok:
            events.put(("hotkey_fail", ""))
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                events.put(("hotkey", ""))

    # --- голосовая активация словом «Ира» ---------------------------------
    def ready_status_text():
        if cfg.get("wake_enabled", True):
            return f"Готов · скажите «{str(cfg.get('wake_word', 'ира')).capitalize()}»"
        return f"Готов · {state['hotkey']}"

    def arm_dialog():
        """Режим диалога: после ответа Ира ещё слушает следующий вопрос без слова «Ира»,
        но заканчивает разговор после ~2 секунд тишины."""
        sec = float(cfg.get("dialog_follow_sec", 12.0) or 0)
        if sec > 0:
            silence = float(cfg.get("dialog_silence_sec", 2.0) or 2.0)
            now = time.time()
            state["follow_until"] = now + sec
            state["follow_silence"] = now + max(0.5, min(silence, sec))
            state["dialog_arm_pending"] = False
            set_status("Слушаю…", ACC)

    def wake_thread():
        import winsound
        from vosk import KaldiRecognizer
        while state["model"] is None:
            time.sleep(0.3)
        variants = cfg.get("wake_variants") or [cfg.get("wake_word", "ира")]
        wait_sec = float(cfg.get("wake_wait_sec", 8.0))
        silence_sec = float(cfg.get("dialog_silence_sec", 2.0) or 2.0)
        wake_q = queue.Queue()
        import numpy as _np
        # грамматика Vosk для распознавания стоп-фразы на остатке после эхоподавления
        _gram_words = list(_STOP_ANY)
        for _v in [str(x).lower() for x in variants]:
            for _w in ("стоп", "хватит", "замолчи", "помолчи", "тихо", "перестань", "прекрати", "достаточно"):
                _gram_words.append(_v + " " + _w)
            for _w in ("стоп", "хватит", "замолчи", "помолчи"):
                _gram_words.append(_w + " " + _v)
        _gram_words.append("[unk]")
        stop_grammar = json.dumps(_gram_words, ensure_ascii=False)

        def wake_cb(indata, frames, time_info, status):
            if not state["recording"]:
                wake_q.put(bytes(indata))

        stream = None
        while True:
            if stream is None:
                try:
                    stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                                            device=cfg.get("input_device"), blocksize=1600,
                                            callback=wake_cb)
                    stream.start()
                except Exception as e:  # noqa: BLE001
                    events.put(("wake_error", str(e)[:120]))
                    time.sleep(3)
                    continue
            rec = KaldiRecognizer(state["model"], 16000)
            stop_rec = KaldiRecognizer(state["model"], 16000)
            armed_until = 0.0
            ring = []
            was_busy = False
            aec = {"buf": _np.zeros(0, dtype="float32"), "d": None, "g": 0.0, "ref_id": None,
                   "proc": 0, "next_try": 0, "last_align": 0, "gram": None, "done": False}
            try:
                while True:
                    if state["recording"]:
                        # ручная запись — не мешаем и сбрасываем буфер
                        try:
                            while True:
                                wake_q.get_nowait()
                        except queue.Empty:
                            pass
                        rec = KaldiRecognizer(state["model"], 16000)
                        stop_rec = KaldiRecognizer(state["model"], 16000)
                        armed_until = 0.0
                        ring.clear()
                        was_busy = False
                        time.sleep(0.1)
                        continue
                    if _TTS["speaking"] or state.get("busy"):
                        # Ира говорит или думает — слушаем только «Ира стоп» / «стоп» / «хватит»
                        if not was_busy:
                            was_busy = True
                            armed_until = 0.0
                            ring.clear()
                            rec = KaldiRecognizer(state["model"], 16000)
                            stop_rec = KaldiRecognizer(state["model"], 16000)
                            aec.update(buf=_np.zeros(0, dtype="float32"), d=None, g=0.0, ref_id=None,
                                       proc=0, next_try=0, last_align=0, gram=None, done=False)
                            try:
                                while True:
                                    wake_q.get_nowait()
                            except queue.Empty:
                                pass
                        try:
                            data = wake_q.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        play = _TTS.get("play")
                        if play is not None and play.get("ref") is not None:
                            # Ира говорит: вычитаем её голос из микрофона (эхо) и слушаем остаток
                            ref = play["ref"]
                            if aec["ref_id"] != id(ref):
                                aec.update(buf=_np.zeros(0, dtype="float32"), d=None, g=0.0,
                                           ref_id=id(ref), proc=0, next_try=0, last_align=0,
                                           gram=KaldiRecognizer(state["model"], 16000, stop_grammar),
                                           done=False)
                            if not aec["done"]:
                                arr = _np.frombuffer(data, dtype=_np.int16).astype("float32") / 32768.0
                                aec["buf"] = _np.concatenate([aec["buf"], arr])
                                buf = aec["buf"]
                                n = len(buf)
                                L = 8000  # окно 0.5 с
                                if n >= L and n >= aec["next_try"]:
                                    aec["next_try"] = n + 1600
                                    m0 = n - L
                                    if aec["d"] is None or n - aec["last_align"] > 32000:
                                        max_lag = 16000  # до 1 с задержки звука
                                        kmin = max(0, m0 - max_lag)
                                        kmax = min(len(ref) - L, m0)
                                        if kmax >= kmin:
                                            try:
                                                seg = buf[m0:m0 + L].astype("float64")
                                                rslice = ref[kmin:kmax + L].astype("float64")
                                                ds = 4
                                                cc = _np.correlate(rslice[::ds], seg[::ds], "valid")
                                                jc = int(_np.argmax(cc))
                                                kc = kmin + jc * ds
                                                best_k = None
                                                best_dot = None
                                                for k in range(max(0, kc - ds), min(len(ref) - L, kc + ds) + 1):
                                                    dk = float(_np.dot(seg, ref[k:k + L].astype("float64")))
                                                    if best_dot is None or dk > best_dot:
                                                        best_dot = dk
                                                        best_k = k
                                                if best_k is not None:
                                                    rw = ref[best_k:best_k + L].astype("float64")
                                                    den = float(_np.dot(rw, rw))
                                                    if den > 1e-6:
                                                        g = float(_np.dot(seg, rw) / den)
                                                        norm = float(_np.sqrt(float(_np.dot(seg, seg)) * den))
                                                        corr = best_dot / (norm + 1e-9)
                                                        if corr > 0.25 and 0.02 < g < 3.0:
                                                            aec["d"] = m0 - best_k
                                                            aec["g"] = g
                                                            aec["last_align"] = n
                                                            if aec["proc"] < m0:
                                                                aec["proc"] = m0
                                            except Exception:
                                                pass
                                if aec["d"] is not None:
                                    d = aec["d"]
                                    g = aec["g"]
                                    p0 = aec["proc"]
                                    p1 = min(n, len(ref) + d)
                                    if p1 > p0:
                                        ri = p0 - d
                                        resid = buf[p0:p1] - g * ref[ri:ri + (p1 - p0)]
                                        aec["proc"] = p1
                                        gr = aec["gram"]
                                        rb = (resid.clip(-1.0, 1.0) * 32767).astype("<i2").tobytes()
                                        for off in range(0, len(rb), 1600):
                                            part = rb[off:off + 1600]
                                            hit = False
                                            if gr.AcceptWaveform(part):
                                                gt = (json.loads(gr.Result()).get("text") or "").strip()
                                                hit = _is_stop_phrase(gt, variants)
                                            else:
                                                gp = (json.loads(gr.PartialResult()).get("partial") or "").strip()
                                                hit = _is_stop_phrase(gp, variants)
                                            if hit:
                                                aec["done"] = True
                                                events.put(("user_stop", ""))
                                                break
                            continue
                        # без речи Иры — обычное распознавание стоп-фразы
                        if stop_rec.AcceptWaveform(data):
                            stxt = (json.loads(stop_rec.Result()).get("text") or "").strip()
                            if _is_stop_phrase(stxt, variants):
                                stop_rec = KaldiRecognizer(state["model"], 16000)
                                try:
                                    while True:
                                        wake_q.get_nowait()
                                except queue.Empty:
                                    pass
                                events.put(("user_stop", ""))
                        else:
                            sp = (json.loads(stop_rec.PartialResult()).get("partial") or "").strip()
                            if _is_stop_phrase(sp, variants):
                                stop_rec = KaldiRecognizer(state["model"], 16000)
                                try:
                                    while True:
                                        wake_q.get_nowait()
                                except queue.Empty:
                                    pass
                                events.put(("user_stop", ""))
                        continue
                    if was_busy:
                        was_busy = False
                        rec = KaldiRecognizer(state["model"], 16000)
                        stop_rec = KaldiRecognizer(state["model"], 16000)
                        try:
                            while True:
                                wake_q.get_nowait()
                        except queue.Empty:
                            pass
                    # режим диалога: после ответа Ира ещё слушает следующий вопрос без слова «Ира»,
                    # но заканчивает разговор после ~2 с тишины
                    if not armed_until:
                        now = time.time()
                        fu = float(state.get("follow_until", 0.0) or 0.0)
                        if fu > now:
                            fs = float(state.get("follow_silence", 0.0) or 0.0)
                            armed_until = min(fu, fs) if 0 < fs < fu else fu
                    try:
                        data = wake_q.get(timeout=0.25)
                    except queue.Empty:
                        if armed_until and time.time() > armed_until:
                            armed_until = 0.0
                            state["follow_until"] = 0.0
                            state["follow_silence"] = 0.0
                            events.put(("wake_timeout", ""))
                        continue
                    ring.append(data)
                    if len(ring) > 120:
                        del ring[:-120]
                    if rec.AcceptWaveform(data):
                        res = json.loads(rec.Result())
                        txt = (res.get("text") or "").strip()
                        found, rest = _wake_find(txt, variants)
                        if armed_until:
                            if txt:
                                if found and not rest:
                                    armed_until = time.time() + wait_sec
                                else:
                                    armed_until = 0.0
                                    state["follow_until"] = 0.0
                                    state["follow_silence"] = 0.0
                                    state["busy"] = True
                                    # уточняем команду через sherpa (точнее Vosk small — «гифку», а не «девку»)
                                    refined = refine_speech(b"".join(ring), cfg, variants,
                                                            rest if found else txt)
                                    ring.clear()
                                    events.put(("wake_heard", ""))
                                    events.put(("final", refined))
                        elif found:
                            events.put(("wake_heard", ""))
                            try:
                                winsound.Beep(880, 90)
                            except Exception:
                                pass
                            if rest:
                                state["follow_until"] = 0.0
                                state["follow_silence"] = 0.0
                                state["busy"] = True
                                refined = refine_speech(b"".join(ring), cfg, variants, rest)
                                ring.clear()
                                events.put(("final", refined))
                            else:
                                armed_until = time.time() + wait_sec
                                events.put(("wake_armed", ""))
                    else:
                        pres = json.loads(rec.PartialResult())
                        p = (pres.get("partial") or "").strip()
                        if p and armed_until and float(state.get("follow_until", 0.0) or 0.0) > time.time():
                            # пользователь заговорил — продлеваем окно, чтобы он успел договорить
                            fu = float(state.get("follow_until", 0.0) or 0.0)
                            ns = min(fu, time.time() + silence_sec)
                            state["follow_silence"] = ns
                            if ns > armed_until:
                                armed_until = ns
                        if p and not armed_until:
                            f2, r2 = _wake_find(p, variants)
                            if f2 and r2:
                                events.put(("wake_armed", ""))
                    if armed_until and time.time() > armed_until:
                        armed_until = 0.0
                        state["follow_until"] = 0.0
                        state["follow_silence"] = 0.0
                        events.put(("wake_timeout", ""))
            except Exception as e:  # noqa: BLE001
                events.put(("wake_error", str(e)[:120]))
                try:
                    stream.close()
                except Exception:
                    pass
                stream = None
                time.sleep(1)

    # --- насос событий ------------------------------------------------------
    def _pump_body():
        try:
            while True:
                ev, payload = events.get_nowait()
                if ev == "model_loaded":
                    state["model"] = payload
                    set_status(ready_status_text())
                elif ev == "model_error":
                    set_status("Ошибка модели Vosk: " + str(payload)[:60], ERR)
                elif ev == "hotkey_ok":
                    set_status(ready_status_text())
                elif ev == "hotkey_fail":
                    state["hotkey"] = "аватарка"
                    set_status(ready_status_text())
                elif ev == "hotkey":
                    if state.get("hidden"):
                        show_panel()
                    toggle_recording()
                elif ev == "wake_armed":
                    set_status("Слушаю…", ACC)
                    try:
                        state["wake_armed_until"] = time.time() + float(cfg.get("wake_wait_sec", 8.0))
                    except Exception:
                        state["wake_armed_until"] = time.time() + 8.0
                    if not state["expanded"] and not state.get("hidden"):
                        toggle_expand()
                elif ev == "wake_heard":
                    pass
                elif ev == "wake_timeout":
                    state["wake_armed_until"] = 0.0
                    set_status(ready_status_text())
                elif ev == "wake_error":
                    set_status("Активация: " + str(payload)[:70], ERR)
                elif ev == "partial":
                    if state["recording"] and payload:
                        set_status("Слушаю: " + payload[-70:], ACC)
                elif ev == "final":
                    state["wake_armed_until"] = 0.0
                    on_final(payload)
                elif ev == "note":
                    chat_append(f"\n[{payload}]", "dim")
                    set_status(str(payload), ACC)
                elif ev == "cursor":
                    try:
                        _cursor_event(payload[0], payload[1])
                    except Exception:
                        pass
                elif ev == "delta":
                    state["cur_answer"] += payload
                    chat_append(payload, "ai")
                    if cfg.get("tts_enabled", True) and not state.get("speech_stopped"):
                        state["tts_buf"] += payload
                        sents, state["tts_buf"] = _tts_split(state["tts_buf"])
                        for s in sents:
                            tts_enqueue(s, cfg)
                elif ev == "user_stop":
                    # «Ира стоп» во время ответа: прерываем озвучку и молчим до конца текста
                    if not state.get("speech_stopped"):
                        state["speech_stopped"] = True
                        state["tts_buf"] = ""
                        state["dialog_arm_pending"] = False
                        state["follow_until"] = 0.0
                        state["follow_silence"] = 0.0
                        state["wake_armed_until"] = 0.0
                        tts_interrupt()
                        set_mic("idle")
                        chat_append("\n[озвучка остановлена]\n", "dim")
                        if state.get("busy"):
                            set_status("Озвучка остановлена", DIM)
                        else:
                            set_status(ready_status_text())
                elif ev == "done":
                    state["history"].append({"role": "assistant", "content": state["cur_answer"]})
                    state["busy"] = False
                    set_status(ready_status_text())
                    if cfg.get("tts_enabled", True) and not state.get("speech_stopped") and state["tts_buf"].strip():
                        tts_enqueue(state["tts_buf"], cfg)
                    state["tts_buf"] = ""
                    state["history"] = state["history"][-16:]
                    if state.get("cur_answer"):
                        state["last_answer"] = state["cur_answer"]
                    mem = state.get("memory")
                    if mem is not None:
                        mem["history"] = state["history"][-16:]
                        save_memory(mem)
                    if float(cfg.get("dialog_follow_sec", 12.0) or 0) > 0:
                        if cfg.get("tts_enabled", True) and not state.get("speech_stopped"):
                            state["dialog_arm_pending"] = True
                        else:
                            arm_dialog()
                elif ev == "speaking":
                    set_status("Говорю…" if payload else ready_status_text(), ACC if payload else DIM)
                    if payload:
                        set_mic("speaking")
                    elif state["recording"]:
                        set_mic("rec")
                    else:
                        set_mic("idle")
                    if not payload and state.pop("dialog_arm_pending", False):
                        arm_dialog()
                elif ev == "photo":
                    try:
                        show_photo(payload[0], payload[1] if len(payload) > 1 else "")
                    except Exception:
                        pass
                elif ev == "photo_result":
                    state["busy"] = False
                    try:
                        subj, path = payload
                        if path:
                            show_photo(path, subj)
                            chat_append(f"\n[фото: {subj}]", "dim")
                        else:
                            chat_append(f"\nНе нашла фото по запросу «{subj}».", "dim")
                            set_status(ready_status_text())
                    except Exception:
                        pass
                elif ev == "media_result":
                    state["busy"] = False
                    try:
                        mode, query, reply = payload
                        if reply and reply.startswith("Включаю"):
                            chat_append(reply + "\n", "ai")
                            state["last_answer"] = reply
                            state["cur_answer"] = reply
                            mem = state.get("memory")
                            if mem is not None:
                                state["history"].append({"role": "user", "content": query})
                                state["history"].append({"role": "assistant", "content": reply})
                                state["history"] = state["history"][-16:]
                                mem["history"] = state["history"][-16:]
                                save_memory(mem)
                            if cfg.get("tts_enabled", True):
                                state["dialog_arm_pending"] = True
                                tts_enqueue(reply, cfg)
                            else:
                                set_status(ready_status_text())
                        elif reply:
                            chat_append(str(reply) + "\n", "dim")
                            set_status(ready_status_text())
                        else:
                            chat_append("Не нашла ничего на YouTube.\n", "dim")
                            set_status(ready_status_text())
                    except Exception:
                        pass
                elif ev == "gif_result":
                    state["busy"] = False
                    try:
                        query, path = payload
                        if path:
                            show_gif(path, query)
                            chat_append(f"[гифка: {query}]\n", "dim")
                        else:
                            chat_append(f"\nНе нашла гифку по запросу «{query}».\n", "dim")
                            set_status(ready_status_text())
                    except Exception:
                        pass
                elif ev == "web_result":
                    state["busy"] = False
                    try:
                        query, results = payload
                        if results:
                            state["web_results"] = results
                            lines = []
                            for i, r in enumerate(results[:5], 1):
                                lines.append(f"{i}. {r['title']} — {r['url']}")
                            chat_append("\n" + "\n".join(lines) + "\n", "dim")
                            top = pick_best_result(results, query)
                            reply = f"Нашла: {top['title']}. Открываю в браузере."
                            chat_append(reply + "\n", "ai")
                            state["last_answer"] = reply
                            state["cur_answer"] = reply
                            mem = state.get("memory")
                            if mem is not None:
                                state["history"].append({"role": "user", "content": query})
                                state["history"].append({"role": "assistant", "content": reply})
                                state["history"] = state["history"][-16:]
                                mem["history"] = state["history"][-16:]
                                save_memory(mem)
                            try:
                                import webbrowser
                                webbrowser.open(top["url"])
                            except Exception:
                                pass
                            if cfg.get("tts_enabled", True):
                                state["dialog_arm_pending"] = True
                                tts_enqueue(reply, cfg)
                            else:
                                set_status(ready_status_text())
                        else:
                            chat_append("Не нашла результатов в интернете.\n", "dim")
                            set_status(ready_status_text())
                    except Exception:
                        pass
                elif ev == "where_result":
                    state["busy"] = False
                    try:
                        query, orig_text, res = payload
                        if res and res.get("box"):
                            pointer.show(res["box"], res.get("label") or query, ttl=10000,
                                         boxes=res.get("boxes"))
                            lbl = str(res.get("label") or query).strip()
                            reply = f"Вот: {lbl}."
                            chat_append(reply + "\n", "ai")
                            state["last_answer"] = reply
                            state["cur_answer"] = reply
                            mem = state.get("memory")
                            if mem is not None:
                                state["history"].append({"role": "user", "content": orig_text})
                                state["history"].append({"role": "assistant", "content": reply})
                                state["history"] = state["history"][-16:]
                                mem["history"] = state["history"][-16:]
                                save_memory(mem)
                            if cfg.get("tts_enabled", True):
                                state["dialog_arm_pending"] = True
                                tts_enqueue(reply, cfg)
                            else:
                                set_status(ready_status_text())
                        elif res and res.get("not_found"):
                            lbl = str(res.get("label") or query).strip()
                            reply = f"Не вижу на экране: {lbl}."
                            chat_append(reply + "\n", "ai")
                            state["last_answer"] = reply
                            state["cur_answer"] = reply
                            mem = state.get("memory")
                            if mem is not None:
                                state["history"].append({"role": "user", "content": orig_text})
                                state["history"].append({"role": "assistant", "content": reply})
                                state["history"] = state["history"][-16:]
                                mem["history"] = state["history"][-16:]
                                save_memory(mem)
                            if cfg.get("tts_enabled", True):
                                state["dialog_arm_pending"] = True
                                tts_enqueue(reply, cfg)
                            else:
                                set_status(ready_status_text())
                        else:
                            # не нашли на экране — отвечаем как на обычный вопрос
                            ask_ollama(orig_text, with_screen=True)
                    except Exception:
                        pass
                elif ev == "error":
                    state["busy"] = False
                    chat_append(f"\n[ошибка: {payload}]", "err")
                    set_status("Ошибка запроса", ERR)
        except queue.Empty:
            pass
        # авто-остановка по тишине
        if (state["recording"] and state["had_voice"]
                and time.time() - state["last_voice"] > float(cfg.get("auto_stop_sec", 1.8))
                and _full_transcript()):
            stop_recording()
        # автосворачивание в маленькую капсулу, когда Ира не используется
        try:
            _acs = float(cfg.get("auto_collapse_sec", 5.0) or 0.0)
        except Exception:
            _acs = 5.0
        if state.get("expanded") and _acs > 0:
            _now = time.time()
            if _collapse_busy() or _now < float(state.get("ui_active_until", 0.0) or 0.0):
                state["idle_since"] = 0.0
            else:
                if not state.get("idle_since"):
                    state["idle_since"] = _now
                elif _now - float(state["idle_since"]) >= _acs:
                    state["idle_since"] = 0.0
                    toggle_expand()
        else:
            state["idle_since"] = 0.0

    def pump():
        try:
            _pump_body()
        except Exception:
            pass
        root.after(60, pump)

    threading.Thread(target=hotkey_thread, daemon=True).start()
    if cfg.get("wake_enabled", True):
        threading.Thread(target=wake_thread, daemon=True).start()

    # Прогрев: модель Silero, распознавание sherpa и текстовая модель Ollama в фоне,
    # чтобы первый ответ звучал и считался быстро.
    tts_preload(cfg)
    threading.Thread(target=load_sherpa, args=(cfg,), daemon=True).start()

    def _warm_ollama():
        try:
            import requests as _rq
            base = str(cfg.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
            models = []
            for m in (cfg.get("model"), cfg.get("vision_model")):
                if m and m not in models:
                    models.append(m)
            for m in models:
                _rq.post(base + "/api/chat", json={
                    "model": m,
                    "messages": [{"role": "user", "content": "ок"}],
                    "stream": False, "keep_alive": "30m",
                    "options": {"num_ctx": 4096, "num_predict": 1},
                }, timeout=180)
        except Exception:
            pass

    threading.Thread(target=_warm_ollama, daemon=True).start()
    threading.Thread(target=_warm_vision, args=(cfg,), daemon=True).start()

    root.geometry(f"{WIDTH_MINI}x{BAR_H}+{x}+{y}")
    root.update_idletasks()
    _set_shape(WIDTH_MINI, BAR_H, R_PILL)
    root.after(120, lambda: _set_shape(root.winfo_width() or WIDTH_MINI, root.winfo_height() or BAR_H,
                                        _radius_for(root.winfo_height() or BAR_H)))
    _mem_name = (state.get("memory", {}).get("profile") or {}).get("name") or ""
    chat_append("Голосовая панель готова.\n" + (f"Помню: вас зовут {_mem_name}.\n" if _mem_name else ""), "dim")
    chat_append(f"Скажите «{str(cfg.get('wake_word', 'ира')).capitalize()}» или нажмите {state['hotkey']} / кликните по аватарке, чтобы говорить.", "dim")
    root.after(60, pump)

    if "--selftest" in sys.argv:
        def _selftest_done():
            print("SELFTEST:" + json.dumps({
                "model_loaded": state["model"] is not None,
                "hotkey": state["hotkey"],
                "status": status_lbl.cget("text"),
            }, ensure_ascii=False))
            root.destroy()
        root.after(6000, _selftest_done)

    root.mainloop()


_SINGLE_MUTEX = []


def _single_instance_acquire():
    """Не даёт запустить вторую копию панели (кроме режима --selftest)."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        h = k32.CreateMutexW(None, False, "Local\\VoiceMenu_Ira_Panel_SingleInstance")
        if not h:
            return True
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            return False
        _SINGLE_MUTEX.append(h)
    except Exception:
        pass
    return True


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--ask":
        cli_ask(" ".join(sys.argv[2:]) or "Привет!")
    elif len(sys.argv) >= 2 and sys.argv[1] == "--ask-screen":
        cli_ask(" ".join(sys.argv[2:]) or "Что сейчас на экране?", screen=True)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--act":
        cli_act(" ".join(sys.argv[2:]) or "Что сейчас на экране?")
    else:
        if "--selftest" in sys.argv or _single_instance_acquire():
            run_gui()
