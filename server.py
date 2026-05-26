#!/usr/bin/env python3
"""
AI Video Translator — Flask Backend
Handles: upload → transcribe → translate → TTS (per-segment, time-synced) → merge → download
TTS Engine: Microsoft Edge Neural TTS (300+ voices) with gTTS fallback
"""

import asyncio
import os
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 1536 * 1024 * 1024  # 1.5 GB

UPLOAD_DIR = Path(tempfile.gettempdir()) / "vt_uploads"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "vt_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

jobs = {}
cancel_flags = {}

# ── Language list ─────────────────────────────────────────────────────────────

LANGUAGES = {
    "auto": "Auto Detect",
    "af": "Afrikaans", "sq": "Albanian", "am": "Amharic",
    "ar": "Arabic", "az": "Azerbaijani", "bn": "Bengali",
    "bs": "Bosnian", "bg": "Bulgarian", "my": "Burmese",
    "ca": "Catalan", "zh": "Chinese (Simplified)", "zh-TW": "Chinese (Traditional)",
    "hr": "Croatian", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "et": "Estonian",
    "fil": "Filipino", "fi": "Finnish", "fr": "French",
    "gl": "Galician", "ka": "Georgian", "de": "German",
    "el": "Greek", "gu": "Gujarati", "he": "Hebrew",
    "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic",
    "id": "Indonesian", "ga": "Irish", "it": "Italian",
    "ja": "Japanese", "jv": "Javanese", "kn": "Kannada",
    "km": "Khmer", "ko": "Korean", "lo": "Lao",
    "lv": "Latvian", "lt": "Lithuanian", "mk": "Macedonian",
    "ms": "Malay", "ml": "Malayalam", "mt": "Maltese",
    "mr": "Marathi", "mn": "Mongolian", "ne": "Nepali",
    "nb": "Norwegian", "ps": "Pashto", "fa": "Persian",
    "pl": "Polish", "pt": "Portuguese", "pa": "Punjabi",
    "ro": "Romanian", "ru": "Russian", "sr": "Serbian",
    "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian",
    "so": "Somali", "es": "Spanish", "su": "Sundanese",
    "sw": "Swahili", "sv": "Swedish", "ta": "Tamil",
    "te": "Telugu", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek",
    "vi": "Vietnamese", "cy": "Welsh", "zu": "Zulu",
}

# ── Edge TTS voice catalog ─────────────────────────────────────────────────────
# Format: lang_code → list of {id, name, gender, locale, style}
# Voice IDs are Microsoft Edge TTS voice names.

EDGE_VOICES = {
    "en": [
        {"id": "en-US-JennyNeural",       "name": "Jenny",       "gender": "Female", "locale": "US",         "style": "Conversational"},
        {"id": "en-US-AriaNeural",         "name": "Aria",        "gender": "Female", "locale": "US",         "style": "Natural"},
        {"id": "en-US-AnaNeural",          "name": "Ana",         "gender": "Female", "locale": "US",         "style": "Cheerful"},
        {"id": "en-US-MichelleNeural",     "name": "Michelle",    "gender": "Female", "locale": "US",         "style": "Friendly"},
        {"id": "en-US-GuyNeural",          "name": "Guy",         "gender": "Male",   "locale": "US",         "style": "Conversational"},
        {"id": "en-US-DavisNeural",        "name": "Davis",       "gender": "Male",   "locale": "US",         "style": "Casual"},
        {"id": "en-US-TonyNeural",         "name": "Tony",        "gender": "Male",   "locale": "US",         "style": "Confident"},
        {"id": "en-US-JasonNeural",        "name": "Jason",       "gender": "Male",   "locale": "US",         "style": "Calm"},
        {"id": "en-GB-SoniaNeural",        "name": "Sonia",       "gender": "Female", "locale": "UK",         "style": "Natural"},
        {"id": "en-GB-LibbyNeural",        "name": "Libby",       "gender": "Female", "locale": "UK",         "style": "Friendly"},
        {"id": "en-GB-RyanNeural",         "name": "Ryan",        "gender": "Male",   "locale": "UK",         "style": "Natural"},
        {"id": "en-AU-NatashaNeural",      "name": "Natasha",     "gender": "Female", "locale": "Australia",  "style": "Natural"},
        {"id": "en-AU-WilliamNeural",      "name": "William",     "gender": "Male",   "locale": "Australia",  "style": "Natural"},
        {"id": "en-IN-NeerjaNeural",       "name": "Neerja",      "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "en-IN-PrabhatNeural",      "name": "Prabhat",     "gender": "Male",   "locale": "India",      "style": "Natural"},
        {"id": "en-CA-ClaraNeural",        "name": "Clara",       "gender": "Female", "locale": "Canada",     "style": "Natural"},
        {"id": "en-CA-LiamNeural",         "name": "Liam",        "gender": "Male",   "locale": "Canada",     "style": "Natural"},
        {"id": "en-IE-EmilyNeural",        "name": "Emily",       "gender": "Female", "locale": "Ireland",    "style": "Natural"},
        {"id": "en-NZ-MollyNeural",        "name": "Molly",       "gender": "Female", "locale": "New Zealand","style": "Natural"},
        {"id": "en-ZA-LeahNeural",         "name": "Leah",        "gender": "Female", "locale": "S. Africa",  "style": "Natural"},
        {"id": "en-SG-LunaNeural",         "name": "Luna",        "gender": "Female", "locale": "Singapore",  "style": "Natural"},
    ],
    "zh": [
        {"id": "zh-CN-XiaoxiaoNeural",    "name": "Xiaoxiao",    "gender": "Female", "locale": "Mainland",   "style": "Warm"},
        {"id": "zh-CN-XiaohanNeural",     "name": "Xiaohan",     "gender": "Female", "locale": "Mainland",   "style": "Cheerful"},
        {"id": "zh-CN-XiaomengNeural",    "name": "Xiaomeng",    "gender": "Female", "locale": "Mainland",   "style": "Cute"},
        {"id": "zh-CN-XiaomoNeural",      "name": "Xiaomo",      "gender": "Female", "locale": "Mainland",   "style": "Lively"},
        {"id": "zh-CN-YunxiNeural",       "name": "Yunxi",       "gender": "Male",   "locale": "Mainland",   "style": "Lively"},
        {"id": "zh-CN-YunyangNeural",     "name": "Yunyang",     "gender": "Male",   "locale": "Mainland",   "style": "Professional"},
        {"id": "zh-CN-YunjianNeural",     "name": "Yunjian",     "gender": "Male",   "locale": "Mainland",   "style": "Sports"},
        {"id": "zh-TW-HsiaoChenNeural",   "name": "HsiaoChen",   "gender": "Female", "locale": "Taiwan",     "style": "Natural"},
        {"id": "zh-TW-HsiaoYuNeural",     "name": "HsiaoYu",     "gender": "Female", "locale": "Taiwan",     "style": "Friendly"},
        {"id": "zh-TW-YunJheNeural",      "name": "YunJhe",      "gender": "Male",   "locale": "Taiwan",     "style": "Natural"},
        {"id": "zh-HK-HiuMaanNeural",     "name": "HiuMaan",     "gender": "Female", "locale": "Hong Kong",  "style": "Natural"},
        {"id": "zh-HK-WanLungNeural",     "name": "WanLung",     "gender": "Male",   "locale": "Hong Kong",  "style": "Natural"},
    ],
    "zh-TW": [
        {"id": "zh-TW-HsiaoChenNeural",   "name": "HsiaoChen",   "gender": "Female", "locale": "Taiwan",     "style": "Natural"},
        {"id": "zh-TW-HsiaoYuNeural",     "name": "HsiaoYu",     "gender": "Female", "locale": "Taiwan",     "style": "Friendly"},
        {"id": "zh-TW-YunJheNeural",      "name": "YunJhe",      "gender": "Male",   "locale": "Taiwan",     "style": "Natural"},
        {"id": "zh-HK-HiuMaanNeural",     "name": "HiuMaan",     "gender": "Female", "locale": "Hong Kong",  "style": "Natural"},
        {"id": "zh-HK-WanLungNeural",     "name": "WanLung",     "gender": "Male",   "locale": "Hong Kong",  "style": "Natural"},
    ],
    "ja": [
        {"id": "ja-JP-NanamiNeural",       "name": "Nanami",      "gender": "Female", "locale": "Japan",      "style": "Friendly"},
        {"id": "ja-JP-AoiNeural",          "name": "Aoi",         "gender": "Female", "locale": "Japan",      "style": "Natural"},
        {"id": "ja-JP-MayuNeural",         "name": "Mayu",        "gender": "Female", "locale": "Japan",      "style": "Calm"},
        {"id": "ja-JP-ShioriNeural",       "name": "Shiori",      "gender": "Female", "locale": "Japan",      "style": "Friendly"},
        {"id": "ja-JP-KeitaNeural",        "name": "Keita",       "gender": "Male",   "locale": "Japan",      "style": "Natural"},
        {"id": "ja-JP-DaichiNeural",       "name": "Daichi",      "gender": "Male",   "locale": "Japan",      "style": "Friendly"},
        {"id": "ja-JP-NaokiNeural",        "name": "Naoki",       "gender": "Male",   "locale": "Japan",      "style": "Calm"},
    ],
    "ko": [
        {"id": "ko-KR-SunHiNeural",        "name": "SunHi",       "gender": "Female", "locale": "Korea",      "style": "Friendly"},
        {"id": "ko-KR-YuJinNeural",        "name": "YuJin",       "gender": "Female", "locale": "Korea",      "style": "Cheerful"},
        {"id": "ko-KR-HyunsuNeural",       "name": "Hyunsu",      "gender": "Male",   "locale": "Korea",      "style": "Natural"},
        {"id": "ko-KR-InJoonNeural",       "name": "InJoon",      "gender": "Male",   "locale": "Korea",      "style": "Calm"},
    ],
    "es": [
        {"id": "es-ES-ElviraNeural",       "name": "Elvira",      "gender": "Female", "locale": "Spain",      "style": "Natural"},
        {"id": "es-ES-AbrilNeural",        "name": "Abril",       "gender": "Female", "locale": "Spain",      "style": "Positive"},
        {"id": "es-ES-AlvaroNeural",       "name": "Alvaro",      "gender": "Male",   "locale": "Spain",      "style": "Natural"},
        {"id": "es-MX-DaliaNeural",        "name": "Dalia",       "gender": "Female", "locale": "Mexico",     "style": "Friendly"},
        {"id": "es-MX-JorgeNeural",        "name": "Jorge",       "gender": "Male",   "locale": "Mexico",     "style": "Natural"},
        {"id": "es-AR-ElenaNeural",        "name": "Elena",       "gender": "Female", "locale": "Argentina",  "style": "Natural"},
        {"id": "es-AR-TomasNeural",        "name": "Tomas",       "gender": "Male",   "locale": "Argentina",  "style": "Natural"},
        {"id": "es-CO-SalomeNeural",       "name": "Salome",      "gender": "Female", "locale": "Colombia",   "style": "Natural"},
        {"id": "es-US-PalomaNeural",       "name": "Paloma",      "gender": "Female", "locale": "US Spanish", "style": "Natural"},
    ],
    "fr": [
        {"id": "fr-FR-DeniseNeural",       "name": "Denise",      "gender": "Female", "locale": "France",     "style": "Natural"},
        {"id": "fr-FR-EloiseNeural",       "name": "Eloise",      "gender": "Female", "locale": "France",     "style": "Cheerful"},
        {"id": "fr-FR-BrigitteNeural",     "name": "Brigitte",    "gender": "Female", "locale": "France",     "style": "Calm"},
        {"id": "fr-FR-HenriNeural",        "name": "Henri",       "gender": "Male",   "locale": "France",     "style": "Natural"},
        {"id": "fr-FR-AlainNeural",        "name": "Alain",       "gender": "Male",   "locale": "France",     "style": "Calm"},
        {"id": "fr-CA-SylvieNeural",       "name": "Sylvie",      "gender": "Female", "locale": "Canada",     "style": "Natural"},
        {"id": "fr-CA-AntoineNeural",      "name": "Antoine",     "gender": "Male",   "locale": "Canada",     "style": "Natural"},
        {"id": "fr-BE-CharlineNeural",     "name": "Charline",    "gender": "Female", "locale": "Belgium",    "style": "Natural"},
        {"id": "fr-CH-ArianeNeural",       "name": "Ariane",      "gender": "Female", "locale": "Switzerland","style": "Natural"},
    ],
    "de": [
        {"id": "de-DE-KatjaNeural",        "name": "Katja",       "gender": "Female", "locale": "Germany",    "style": "Natural"},
        {"id": "de-DE-AmalaNeural",        "name": "Amala",       "gender": "Female", "locale": "Germany",    "style": "Cheerful"},
        {"id": "de-DE-GiselaNeural",       "name": "Gisela",      "gender": "Female", "locale": "Germany",    "style": "Calm"},
        {"id": "de-DE-ConradNeural",       "name": "Conrad",      "gender": "Male",   "locale": "Germany",    "style": "Natural"},
        {"id": "de-DE-KlausNeural",        "name": "Klaus",       "gender": "Male",   "locale": "Germany",    "style": "Calm"},
        {"id": "de-AT-IngridNeural",       "name": "Ingrid",      "gender": "Female", "locale": "Austria",    "style": "Natural"},
        {"id": "de-AT-JonasNeural",        "name": "Jonas",       "gender": "Male",   "locale": "Austria",    "style": "Natural"},
        {"id": "de-CH-LeniNeural",         "name": "Leni",        "gender": "Female", "locale": "Switzerland","style": "Natural"},
    ],
    "pt": [
        {"id": "pt-BR-FranciscaNeural",    "name": "Francisca",   "gender": "Female", "locale": "Brazil",     "style": "Calm"},
        {"id": "pt-BR-BrendaNeural",       "name": "Brenda",      "gender": "Female", "locale": "Brazil",     "style": "Friendly"},
        {"id": "pt-BR-GiovannaNeural",     "name": "Giovanna",    "gender": "Female", "locale": "Brazil",     "style": "Positive"},
        {"id": "pt-BR-AntonioNeural",      "name": "Antonio",     "gender": "Male",   "locale": "Brazil",     "style": "Natural"},
        {"id": "pt-BR-DonatoNeural",       "name": "Donato",      "gender": "Male",   "locale": "Brazil",     "style": "Friendly"},
        {"id": "pt-PT-RaquelNeural",       "name": "Raquel",      "gender": "Female", "locale": "Portugal",   "style": "Natural"},
        {"id": "pt-PT-FernandaNeural",     "name": "Fernanda",    "gender": "Female", "locale": "Portugal",   "style": "Calm"},
        {"id": "pt-PT-DuarteNeural",       "name": "Duarte",      "gender": "Male",   "locale": "Portugal",   "style": "Natural"},
    ],
    "ar": [
        {"id": "ar-EG-SalmaNeural",        "name": "Salma",       "gender": "Female", "locale": "Egypt",      "style": "Natural"},
        {"id": "ar-EG-ShakirNeural",       "name": "Shakir",      "gender": "Male",   "locale": "Egypt",      "style": "Natural"},
        {"id": "ar-SA-ZariyahNeural",      "name": "Zariyah",     "gender": "Female", "locale": "Saudi Arabia","style": "Natural"},
        {"id": "ar-SA-HamedNeural",        "name": "Hamed",       "gender": "Male",   "locale": "Saudi Arabia","style": "Natural"},
        {"id": "ar-AE-FatimaNeural",       "name": "Fatima",      "gender": "Female", "locale": "UAE",        "style": "Natural"},
        {"id": "ar-AE-HamdanNeural",       "name": "Hamdan",      "gender": "Male",   "locale": "UAE",        "style": "Natural"},
        {"id": "ar-MA-MounaNeural",        "name": "Mouna",       "gender": "Female", "locale": "Morocco",    "style": "Natural"},
        {"id": "ar-IQ-RanaNeural",         "name": "Rana",        "gender": "Female", "locale": "Iraq",       "style": "Natural"},
    ],
    "hi": [
        {"id": "hi-IN-SwaraNeural",        "name": "Swara",       "gender": "Female", "locale": "India",      "style": "Calm"},
        {"id": "hi-IN-AnanyaNeural",       "name": "Ananya",      "gender": "Female", "locale": "India",      "style": "Cheerful"},
        {"id": "hi-IN-MadhurNeural",       "name": "Madhur",      "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "ru": [
        {"id": "ru-RU-SvetlanaNeural",     "name": "Svetlana",    "gender": "Female", "locale": "Russia",     "style": "Natural"},
        {"id": "ru-RU-DariyaNeural",       "name": "Dariya",      "gender": "Female", "locale": "Russia",     "style": "Calm"},
        {"id": "ru-RU-DmitryNeural",       "name": "Dmitry",      "gender": "Male",   "locale": "Russia",     "style": "Natural"},
    ],
    "it": [
        {"id": "it-IT-ElsaNeural",         "name": "Elsa",        "gender": "Female", "locale": "Italy",      "style": "Natural"},
        {"id": "it-IT-IsabellaNeural",     "name": "Isabella",    "gender": "Female", "locale": "Italy",      "style": "Cheerful"},
        {"id": "it-IT-DiegoNeural",        "name": "Diego",       "gender": "Male",   "locale": "Italy",      "style": "Natural"},
        {"id": "it-IT-GiuseppeNeural",     "name": "Giuseppe",    "gender": "Male",   "locale": "Italy",      "style": "Calm"},
    ],
    "tr": [
        {"id": "tr-TR-EmelNeural",         "name": "Emel",        "gender": "Female", "locale": "Turkey",     "style": "Natural"},
        {"id": "tr-TR-AhmetNeural",        "name": "Ahmet",       "gender": "Male",   "locale": "Turkey",     "style": "Natural"},
    ],
    "vi": [
        {"id": "vi-VN-HoaiMyNeural",       "name": "HoaiMy",      "gender": "Female", "locale": "Vietnam",    "style": "Natural"},
        {"id": "vi-VN-NamMinhNeural",      "name": "NamMinh",     "gender": "Male",   "locale": "Vietnam",    "style": "Natural"},
    ],
    "th": [
        {"id": "th-TH-PremwadeeNeural",    "name": "Premwadee",   "gender": "Female", "locale": "Thailand",   "style": "Natural"},
        {"id": "th-TH-AcharaNeural",       "name": "Achara",      "gender": "Female", "locale": "Thailand",   "style": "Cheerful"},
        {"id": "th-TH-NiwatNeural",        "name": "Niwat",       "gender": "Male",   "locale": "Thailand",   "style": "Natural"},
    ],
    "id": [
        {"id": "id-ID-GadisNeural",        "name": "Gadis",       "gender": "Female", "locale": "Indonesia",  "style": "Natural"},
        {"id": "id-ID-ArdiNeural",         "name": "Ardi",        "gender": "Male",   "locale": "Indonesia",  "style": "Natural"},
    ],
    "ms": [
        {"id": "ms-MY-YasminNeural",       "name": "Yasmin",      "gender": "Female", "locale": "Malaysia",   "style": "Natural"},
        {"id": "ms-MY-OsmanNeural",        "name": "Osman",       "gender": "Male",   "locale": "Malaysia",   "style": "Natural"},
    ],
    "nl": [
        {"id": "nl-NL-FennaNeural",        "name": "Fenna",       "gender": "Female", "locale": "Netherlands","style": "Natural"},
        {"id": "nl-NL-ColetteNeural",      "name": "Colette",     "gender": "Female", "locale": "Netherlands","style": "Calm"},
        {"id": "nl-NL-MaartenNeural",      "name": "Maarten",     "gender": "Male",   "locale": "Netherlands","style": "Natural"},
        {"id": "nl-BE-DenaNeural",         "name": "Dena",        "gender": "Female", "locale": "Belgium",    "style": "Natural"},
        {"id": "nl-BE-ArnaudNeural",       "name": "Arnaud",      "gender": "Male",   "locale": "Belgium",    "style": "Natural"},
    ],
    "pl": [
        {"id": "pl-PL-ZofiaNeural",        "name": "Zofia",       "gender": "Female", "locale": "Poland",     "style": "Natural"},
        {"id": "pl-PL-AgnieszkaNeural",    "name": "Agnieszka",   "gender": "Female", "locale": "Poland",     "style": "Friendly"},
        {"id": "pl-PL-MarekNeural",        "name": "Marek",       "gender": "Male",   "locale": "Poland",     "style": "Natural"},
    ],
    "sv": [
        {"id": "sv-SE-SofieNeural",        "name": "Sofie",       "gender": "Female", "locale": "Sweden",     "style": "Natural"},
        {"id": "sv-SE-HilleviNeural",      "name": "Hillevi",     "gender": "Female", "locale": "Sweden",     "style": "Calm"},
        {"id": "sv-SE-MattiasNeural",      "name": "Mattias",     "gender": "Male",   "locale": "Sweden",     "style": "Natural"},
    ],
    "uk": [
        {"id": "uk-UA-PolinaNeural",       "name": "Polina",      "gender": "Female", "locale": "Ukraine",    "style": "Natural"},
        {"id": "uk-UA-OstapNeural",        "name": "Ostap",       "gender": "Male",   "locale": "Ukraine",    "style": "Natural"},
    ],
    "km": [
        {"id": "km-KH-SreymomNeural",      "name": "Sreymom",     "gender": "Female", "locale": "Cambodia",   "style": "Natural"},
        {"id": "km-KH-PisethNeural",       "name": "Piseth",      "gender": "Male",   "locale": "Cambodia",   "style": "Natural"},
    ],
    "af": [
        {"id": "af-ZA-AdriNeural",         "name": "Adri",        "gender": "Female", "locale": "S. Africa",  "style": "Natural"},
        {"id": "af-ZA-WillemNeural",       "name": "Willem",      "gender": "Male",   "locale": "S. Africa",  "style": "Natural"},
    ],
    "sq": [
        {"id": "sq-AL-AnilaNeural",        "name": "Anila",       "gender": "Female", "locale": "Albania",    "style": "Natural"},
        {"id": "sq-AL-IlirNeural",         "name": "Ilir",        "gender": "Male",   "locale": "Albania",    "style": "Natural"},
    ],
    "am": [
        {"id": "am-ET-MekdesNeural",       "name": "Mekdes",      "gender": "Female", "locale": "Ethiopia",   "style": "Natural"},
        {"id": "am-ET-AmehaNeural",        "name": "Ameha",       "gender": "Male",   "locale": "Ethiopia",   "style": "Natural"},
    ],
    "az": [
        {"id": "az-AZ-BanuNeural",         "name": "Banu",        "gender": "Female", "locale": "Azerbaijan", "style": "Natural"},
        {"id": "az-AZ-BabekNeural",        "name": "Babek",       "gender": "Male",   "locale": "Azerbaijan", "style": "Natural"},
    ],
    "bn": [
        {"id": "bn-BD-NabanitaNeural",     "name": "Nabanita",    "gender": "Female", "locale": "Bangladesh", "style": "Natural"},
        {"id": "bn-BD-PradeepNeural",      "name": "Pradeep",     "gender": "Male",   "locale": "Bangladesh", "style": "Natural"},
        {"id": "bn-IN-TanishaaNeural",     "name": "Tanishaa",    "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "bn-IN-BashkarNeural",      "name": "Bashkar",     "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "bs": [
        {"id": "bs-BA-VesnaNeural",        "name": "Vesna",       "gender": "Female", "locale": "Bosnia",     "style": "Natural"},
        {"id": "bs-BA-GoranNeural",        "name": "Goran",       "gender": "Male",   "locale": "Bosnia",     "style": "Natural"},
    ],
    "bg": [
        {"id": "bg-BG-KalinaNeural",       "name": "Kalina",      "gender": "Female", "locale": "Bulgaria",   "style": "Natural"},
        {"id": "bg-BG-BorislavNeural",     "name": "Borislav",    "gender": "Male",   "locale": "Bulgaria",   "style": "Natural"},
    ],
    "my": [
        {"id": "my-MM-NilarNeural",        "name": "Nilar",       "gender": "Female", "locale": "Myanmar",    "style": "Natural"},
        {"id": "my-MM-ThihaNeural",        "name": "Thiha",       "gender": "Male",   "locale": "Myanmar",    "style": "Natural"},
    ],
    "ca": [
        {"id": "ca-ES-JoanaNeural",        "name": "Joana",       "gender": "Female", "locale": "Spain",      "style": "Natural"},
        {"id": "ca-ES-EnricNeural",        "name": "Enric",       "gender": "Male",   "locale": "Spain",      "style": "Natural"},
    ],
    "hr": [
        {"id": "hr-HR-GabrijelaNeural",    "name": "Gabrijela",   "gender": "Female", "locale": "Croatia",    "style": "Natural"},
        {"id": "hr-HR-SreckoNeural",       "name": "Srecko",      "gender": "Male",   "locale": "Croatia",    "style": "Natural"},
    ],
    "cs": [
        {"id": "cs-CZ-VlastaNeural",       "name": "Vlasta",      "gender": "Female", "locale": "Czech Rep.", "style": "Natural"},
        {"id": "cs-CZ-AntoninNeural",      "name": "Antonin",     "gender": "Male",   "locale": "Czech Rep.", "style": "Natural"},
    ],
    "da": [
        {"id": "da-DK-ChristelNeural",     "name": "Christel",    "gender": "Female", "locale": "Denmark",    "style": "Natural"},
        {"id": "da-DK-JeppeNeural",        "name": "Jeppe",       "gender": "Male",   "locale": "Denmark",    "style": "Natural"},
    ],
    "et": [
        {"id": "et-EE-AnuNeural",          "name": "Anu",         "gender": "Female", "locale": "Estonia",    "style": "Natural"},
        {"id": "et-EE-KertNeural",         "name": "Kert",        "gender": "Male",   "locale": "Estonia",    "style": "Natural"},
    ],
    "fil": [
        {"id": "fil-PH-BlessicaNeural",    "name": "Blessica",    "gender": "Female", "locale": "Philippines","style": "Natural"},
        {"id": "fil-PH-AngeloNeural",      "name": "Angelo",      "gender": "Male",   "locale": "Philippines","style": "Natural"},
    ],
    "fi": [
        {"id": "fi-FI-NooraNeural",        "name": "Noora",       "gender": "Female", "locale": "Finland",    "style": "Natural"},
        {"id": "fi-FI-SelmaNeural",        "name": "Selma",       "gender": "Female", "locale": "Finland",    "style": "Cheerful"},
        {"id": "fi-FI-HarriNeural",        "name": "Harri",       "gender": "Male",   "locale": "Finland",    "style": "Natural"},
    ],
    "gl": [
        {"id": "gl-ES-SabelaNeural",       "name": "Sabela",      "gender": "Female", "locale": "Spain",      "style": "Natural"},
        {"id": "gl-ES-RoiNeural",          "name": "Roi",         "gender": "Male",   "locale": "Spain",      "style": "Natural"},
    ],
    "ka": [
        {"id": "ka-GE-EkaNeural",          "name": "Eka",         "gender": "Female", "locale": "Georgia",    "style": "Natural"},
        {"id": "ka-GE-GiorgiNeural",       "name": "Giorgi",      "gender": "Male",   "locale": "Georgia",    "style": "Natural"},
    ],
    "el": [
        {"id": "el-GR-AthinaNeural",       "name": "Athina",      "gender": "Female", "locale": "Greece",     "style": "Natural"},
        {"id": "el-GR-NestorasNeural",     "name": "Nestoras",    "gender": "Male",   "locale": "Greece",     "style": "Natural"},
    ],
    "gu": [
        {"id": "gu-IN-DhwaniNeural",       "name": "Dhwani",      "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "gu-IN-NiranjanNeural",     "name": "Niranjan",    "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "he": [
        {"id": "he-IL-HilaNeural",         "name": "Hila",        "gender": "Female", "locale": "Israel",     "style": "Natural"},
        {"id": "he-IL-AvriNeural",         "name": "Avri",        "gender": "Male",   "locale": "Israel",     "style": "Natural"},
    ],
    "hu": [
        {"id": "hu-HU-NoemiNeural",        "name": "Noemi",       "gender": "Female", "locale": "Hungary",    "style": "Natural"},
        {"id": "hu-HU-TamasNeural",        "name": "Tamas",       "gender": "Male",   "locale": "Hungary",    "style": "Natural"},
    ],
    "is": [
        {"id": "is-IS-GudrunNeural",       "name": "Gudrun",      "gender": "Female", "locale": "Iceland",    "style": "Natural"},
        {"id": "is-IS-GunnarNeural",       "name": "Gunnar",      "gender": "Male",   "locale": "Iceland",    "style": "Natural"},
    ],
    "ga": [
        {"id": "ga-IE-OrlaNeural",         "name": "Orla",        "gender": "Female", "locale": "Ireland",    "style": "Natural"},
        {"id": "ga-IE-ColmNeural",         "name": "Colm",        "gender": "Male",   "locale": "Ireland",    "style": "Natural"},
    ],
    "jv": [
        {"id": "jv-ID-SitiNeural",         "name": "Siti",        "gender": "Female", "locale": "Indonesia",  "style": "Natural"},
        {"id": "jv-ID-DimasNeural",        "name": "Dimas",       "gender": "Male",   "locale": "Indonesia",  "style": "Natural"},
    ],
    "kn": [
        {"id": "kn-IN-SapnaNeural",        "name": "Sapna",       "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "kn-IN-GaganNeural",        "name": "Gagan",       "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "lo": [
        {"id": "lo-LA-KeomanyNeural",      "name": "Keomany",     "gender": "Female", "locale": "Laos",       "style": "Natural"},
        {"id": "lo-LA-ChanthavongNeural",  "name": "Chanthavong", "gender": "Male",   "locale": "Laos",       "style": "Natural"},
    ],
    "lv": [
        {"id": "lv-LV-EveritaNeural",      "name": "Everita",     "gender": "Female", "locale": "Latvia",     "style": "Natural"},
        {"id": "lv-LV-NilsNeural",         "name": "Nils",        "gender": "Male",   "locale": "Latvia",     "style": "Natural"},
    ],
    "lt": [
        {"id": "lt-LT-OnaNeural",          "name": "Ona",         "gender": "Female", "locale": "Lithuania",  "style": "Natural"},
        {"id": "lt-LT-LeonasNeural",       "name": "Leonas",      "gender": "Male",   "locale": "Lithuania",  "style": "Natural"},
    ],
    "mk": [
        {"id": "mk-MK-MarijaNeural",       "name": "Marija",      "gender": "Female", "locale": "Macedonia",  "style": "Natural"},
        {"id": "mk-MK-AleksandarNeural",   "name": "Aleksandar",  "gender": "Male",   "locale": "Macedonia",  "style": "Natural"},
    ],
    "ml": [
        {"id": "ml-IN-SobhanaNeural",      "name": "Sobhana",     "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "ml-IN-MidhunNeural",       "name": "Midhun",      "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "mt": [
        {"id": "mt-MT-GraceNeural",        "name": "Grace",       "gender": "Female", "locale": "Malta",      "style": "Natural"},
        {"id": "mt-MT-JosephNeural",       "name": "Joseph",      "gender": "Male",   "locale": "Malta",      "style": "Natural"},
    ],
    "mr": [
        {"id": "mr-IN-AarohiNeural",       "name": "Aarohi",      "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "mr-IN-ManoharNeural",      "name": "Manohar",     "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "mn": [
        {"id": "mn-MN-YesuiNeural",        "name": "Yesui",       "gender": "Female", "locale": "Mongolia",   "style": "Natural"},
        {"id": "mn-MN-BataaNeural",        "name": "Bataa",       "gender": "Male",   "locale": "Mongolia",   "style": "Natural"},
    ],
    "ne": [
        {"id": "ne-NP-HemkalaNeural",      "name": "Hemkala",     "gender": "Female", "locale": "Nepal",      "style": "Natural"},
        {"id": "ne-NP-SagarNeural",        "name": "Sagar",       "gender": "Male",   "locale": "Nepal",      "style": "Natural"},
    ],
    "nb": [
        {"id": "nb-NO-PernilleNeural",     "name": "Pernille",    "gender": "Female", "locale": "Norway",     "style": "Natural"},
        {"id": "nb-NO-IselinNeural",       "name": "Iselin",      "gender": "Female", "locale": "Norway",     "style": "Cheerful"},
        {"id": "nb-NO-FinnNeural",         "name": "Finn",        "gender": "Male",   "locale": "Norway",     "style": "Natural"},
    ],
    "ps": [
        {"id": "ps-AF-LatifaNeural",       "name": "Latifa",      "gender": "Female", "locale": "Afghanistan","style": "Natural"},
        {"id": "ps-AF-GulNawazNeural",     "name": "GulNawaz",    "gender": "Male",   "locale": "Afghanistan","style": "Natural"},
    ],
    "fa": [
        {"id": "fa-IR-DilaraNeural",       "name": "Dilara",      "gender": "Female", "locale": "Iran",       "style": "Natural"},
        {"id": "fa-IR-FaridNeural",        "name": "Farid",       "gender": "Male",   "locale": "Iran",       "style": "Natural"},
    ],
    "pa": [
        {"id": "pa-IN-OjasNeural",         "name": "Ojas",        "gender": "Male",   "locale": "India",      "style": "Natural"},
        {"id": "pa-IN-VaaniNeural",        "name": "Vaani",       "gender": "Female", "locale": "India",      "style": "Natural"},
    ],
    "ro": [
        {"id": "ro-RO-AlinaNeural",        "name": "Alina",       "gender": "Female", "locale": "Romania",    "style": "Natural"},
        {"id": "ro-RO-EmilNeural",         "name": "Emil",        "gender": "Male",   "locale": "Romania",    "style": "Natural"},
    ],
    "sr": [
        {"id": "sr-RS-SophieNeural",       "name": "Sophie",      "gender": "Female", "locale": "Serbia",     "style": "Natural"},
        {"id": "sr-RS-NicholasNeural",     "name": "Nicholas",    "gender": "Male",   "locale": "Serbia",     "style": "Natural"},
    ],
    "si": [
        {"id": "si-LK-ThiliniNeural",      "name": "Thilini",     "gender": "Female", "locale": "Sri Lanka",  "style": "Natural"},
        {"id": "si-LK-SameeraNeural",      "name": "Sameera",     "gender": "Male",   "locale": "Sri Lanka",  "style": "Natural"},
    ],
    "sk": [
        {"id": "sk-SK-ViktoriaNeural",     "name": "Viktoria",    "gender": "Female", "locale": "Slovakia",   "style": "Natural"},
        {"id": "sk-SK-LukasNeural",        "name": "Lukas",       "gender": "Male",   "locale": "Slovakia",   "style": "Natural"},
    ],
    "sl": [
        {"id": "sl-SI-PetraNeural",        "name": "Petra",       "gender": "Female", "locale": "Slovenia",   "style": "Natural"},
        {"id": "sl-SI-RokNeural",          "name": "Rok",         "gender": "Male",   "locale": "Slovenia",   "style": "Natural"},
    ],
    "so": [
        {"id": "so-SO-UbaxNeural",         "name": "Ubax",        "gender": "Female", "locale": "Somalia",    "style": "Natural"},
        {"id": "so-SO-MuuseNeural",        "name": "Muuse",       "gender": "Male",   "locale": "Somalia",    "style": "Natural"},
    ],
    "su": [
        {"id": "su-ID-TutiNeural",         "name": "Tuti",        "gender": "Female", "locale": "Indonesia",  "style": "Natural"},
        {"id": "su-ID-JajangNeural",       "name": "Jajang",      "gender": "Male",   "locale": "Indonesia",  "style": "Natural"},
    ],
    "sw": [
        {"id": "sw-KE-ZuriNeural",         "name": "Zuri",        "gender": "Female", "locale": "Kenya",      "style": "Natural"},
        {"id": "sw-KE-RafikiNeural",       "name": "Rafiki",      "gender": "Male",   "locale": "Kenya",      "style": "Natural"},
        {"id": "sw-TZ-RehemaNeural",       "name": "Rehema",      "gender": "Female", "locale": "Tanzania",   "style": "Natural"},
    ],
    "ta": [
        {"id": "ta-IN-PallaviNeural",      "name": "Pallavi",     "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "ta-IN-ValluvarNeural",     "name": "Valluvar",    "gender": "Male",   "locale": "India",      "style": "Natural"},
        {"id": "ta-LK-SaranyaNeural",      "name": "Saranya",     "gender": "Female", "locale": "Sri Lanka",  "style": "Natural"},
        {"id": "ta-MY-KaniNeural",         "name": "Kani",        "gender": "Female", "locale": "Malaysia",   "style": "Natural"},
        {"id": "ta-SG-VenbaNeural",        "name": "Venba",       "gender": "Female", "locale": "Singapore",  "style": "Natural"},
    ],
    "te": [
        {"id": "te-IN-ShrutiNeural",       "name": "Shruti",      "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "te-IN-MohanNeural",        "name": "Mohan",       "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "ur": [
        {"id": "ur-PK-UzmaNeural",         "name": "Uzma",        "gender": "Female", "locale": "Pakistan",   "style": "Natural"},
        {"id": "ur-PK-AsadNeural",         "name": "Asad",        "gender": "Male",   "locale": "Pakistan",   "style": "Natural"},
        {"id": "ur-IN-GulNeural",          "name": "Gul",         "gender": "Female", "locale": "India",      "style": "Natural"},
        {"id": "ur-IN-SalmanNeural",       "name": "Salman",      "gender": "Male",   "locale": "India",      "style": "Natural"},
    ],
    "uz": [
        {"id": "uz-UZ-MadinaNeural",       "name": "Madina",      "gender": "Female", "locale": "Uzbekistan", "style": "Natural"},
        {"id": "uz-UZ-SardorNeural",       "name": "Sardor",      "gender": "Male",   "locale": "Uzbekistan", "style": "Natural"},
    ],
    "cy": [
        {"id": "cy-GB-NiaNeural",          "name": "Nia",         "gender": "Female", "locale": "Wales",      "style": "Natural"},
        {"id": "cy-GB-AledNeural",         "name": "Aled",        "gender": "Male",   "locale": "Wales",      "style": "Natural"},
    ],
    "zu": [
        {"id": "zu-ZA-ThandoNeural",       "name": "Thando",      "gender": "Female", "locale": "S. Africa",  "style": "Natural"},
        {"id": "zu-ZA-ThembaNeural",       "name": "Themba",      "gender": "Male",   "locale": "S. Africa",  "style": "Natural"},
    ],
}

# deep_translator language code remapping
DEEP_TRANSLATOR_LANG_MAP = {
    "zh": "zh-CN",
    "zh-TW": "zh-TW",
    "km": "km",
    "jv": "jw",
    "nb": "no",
    "fil": "tl",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_cancelled(job_id):
    return cancel_flags.get(job_id, threading.Event()).is_set()


def update_job(job_id, status=None, progress=None, message=None,
               output=None, error=None, transcript=None, translated=None):
    if job_id not in jobs:
        return
    j = jobs[job_id]
    if status    is not None: j["status"]      = status
    if progress  is not None: j["progress"]    = progress
    if message   is not None: j["message"]     = message
    if output    is not None: j["output_file"] = output
    if error     is not None: j["error"]       = error
    if transcript  is not None: j["transcript"] = transcript
    if translated  is not None: j["translated"] = translated


def check_cancel(job_id):
    if is_cancelled(job_id):
        raise RuntimeError("CANCELLED")


# ── Pipeline steps ────────────────────────────────────────────────────────────

def extract_audio(video_path, audio_path, job_id):
    check_cancel(job_id)
    update_job(job_id, progress=8, message="Extracting audio from video...")
    cmd = ["ffmpeg", "-y", "-i", str(video_path),
           "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
           str(audio_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {r.stderr[-400:]}")


def get_video_duration(video_path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except Exception:
        return None


def transcribe(audio_path, source_lang, job_id):
    check_cancel(job_id)
    update_job(job_id, progress=20, message="Transcribing speech with Whisper AI...")
    from faster_whisper import WhisperModel
    # "tiny" is 3-4x faster than "small" with minimal quality loss.
    # beam_size=1 (greedy) shaves another 30-40% off CPU time.
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    kwargs = {"beam_size": 1, "vad_filter": True}
    if source_lang and source_lang != "auto":
        kwargs["language"] = source_lang.split("-")[0]
    segments, info = model.transcribe(str(audio_path), **kwargs)
    text = ""
    timed = []
    for seg in segments:
        check_cancel(job_id)
        text += seg.text + " "
        timed.append({"start": round(seg.start, 3),
                      "end":   round(seg.end,   3),
                      "text":  seg.text.strip()})
    return text.strip(), timed, info.language


def translate_segment(text, target_lang, source_lang):
    # Use Claude AI for pairs where Google Translate performs poorly
    src_key = DEEP_TRANSLATOR_LANG_MAP.get(source_lang, source_lang)
    pair = (source_lang, target_lang)
    pair_mapped = (src_key, target_lang)
    if pair in CLAUDE_PREFERRED_PAIRS or pair_mapped in CLAUDE_PREFERRED_PAIRS:
        try:
            return translate_with_claude(text, source_lang, target_lang)
        except Exception as e:
            print(f"[Claude translate] failed ({e}), falling back to Google Translate")

    from deep_translator import GoogleTranslator
    src = "auto" if source_lang in ("auto", "") else source_lang.split("-")[0]
    tgt = DEEP_TRANSLATOR_LANG_MAP.get(target_lang, target_lang)
    src = DEEP_TRANSLATOR_LANG_MAP.get(src, src)
    translator = GoogleTranslator(source=src, target=tgt)
    if len(text) <= 4800:
        return translator.translate(text)
    chunks = [text[i:i+4800] for i in range(0, len(text), 4800)]
    return " ".join(translator.translate(c) for c in chunks)


# Unique separator that won't appear in normal speech
_SEP = "\n||||\n"

def translate_segments(segments, target_lang, source_lang, job_id):
    """Translate all segments in a single API call instead of one per segment.
    Falls back to per-segment translation if the batch result count mismatches."""
    check_cancel(job_id)
    update_job(job_id, progress=42,
               message=f"Translating to {LANGUAGES.get(target_lang, target_lang)}...")

    texts = [s["text"] for s in segments]
    if not texts:
        return []

    # Batch: join with a separator, translate once, split back
    try:
        joined     = _SEP.join(texts)
        translated = translate_segment(joined, target_lang, source_lang)
        parts      = translated.split(_SEP.strip()) if _SEP.strip() in translated \
                     else translated.split("||||")
        if len(parts) == len(texts):
            return [p.strip() for p in parts]
    except Exception as e:
        print(f"[batch translate] failed ({e}), falling back to per-segment")

    # Fallback: translate one by one
    result = []
    for seg in segments:
        check_cancel(job_id)
        result.append(translate_segment(seg["text"], target_lang, source_lang) or "")
    return result


def tts_edge(text, voice_id, out_mp3, rate="+0%"):
    """Generate TTS using Microsoft Edge neural voice (edge-tts package).
    rate: edge-tts rate string e.g. '+0%', '+20%', '-20%'
    """
    import edge_tts

    async def _run():
        communicate = edge_tts.Communicate(text, voice_id, rate=rate)
        await communicate.save(str(out_mp3))

    asyncio.run(_run())


def translate_with_claude(text, source_lang, target_lang):
    """Use Claude AI for translation pairs that Google Translate handles poorly,
    especially Chinese → Khmer and other low-resource language pairs."""
    import urllib.request
    import json

    # Map language codes to full names for the prompt
    lang_names = {
        "zh": "Simplified Chinese", "zh-CN": "Simplified Chinese",
        "zh-TW": "Traditional Chinese",
        "km": "Khmer (Cambodian)",
        "en": "English", "ja": "Japanese", "ko": "Korean",
        "fr": "French", "de": "German", "es": "Spanish",
        "vi": "Vietnamese", "th": "Thai", "lo": "Lao",
        "my": "Burmese", "id": "Indonesian", "ms": "Malay",
    }
    src_name = lang_names.get(source_lang, source_lang)
    tgt_name = lang_names.get(target_lang, target_lang)

    system_prompt = (
        f"You are an expert translator specializing in {src_name} to {tgt_name} translation. "
        f"You have deep knowledge of Khmer linguistics, grammar, and natural speech patterns. "
        f"Translate the given text accurately and naturally. "
        f"Output ONLY the translated text with no explanations, notes, or extra content."
    )
    user_prompt = (
        f"Translate this {src_name} text to {tgt_name}. "
        f"Make it sound natural and fluent in {tgt_name}:\n\n{text}"
    )

    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1000,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}]
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        return result["content"][0]["text"].strip()


# Language pairs where Claude gives dramatically better results than Google Translate
CLAUDE_PREFERRED_PAIRS = {
    ("zh", "km"), ("zh-CN", "km"), ("zh-TW", "km"),
    ("zh", "lo"), ("zh-CN", "lo"),
    ("zh", "my"), ("zh-CN", "my"),
}



def tts_gtts_fallback(text, lang, out_mp3):
    from gtts import gTTS
    gtts_lang = DEEP_TRANSLATOR_LANG_MAP.get(lang, lang)
    # gTTS only takes the base language code
    gtts_lang = gtts_lang.split("-")[0]
    gTTS(text=text, lang=gtts_lang, slow=False).save(str(out_mp3))


def get_audio_duration(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except Exception:
        return None


def time_stretch(src_path, dst_path, target_dur, src_dur):
    """Stretch/compress audio to fit target_dur using ffmpeg atempo chain."""
    if src_dur is None or src_dur <= 0 or target_dur <= 0:
        subprocess.run(["ffmpeg", "-y", "-i", str(src_path), str(dst_path)],
                       capture_output=True)
        return
    ratio = max(0.1, min(src_dur / target_dur, 10.0))
    filters = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r *= 2.0
    filters.append(f"atempo={r:.6f}")
    cmd = ["ffmpeg", "-y", "-i", str(src_path),
           "-filter:a", ",".join(filters),
           "-acodec", "pcm_s16le", str(dst_path)]
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    if r2.returncode != 0:
        subprocess.run(["ffmpeg", "-y", "-i", str(src_path),
                        "-acodec", "pcm_s16le", str(dst_path)],
                       capture_output=True)


def build_synced_audio(segments, translated_texts, target_lang, voice_id,
                       video_duration, tmp, job_id, tts_rate="+0%"):
    """Build a full-length WAV with each translated segment time-stretched
    to exactly fill the original speaker's time window.
    TTS for all segments is generated in parallel."""
    check_cancel(job_id)
    update_job(job_id, progress=62, message="Generating time-synced AI voice segments...")

    SAMPLE_RATE = 22050

    def make_silence(duration_sec, out_path):
        if duration_sec <= 0:
            return False
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi",
             "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono",
             "-t", f"{duration_sec:.6f}",
             "-acodec", "pcm_s16le", str(out_path)],
            capture_output=True
        )
        return True

    # ── Step 1: generate all TTS files in parallel ────────────────────────────
    def generate_tts(args):
        i, trans_text = args
        if not trans_text.strip():
            return i, None
        raw_mp3 = tmp / f"tts_raw_{i}.mp3"
        raw_wav = tmp / f"tts_raw_{i}.wav"
        try:
            tts_edge(trans_text, voice_id, raw_mp3, rate=tts_rate)
        except Exception as e:
            print(f"[seg {i}] edge-tts failed ({e}), falling back to gTTS")
            try:
                tts_gtts_fallback(trans_text, target_lang, raw_mp3)
            except Exception as e2:
                print(f"[seg {i}] gTTS also failed ({e2}), skipping")
                return i, None
        # MP3 → WAV
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp3),
             "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), str(raw_wav)],
            capture_output=True
        )
        return i, raw_wav if raw_wav.exists() else None

    from concurrent.futures import ThreadPoolExecutor, as_completed
    valid_pairs = [(i, t) for i, t in enumerate(translated_texts)
                   if t.strip() and segments[i]["end"] - segments[i]["start"] > 0]

    tts_results = {}  # i → raw_wav path or None
    max_workers = min(8, len(valid_pairs))
    if max_workers > 0:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(generate_tts, p): p[0] for p in valid_pairs}
            for fut in as_completed(futures):
                if is_cancelled(job_id):
                    break
                idx, wav = fut.result()
                tts_results[idx] = wav

    # ── Step 2: stretch + assemble in order ──────────────────────────────────
    concat_parts = []
    cursor = 0.0

    for i, (seg, trans_text) in enumerate(zip(segments, translated_texts)):
        seg_start = seg["start"]
        seg_end   = seg["end"]
        seg_dur   = seg_end - seg_start

        if not trans_text.strip() or seg_dur <= 0:
            continue

        raw_wav = tts_results.get(i)
        if raw_wav is None:
            continue

        # Silence before this segment
        gap = seg_start - cursor
        if gap > 0.01:
            sil_path = tmp / f"sil_{i}.wav"
            make_silence(gap, sil_path)
            concat_parts.append(sil_path)
            cursor += gap

        # Time-stretch to fit the segment window
        tts_dur  = get_audio_duration(raw_wav)
        stretched = tmp / f"tts_stretched_{i}.wav"
        if tts_dur:
            time_stretch(raw_wav, stretched, seg_dur, tts_dur)
        else:
            stretched = raw_wav

        if not stretched.exists():
            continue

        # Trim to exact segment duration (safety)
        trimmed = tmp / f"tts_trimmed_{i}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(stretched),
             "-t", f"{seg_dur:.6f}",
             "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), str(trimmed)],
            capture_output=True
        )
        if not trimmed.exists():
            continue

        actual_dur = get_audio_duration(trimmed) or seg_dur
        concat_parts.append(trimmed)
        cursor = seg_start + actual_dur

    check_cancel(job_id)

    # Trailing silence
    if video_duration and cursor < video_duration - 0.05:
        tail = tmp / "tail_silence.wav"
        make_silence(video_duration - cursor, tail)
        concat_parts.append(tail)

    if not concat_parts:
        raise RuntimeError("No audio segments were generated.")

    concat_list = tmp / "concat_list.txt"
    with open(concat_list, "w") as f:
        for p in concat_parts:
            f.write(f"file '{p}'\n")

    final_audio = tmp / "final_synced.wav"
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
         "-i", str(concat_list),
         "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), str(final_audio)],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        raise RuntimeError(f"Audio assembly failed: {r.stderr[-400:]}")
    return final_audio


def merge_video(video_path, audio_path, output_path, job_id):
    check_cancel(job_id)
    update_job(job_id, progress=90, message="Merging synced audio into video...")
    cmd = ["ffmpeg", "-y",
           "-i", str(video_path), "-i", str(audio_path),
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-shortest",
           str(output_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Merge failed: {r.stderr[-400:]}")


def process_video(job_id, video_path, source_lang, target_lang, voice_id, tts_rate="+0%"):
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_audio  = tmp / "raw.wav"
            output_vid = OUTPUT_DIR / f"{job_id}_output.mp4"

            extract_audio(video_path, raw_audio, job_id)
            video_duration = get_video_duration(video_path)

            original_text, segments, detected = transcribe(raw_audio, source_lang, job_id)
            update_job(job_id, transcript=original_text)

            if not original_text.strip():
                raise RuntimeError("No speech detected in the video.")

            translated_texts = translate_segments(segments, target_lang, detected, job_id)
            update_job(job_id, translated=" ".join(translated_texts))

            synced_audio = build_synced_audio(
                segments, translated_texts, target_lang, voice_id,
                video_duration, tmp, job_id, tts_rate=tts_rate
            )
            merge_video(video_path, synced_audio, output_vid, job_id)

            update_job(job_id, status="done", progress=100,
                       message="Translation complete! 🎉",
                       output=str(output_vid))

    except RuntimeError as e:
        if "CANCELLED" in str(e):
            update_job(job_id, status="cancelled", progress=0, message="Processing cancelled.")
        else:
            update_job(job_id, status="error", error=str(e), message=f"Error: {e}")
    except Exception as e:
        update_job(job_id, status="error", error=str(e), message=f"Error: {e}")
    finally:
        try:
            os.remove(video_path)
        except Exception:
            pass
        cancel_flags.pop(job_id, None)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/api/languages")
def get_languages():
    return jsonify(LANGUAGES)

@app.route("/api/voices/<lang>")
def get_voices(lang):
    """Return available neural voices for a given target language."""
    voices = EDGE_VOICES.get(lang, [])
    if not voices:
        # Try base language code (e.g. zh-TW → zh)
        base = lang.split("-")[0]
        voices = EDGE_VOICES.get(base, [])
    return jsonify(voices)

@app.route("/api/upload_chunk", methods=["POST"])
def upload_chunk():
    """Receive one chunk of a multipart upload."""
    upload_id    = request.form.get("upload_id")
    chunk_index  = request.form.get("chunk_index", type=int)
    total_chunks = request.form.get("total_chunks", type=int)

    if not upload_id or chunk_index is None or total_chunks is None:
        return jsonify({"error": "Missing chunk metadata"}), 400

    chunk_dir = UPLOAD_DIR / f"chunks_{upload_id}"
    chunk_dir.mkdir(exist_ok=True)

    chunk_file = chunk_dir / f"{chunk_index:06d}.part"
    request.files["chunk"].save(str(chunk_file))

    return jsonify({"ok": True, "chunk": chunk_index})


@app.route("/api/upload_finalize", methods=["POST"])
def upload_finalize():
    """Reassemble chunks and kick off the processing job."""
    import shutil
    data         = request.get_json()
    upload_id    = data.get("upload_id")
    total_chunks = data.get("total_chunks")
    filename     = data.get("filename", "video.mp4")
    source_lang  = data.get("source_lang", "auto")
    target_lang  = data.get("target_lang", "en")
    voice_id     = data.get("voice_id", "")

    if not voice_id:
        voices   = EDGE_VOICES.get(target_lang, EDGE_VOICES.get(target_lang.split("-")[0], []))
        voice_id = voices[0]["id"] if voices else "en-US-JennyNeural"

    ext        = Path(filename).suffix or ".mp4"
    job_id     = str(uuid.uuid4())[:8]
    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    chunk_dir  = UPLOAD_DIR / f"chunks_{upload_id}"

    # Convert speed multiplier (0.5–2.0) to edge-tts rate string (+/- %)
    try:
        speed_val = float(data.get("speed", 1.0))
    except (TypeError, ValueError):
        speed_val = 1.0
    speed_pct = int(round((speed_val - 1.0) * 100))
    tts_rate = f"+{speed_pct}%" if speed_pct >= 0 else f"{speed_pct}%"

    try:
        with open(video_path, "wb") as out:
            for i in range(total_chunks):
                part = chunk_dir / f"{i:06d}.part"
                with open(part, "rb") as p:
                    out.write(p.read())
    except Exception as e:
        return jsonify({"error": f"Reassembly failed: {e}"}), 500
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)

    jobs[job_id] = {
        "status": "processing", "progress": 0,
        "message": "Starting...", "output_file": None,
        "error": None, "transcript": "", "translated": "",
        "voice_id": voice_id,
    }
    cancel_flags[job_id] = threading.Event()

    threading.Thread(
        target=process_video,
        args=(job_id, str(video_path), source_lang, target_lang, voice_id, tts_rate),
        daemon=True
    ).start()
    return jsonify({"job_id": job_id})


@app.route("/api/upload", methods=["POST"])
def upload():
    """Legacy single-shot upload (fallback for small files)."""
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    file        = request.files["video"]
    source_lang = request.form.get("source_lang", "auto")
    target_lang = request.form.get("target_lang", "en")
    voice_id    = request.form.get("voice_id", "")

    if not voice_id:
        voices   = EDGE_VOICES.get(target_lang, EDGE_VOICES.get(target_lang.split("-")[0], []))
        voice_id = voices[0]["id"] if voices else "en-US-JennyNeural"

    # Convert speed multiplier to edge-tts rate string
    try:
        speed_val = float(request.form.get("speed", 1.0))
    except (TypeError, ValueError):
        speed_val = 1.0
    speed_pct = int(round((speed_val - 1.0) * 100))
    tts_rate = f"+{speed_pct}%" if speed_pct >= 0 else f"{speed_pct}%"

    ext        = Path(file.filename).suffix or ".mp4"
    job_id     = str(uuid.uuid4())[:8]
    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    file.save(str(video_path))

    jobs[job_id] = {
        "status": "processing", "progress": 0,
        "message": "Starting...", "output_file": None,
        "error": None, "transcript": "", "translated": "",
        "voice_id": voice_id,
    }
    cancel_flags[job_id] = threading.Event()

    threading.Thread(
        target=process_video,
        args=(job_id, str(video_path), source_lang, target_lang, voice_id, tts_rate),
        daemon=True
    ).start()
    return jsonify({"job_id": job_id})


@app.route("/api/cancel/<job_id>", methods=["POST"])
def cancel(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    if job_id in cancel_flags:
        cancel_flags[job_id].set()
    update_job(job_id, status="cancelled", progress=0, message="Cancelling...")
    return jsonify({"ok": True})


@app.route("/api/status/<job_id>")
def status(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(jobs[job_id])


@app.route("/api/download/<job_id>")
def download(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    j = jobs[job_id]
    if j["status"] != "done" or not j["output_file"]:
        return jsonify({"error": "Not ready"}), 400
    return send_file(j["output_file"], as_attachment=True,
                     download_name=f"translated_{job_id}.mp4")


if __name__ == "__main__":
    print("\n🌐 AI Video Translator running at: http://localhost:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=False)