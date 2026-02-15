import os
import warnings
import asyncio
import logging
import io  # For in-memory byte buffer
import base64
import torch
from langdetect import detect
from transformers import BartForConditionalGeneration, BartTokenizer, AutoModelForSeq2SeqLM, NllbTokenizer, pipeline
from audio_recorder_streamlit import audio_recorder
from faster_whisper import WhisperModel
import streamlit as st

# Set Streamlit page configuration 
st.set_page_config(layout="wide")

# Set up threading using query parameters
params = st.query_params  # Fetch current query parameters
params['threading'] = 'true'  # Add threading as a parameter
st.session_state['params'] = params  # Store params in session state

language_df = [{'language_name': 'Afrikaans', 'nllb_language_code': 'afr_Latn', 'langdetect_code': 'af'}, {'language_name': 'Akan', 'nllb_language_code': 'aka_Latn', 'langdetect_code': 'ak'}, {'language_name': 'Arabic', 'nllb_language_code': 'arb_Arab', 'langdetect_code': 'ar'}, {'language_name': 'Amharic', 'nllb_language_code': 'amh_Ethi', 'langdetect_code': 'am'}, {'language_name': 'Armenian', 'nllb_language_code': 'hye_Armn', 'langdetect_code': 'hy'}, {'language_name': 'Assamese', 'nllb_language_code': 'asm_Beng', 'langdetect_code': 'as'}, {'language_name': 'Bambara', 'nllb_language_code': 'bam_Latn', 'langdetect_code': 'bm'}, {'language_name': 'Bashkir', 'nllb_language_code': 'bak_Cyrl', 'langdetect_code': 'ba'}, {'language_name': 'Basque', 'nllb_language_code': 'eus_Latn', 'langdetect_code': 'eu'}, {'language_name': 'Belarusian', 'nllb_language_code': 'bel_Cyrl', 'langdetect_code': 'be'}, {'language_name': 'Bengali', 'nllb_language_code': 'ben_Beng', 'langdetect_code': 'bn'}, {'language_name': 'Bosnian', 'nllb_language_code': 'bos_Latn', 'langdetect_code': 'bs'}, {'language_name': 'Bulgarian', 'nllb_language_code': 'bul_Cyrl', 'langdetect_code': 'bg'}, {'language_name': 'Burmese', 'nllb_language_code': 'mya_Mymr', 'langdetect_code': 'my'}, {'language_name': 'Catalan', 'nllb_language_code': 'cat_Latn', 'langdetect_code': 'ca'}, {'language_name': 'Chinese (Simplified)', 'nllb_language_code': 'zho_Hans', 'langdetect_code': 'zh-cn'}, {'language_name': 'Chinese (Traditional)', 'nllb_language_code': 'zho_Hant', 'langdetect_code': 'zh-tw'}, {'language_name': 'Croatian', 'nllb_language_code': 'hrv_Latn', 'langdetect_code': 'hr'}, {'language_name': 'Czech', 'nllb_language_code': 'ces_Latn', 'langdetect_code': 'cs'}, {'language_name': 'Danish', 'nllb_language_code': 'dan_Latn', 'langdetect_code': 'da'}, {'language_name': 'Dutch', 'nllb_language_code': 'nld_Latn', 'langdetect_code': 'nl'}, {'language_name': 'Dzongkha', 'nllb_language_code': 'dzo_Tibt', 'langdetect_code': 'dz'}, {'language_name': 'English', 'nllb_language_code': 'eng_Latn', 'langdetect_code': 'en'}, {'language_name': 'Esperanto', 'nllb_language_code': 'epo_Latn', 'langdetect_code': 'eo'}, {'language_name': 'Estonian', 'nllb_language_code': 'est_Latn', 'langdetect_code': 'et'}, {'language_name': 'Ewe', 'nllb_language_code': 'ewe_Latn', 'langdetect_code': 'ee'}, {'language_name': 'Faroese', 'nllb_language_code': 'fao_Latn', 'langdetect_code': 'fo'}, {'language_name': 'Fijian', 'nllb_language_code': 'fij_Latn', 'langdetect_code': 'fj'}, {'language_name': 'Finnish', 'nllb_language_code': 'fin_Latn', 'langdetect_code': 'fi'}, {'language_name': 'French', 'nllb_language_code': 'fra_Latn', 'langdetect_code': 'fr'}, {'language_name': 'Galician', 'nllb_language_code': 'glg_Latn', 'langdetect_code': 'gl'}, {'language_name': 'Ganda', 'nllb_language_code': 'lug_Latn', 'langdetect_code': 'lg'}, {'language_name': 'Georgian', 'nllb_language_code': 'kat_Geor', 'langdetect_code': 'ka'}, {'language_name': 'German', 'nllb_language_code': 'deu_Latn', 'langdetect_code': 'de'}, {'language_name': 'Greek', 'nllb_language_code': 'ell_Grek', 'langdetect_code': 'el'}, {'language_name': 'Guarani', 'nllb_language_code': 'grn_Latn', 'langdetect_code': 'gn'}, {'language_name': 'Gujarati', 'nllb_language_code': 'guj_Gujr', 'langdetect_code': 'gu'}, {'language_name': 'Hausa', 'nllb_language_code': 'hau_Latn', 'langdetect_code': 'ha'}, {'language_name': 'Hebrew', 'nllb_language_code': 'heb_Hebr', 'langdetect_code': 'he'}, {'language_name': 'Hindi', 'nllb_language_code': 'hin_Deva', 'langdetect_code': 'hi'}, {'language_name': 'Hungarian', 'nllb_language_code': 'hun_Latn', 'langdetect_code': 'hu'}, {'language_name': 'Icelandic', 'nllb_language_code': 'isl_Latn', 'langdetect_code': 'is'}, {'language_name': 'Igbo', 'nllb_language_code': 'ibo_Latn', 'langdetect_code': 'ig'}, {'language_name': 'Indonesian', 'nllb_language_code': 'ind_Latn', 'langdetect_code': 'id'}, {'language_name': 'Irish', 'nllb_language_code': 'gle_Latn', 'langdetect_code': 'ga'}, {'language_name': 'Italian', 'nllb_language_code': 'ita_Latn', 'langdetect_code': 'it'}, {'language_name': 'Japanese', 'nllb_language_code': 'jpn_Jpan', 'langdetect_code': 'ja'}, {'language_name': 'Javanese', 'nllb_language_code': 'jav_Latn', 'langdetect_code': 'jv'}, {'language_name': 'Kannada', 'nllb_language_code': 'kan_Knda', 'langdetect_code': 'kn'}, {'language_name': 'Kazakh', 'nllb_language_code': 'kaz_Cyrl', 'langdetect_code': 'kk'}, {'language_name': 'Khmer', 'nllb_language_code': 'khm_Khmr', 'langdetect_code': 'km'}, {'language_name': 'Kikuyu', 'nllb_language_code': 'kik_Latn', 'langdetect_code': 'ki'}, {'language_name': 'Kinyarwanda', 'nllb_language_code': 'kin_Latn', 'langdetect_code': 'rw'}, {'language_name': 'Korean', 'nllb_language_code': 'kor_Hang', 'langdetect_code': 'ko'}, {'language_name': 'Kyrgyz', 'nllb_language_code': 'kir_Cyrl', 'langdetect_code': 'ky'}, {'language_name': 'Lao', 'nllb_language_code': 'lao_Laoo', 'langdetect_code': 'lo'}, {'language_name': 'Limburgish', 'nllb_language_code': 'lim_Latn', 'langdetect_code': 'li'}, {'language_name': 'Lingala', 'nllb_language_code': 'lin_Latn', 'langdetect_code': 'ln'}, {'language_name': 'Lithuanian', 'nllb_language_code': 'lit_Latn', 'langdetect_code': 'lt'}, {'language_name': 'Luxembourgish', 'nllb_language_code': 'ltz_Latn', 'langdetect_code': 'lb'}, {'language_name': 'Macedonian', 'nllb_language_code': 'mkd_Cyrl', 'langdetect_code': 'mk'}, {'language_name': 'Malayalam', 'nllb_language_code': 'mal_Mlym', 'langdetect_code': 'ml'}, {'language_name': 'Maltese', 'nllb_language_code': 'mlt_Latn', 'langdetect_code': 'mt'}, {'language_name': 'Maori', 'nllb_language_code': 'mri_Latn', 'langdetect_code': 'mi'}, {'language_name': 'Marathi', 'nllb_language_code': 'mar_Deva', 'langdetect_code': 'mr'}, {'language_name': 'Nepali', 'nllb_language_code': 'npi_Deva', 'langdetect_code': 'ne'}, {'language_name': 'Norwegian Nynorsk', 'nllb_language_code': 'nno_Latn', 'langdetect_code': 'nn'}, {'language_name': 'Occitan', 'nllb_language_code': 'oci_Latn', 'langdetect_code': 'oc'}, {'language_name': 'Polish', 'nllb_language_code': 'pol_Latn', 'langdetect_code': 'pl'}, {'language_name': 'Portuguese', 'nllb_language_code': 'por_Latn', 'langdetect_code': 'pt'}, {'language_name': 'Romanian', 'nllb_language_code': 'ron_Latn', 'langdetect_code': 'ro'}, {'language_name': 'Russian', 'nllb_language_code': 'rus_Cyrl', 'langdetect_code': 'ru'}, {'language_name': 'Samoan', 'nllb_language_code': 'smo_Latn', 'langdetect_code': 'sm'}, {'language_name': 'Sango', 'nllb_language_code': 'sag_Latn', 'langdetect_code': 'sg'}, {'language_name': 'Sanskrit', 'nllb_language_code': 'san_Deva', 'langdetect_code': 'sa'}, {'language_name': 'Sardinian', 'nllb_language_code': 'srd_Latn', 'langdetect_code': 'sc'}, {'language_name': 'Scottish Gaelic', 'nllb_language_code': 'gla_Latn', 'langdetect_code': 'gd'}, {'language_name': 'Serbian', 'nllb_language_code': 'srp_Cyrl', 'langdetect_code': 'sr'}, {'language_name': 'Shona', 'nllb_language_code': 'sna_Latn', 'langdetect_code': 'sn'}, {'language_name': 'Sindhi', 'nllb_language_code': 'snd_Arab', 'langdetect_code': 'sd'}, {'language_name': 'Sinhala', 'nllb_language_code': 'sin_Sinh', 'langdetect_code': 'si'}, {'language_name': 'Slovak', 'nllb_language_code': 'slk_Latn', 'langdetect_code': 'sk'}, {'language_name': 'Slovenian', 'nllb_language_code': 'slv_Latn', 'langdetect_code': 'sl'}, {'language_name': 'Somali', 'nllb_language_code': 'som_Latn', 'langdetect_code': 'so'}, {'language_name': 'Southern Sotho', 'nllb_language_code': 'sot_Latn', 'langdetect_code': 'st'}, {'language_name': 'Spanish', 'nllb_language_code': 'spa_Latn', 'langdetect_code': 'es'}, {'language_name': 'Sundanese', 'nllb_language_code': 'sun_Latn', 'langdetect_code': 'su'}, {'language_name': 'Swahili', 'nllb_language_code': 'swh_Latn', 'langdetect_code': 'sw'}, {'language_name': 'Swati', 'nllb_language_code': 'ssw_Latn', 'langdetect_code': 'ss'}, {'language_name': 'Swedish', 'nllb_language_code': 'swe_Latn', 'langdetect_code': 'sv'}, {'language_name': 'Tagalog', 'nllb_language_code': 'tgl_Latn', 'langdetect_code': 'tl'}, {'language_name': 'Tajik', 'nllb_language_code': 'tgk_Cyrl', 'langdetect_code': 'tg'}, {'language_name': 'Tamil', 'nllb_language_code': 'tam_Taml', 'langdetect_code': 'ta'}, {'language_name': 'Tatar', 'nllb_language_code': 'tat_Cyrl', 'langdetect_code': 'tt'}, {'language_name': 'Telugu', 'nllb_language_code': 'tel_Telu', 'langdetect_code': 'te'}, {'language_name': 'Thai', 'nllb_language_code': 'tha_Thai', 'langdetect_code': 'th'}, {'language_name': 'Tigrinya', 'nllb_language_code': 'tir_Ethi', 'langdetect_code': 'ti'}, {'language_name': 'Tsonga', 'nllb_language_code': 'tso_Latn', 'langdetect_code': 'ts'}, {'language_name': 'Tswana', 'nllb_language_code': 'tsn_Latn', 'langdetect_code': 'tn'}, {'language_name': 'Turkish', 'nllb_language_code': 'tur_Latn', 'langdetect_code': 'tr'}, {'language_name': 'Turkmen', 'nllb_language_code': 'tuk_Latn', 'langdetect_code': 'tk'}, {'language_name': 'Twi', 'nllb_language_code': 'twi_Latn', 'langdetect_code': 'tw'}, {'language_name': 'Ukrainian', 'nllb_language_code': 'ukr_Cyrl', 'langdetect_code': 'uk'}, {'language_name': 'Urdu', 'nllb_language_code': 'urd_Arab', 'langdetect_code': 'ur'}, {'language_name': 'Vietnamese', 'nllb_language_code': 'vie_Latn', 'langdetect_code': 'vi'}, {'language_name': 'Welsh', 'nllb_language_code': 'cym_Latn', 'langdetect_code': 'cy'}, {'language_name': 'Wolof', 'nllb_language_code': 'wol_Latn', 'langdetect_code': 'wo'}, {'language_name': 'Xhosa', 'nllb_language_code': 'xho_Latn', 'langdetect_code': 'xh'}, {'language_name': 'Yoruba', 'nllb_language_code': 'yor_Latn', 'langdetect_code': 'yo'}, {'language_name': 'Zulu', 'nllb_language_code': 'zul_Latn', 'langdetect_code': 'zu'}]


# Set up environment
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Language dictionary creation
def create_language_dict(language_df):
    return {lang['langdetect_code']: lang for lang in language_df}

language_dict = create_language_dict(language_df)  # Initialize language dictionary

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize models
@st.cache_resource(show_spinner=False)
def load_models():
    summarizer_model = BartForConditionalGeneration.from_pretrained("sshleifer/distilbart-cnn-12-6").to(device)
    summarizer_tokenizer = BartTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    whisper_model = WhisperModel("small", device=device.type, compute_type="int8" if device.type == "cpu" else "float16")
    nllb_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
    nllb_model = torch.quantization.quantize_dynamic(nllb_model, {torch.nn.Linear}, dtype=torch.qint8).to(device)
    nllb_tokenizer = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    translation_pipeline = pipeline('translation', model=nllb_model, tokenizer=nllb_tokenizer, device=0 if torch.cuda.is_available() else -1)
    return summarizer_model, summarizer_tokenizer, whisper_model, translation_pipeline

summarizer_model, summarizer_tokenizer, whisper_model, translation_pipeline = load_models()

# Function to transcribe audio only if it hasn't been processed yet
def transcribe_audio(wav_audio_data):
    if "processed_audio" not in st.session_state:
        audio_buffer = io.BytesIO(wav_audio_data)
        segments, _ = whisper_model.transcribe(audio_buffer)
        st.session_state["processed_audio"] = ''.join([segment.text for segment in segments])
        logging.info("Audio transcription completed.")
    return st.session_state["processed_audio"]


# Function for language detection and mapping only if not previously detected
def detect_language_and_map_to_nllb(text, language_dict):
    if "detected_lang_code" not in st.session_state:
        detected_lang_code = detect(text)
        st.session_state["detected_lang_code"] = detected_lang_code
        logging.info(f"Detected language '{detected_lang_code}'")
    return st.session_state["detected_lang_code"]

# Function to split the text into chunks for long inputs
def split_into_chunks(text, max_chunk_length=512):
    words = text.split()
    return [' '.join(words[i:i + max_chunk_length]) for i in range(0, len(words), max_chunk_length)]

# Function to determine dynamic max and min summary lengths
def dynamic_summary_length(text):
    input_word_count = len(text.split())
    if input_word_count > 100:
        max_summary_length = 80
        min_summary_length = 50
    else:
        max_summary_length = min(60, input_word_count)
        min_summary_length = min(50, input_word_count - 1)
    return max_summary_length, min_summary_length

# Function to summarize large text with dynamic length adjustment
def summarize_large_text(text):
    chunks = split_into_chunks(text, max_chunk_length=512)
    summarized_chunks = []
    for chunk in chunks:
        max_length, min_length = dynamic_summary_length(chunk)
        inputs = summarizer_tokenizer([chunk], max_length=1024, return_tensors="pt", truncation=True).input_ids.to(device)
        summary_ids = summarizer_model.generate(
            inputs,
            max_length=max_length,
            min_length=min_length,
            length_penalty=1.5,
            num_beams=4,
            early_stopping=True
        )
        summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        summarized_chunks.append(summary)
    return ' '.join(summarized_chunks)

# Function for parallel translation and summarization
async def translate_and_summarize(input_text, src_lang_code, tgt_lang_code, translation_pipeline):
    translate_task = asyncio.create_task(translate_text(input_text, src_lang_code, "eng_Latn", translation_pipeline))
    english_text = await translate_task
    summarized_text = summarize_large_text(english_text)
    translate_back_task = asyncio.create_task(translate_text(summarized_text, "eng_Latn", tgt_lang_code, translation_pipeline))
    summarized_translated_text = await translate_back_task
    return summarized_translated_text

# Function for translation
async def translate_text(text, src_lang_code, tgt_lang_code, translation_pipeline):
    try:
        with torch.no_grad():
            translated_text = translation_pipeline(text, src_lang=src_lang_code, tgt_lang=tgt_lang_code, max_length=1024)[0]['translation_text']
    except Exception as e:
        logging.error("Translation error: %s", str(e))
        translated_text = "Translation Error"
    return translated_text

# Function to load images from a local file path
def load_image_from_file(file_path):
    with open(file_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode()
    return encoded_image

# Set file paths for logo and background image
logo_path = "images/logo.png"
background_path = "images/bg.jpg"

# Load images
logo_image = load_image_from_file(logo_path)
background_image = load_image_from_file(background_path)

# Update the frontend with images
st.markdown(f"""
    <style>
    .stApp {{ background-image: url("data:image/jpg;base64,{background_image}"); background-size: cover; background-position: center; }}
    .logo {{ margin-top: -20px; margin-left: 20px; width: 120px; }}
    .title {{ position: absolute; top: 90%; left: 50%; transform: translate(-50%, -50%); font-size: 2.5em; font-weight: bold; }}
    </style>
    """, unsafe_allow_html=True)

st.markdown(f"""<div style="display: flex; align-items: center;"><img src="data:image/png;base64,{logo_image}" class="logo"><h1 class="title">Element Global Translator</h1></div>""", unsafe_allow_html=True)

# Input columns
col1, col2 = st.columns([2, 2])

with col1:
    # Use a separate variable for displaying in text area, not st.session_state["input_text"]
    display_text = st.session_state.get("processed_audio", "")
    input_text = st.text_area("Input Text:", display_text, key="input_text", height=100)

    # Audio Recorder Widget
    wav_audio_data = audio_recorder(text="Click here to record", icon_name="microphone", icon_size="2x", recording_color="#e74c3c", neutral_color="#1e1c1c")
    if wav_audio_data:
        st.session_state["audio_data"] = wav_audio_data
        st.session_state.pop("processed_audio", None)
        st.session_state.pop("detected_lang_code", None)

    # Buttons for "Translate" and "Summarize"
    button_col1, button_col2 = st.columns([1, 1])

    with button_col1:
        if st.button("Translate", key="translate_button"):
            if "audio_data" in st.session_state:
                # Step 1: Transcribe the audio if not already done
                input_text = transcribe_audio(st.session_state["audio_data"])
                st.session_state["processed_audio"] = input_text

            if input_text.strip() == "":
                st.error("Please enter text to translate.")
            else:
                src_lang_code = detect_language_and_map_to_nllb(input_text, language_dict)
                if not src_lang_code:
                    st.error("Unable to detect language or map it to NLLB language code.")
                else:
                    target_language_name = st.session_state.get("target_language_name")
                    tgt_lang_code = next((lang['nllb_language_code'] for lang in language_df if lang['language_name'] == target_language_name), None)
                    translated_text = asyncio.run(translate_text(input_text, src_lang_code, tgt_lang_code,translation_pipeline))
                    st.session_state["translated_text"] = translated_text

    with button_col2:
        if st.button("Summarize", key="summarize_button"):
            if input_text.strip() == "":
                st.error("Please enter text to summarize.")
            else:
                src_lang_code = detect_language_and_map_to_nllb(input_text, language_dict)
                if not src_lang_code:
                    st.error("Unable to detect language or map it to NLLB language code.")
                else:
                    target_language_name = st.session_state.get("target_language_name")
                    tgt_lang_code = next((lang['nllb_language_code'] for lang in language_df if lang['language_name'] == target_language_name), None)
                    summarized_translated_text = asyncio.run(
                        translate_and_summarize(input_text, src_lang_code, tgt_lang_code, translation_pipeline)
                    )
                    st.session_state["summarized_text"] = summarized_translated_text

# Output columns
with col2:
    target_language = st.selectbox(
        "Select Output Language:", 
        [lang['language_name'] for lang in language_df], 
        key="target_language_name"
    )

    # Translation Output Display
    st.text_area(
        "Translation", 
        value=st.session_state.get("translated_text", ""), 
        key="output_text", 
        height=150
    )

    # Summarized Text Output Display
st.text_area(
        "Summarized Text", 
        value=st.session_state.get("summarized_text", ""), 
        key="summarized_text_output", 
        height=150
    )

# Initialize session state variables if not set
if "translated_text" not in st.session_state:
    st.session_state["translated_text"] = ""

if "summarized_text" not in st.session_state:
    st.session_state["summarized_text"] = ""
