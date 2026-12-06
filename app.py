"""Streamlit app: emotion trends in an Urdu podcast episode.
Model: multilingual-e5-base fine-tuned on the human emotion labels (12 classes), exported by NB4_Final_Complete.ipynb.
Needs meta.json next to this file. model_weights.pt is downloaded once from Google Drive (WEIGHTS_DRIVE_ID below).
"""
import gc, json, os, re, time
import numpy as np, pandas as pd, altair as alt, streamlit as st
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoConfig, AutoModel

st.set_page_config(page_title='Urdu Podcast Emotions', page_icon='🎙️', layout='wide')
HERE = os.path.dirname(os.path.abspath(__file__))
# Google Drive file ID of model_weights.pt (share the file as "Anyone with the link")
WEIGHTS_DRIVE_ID = '1T3PSUeVtNUUy22mSGMumnN7NaLMecdPr'

# ---------------------------------------------------------------- theme (blue / gray / black, light + dark)
THEMES = {
    'Dark':  {'bg': '#0B0F17', 'panel': '#121826', 'border': '#1F2937', 'text': '#E5E7EB', 'muted': '#9CA3AF',
              'accent': '#3B82F6', 'accent2': '#60A5FA', 'grid': '#1F2937'},
    'Light': {'bg': '#F4F6F9', 'panel': '#FFFFFF', 'border': '#D9DEE7', 'text': '#111827', 'muted': '#5B6472',
              'accent': '#1D4ED8', 'accent2': '#2563EB', 'grid': '#E5E7EB'},
}
# 12 emotions: blues for calm/positive, grays for neutral, muted warm tones only where needed to tell classes apart
EMO_COLORS = {'neutral': '#8B95A5', 'happy': '#3B82F6', 'excited': '#60A5FA', 'hopeful': '#93C5FD',
              'sympathetic': '#1E40AF', 'sad': '#4B5D7A', 'fear': '#7C8DB5', 'surprise': '#38BDF8',
              'anger': '#E05D5D', 'contempt': '#B07A5A', 'disgust': '#8F6BB3', 'sarcastic': '#D9A441'}

mode = st.sidebar.radio('Theme', ['Dark', 'Light'], horizontal=True)
T = THEMES[mode]
st.markdown(f"""
<style>
  .stApp {{ background: {T['bg']}; color: {T['text']}; }}
  [data-testid="stSidebar"] {{ background: {T['panel']}; border-right: 1px solid {T['border']}; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  h1, h2, h3, h4, p, label, span, div {{ color: {T['text']}; }}
  .muted {{ color: {T['muted']} !important; font-size: 0.92rem; }}
  .hero {{ padding: 1.4rem 1.6rem; border-radius: 14px; border: 1px solid {T['border']};
           background: linear-gradient(135deg, {T['panel']} 0%, {T['bg']} 100%); margin-bottom: 1rem; }}
  .hero h1 {{ margin: 0; font-size: 1.9rem; letter-spacing: -0.5px; }}
  .hero h1 span {{ color: {T['accent2']}; }}
  .card {{ background: {T['panel']}; border: 1px solid {T['border']}; border-radius: 12px; padding: 1rem 1.2rem; }}
  .kpi-label {{ color: {T['muted']} !important; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-value {{ font-size: 1.6rem; font-weight: 700; color: {T['text']}; }}
  .stButton>button, .stDownloadButton>button {{ background: {T['accent']}; color: #FFFFFF !important; border: 0;
           border-radius: 8px; padding: 0.5rem 1.1rem; font-weight: 600; }}
  .stButton>button:hover, .stDownloadButton>button:hover {{ background: {T['accent2']}; color: #FFFFFF !important; }}
  .stButton>button p, .stDownloadButton>button p {{ color: #FFFFFF !important; }}
  [data-testid="stFileUploaderDropzone"] {{ background: {T['panel']}; border: 1px dashed {T['accent']}; border-radius: 12px; }}
  .stProgress > div > div > div > div {{ background-color: {T['accent']}; }}
  [data-testid="stDataFrame"] {{ border: 1px solid {T['border']}; border-radius: 10px; }}
  .stTabs [data-baseweb="tab"] {{ color: {T['muted']}; }}
  .stTabs [aria-selected="true"] {{ color: {T['accent2']} !important; border-bottom-color: {T['accent2']} !important; }}
</style>""", unsafe_allow_html=True)

def kpi(col, label, value):
    col.markdown(f'<div class="card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)

def style_chart(ch):
    return (ch.configure(background=T['panel'])
              .configure_view(strokeWidth=0)
              .configure_axis(labelColor=T['muted'], titleColor=T['muted'], gridColor=T['grid'], domainColor=T['border'], tickColor=T['border'])
              .configure_legend(labelColor=T['text'], titleColor=T['muted']))

# ---------------------------------------------------------------- model (loaded once, cached)
class FTModel(nn.Module):
    def __init__(self, name, n_classes):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(name))   # weights come from model_weights.pt
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_classes)
    def forward(self, ids, att):
        h = self.encoder(input_ids=ids, attention_mask=att).last_hidden_state
        m = att.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1)))      # masked mean pooling -> linear head

@st.cache_resource(show_spinner='Loading the emotion model (only the first time) ...')
def load_model():
    meta = json.load(open(os.path.join(HERE, 'meta.json'), encoding='utf-8'))
    tok = AutoTokenizer.from_pretrained(meta['encoder'])
    model = FTModel(meta['encoder'], len(meta['classes']))
    # mmap: read the fp16 weights from disk tensor by tensor (no second full copy in RAM -> fits the free tier)
    state = torch.load(os.path.join(HERE, 'model_weights.pt'), map_location='cpu', mmap=True)
    with torch.no_grad():
        for k, t in model.state_dict().items():
            t.copy_(state[k])
    del state
    gc.collect()
    model.eval()
    return meta, tok, model

def predict(texts, meta, tok, model, bar, bs=16):
    loop = re.compile(meta['loop_regex'])                               # same cleaning as in training
    texts = [loop.sub(r'\1 \1', str(t).strip()) for t in texts]
    probs = []
    for i in range(0, len(texts), bs):
        enc = tok([meta['prefix'] + t for t in texts[i:i + bs]], padding=True, truncation=True,
                  max_length=meta['max_len'], return_tensors='pt')
        with torch.no_grad():
            probs.append(torch.softmax(model(enc['input_ids'], enc['attention_mask']), 1).numpy())
        done = min(i + bs, len(texts)); bar.progress(done / len(texts), text=f'Analysing clip {done} of {len(texts)}')
    P = np.vstack(probs)
    adjusted = np.log(P + 1e-9) + np.array(meta['bias'])                # decision rule tuned on validation episodes
    return np.array(meta['classes'])[adjusted.argmax(1)], P.max(1)

# ---------------------------------------------------------------- page
st.markdown(f"""<div class="hero"><h1>Urdu Podcast <span>Emotion Trends</span></h1>
<p class="muted">Upload a transcribed episode. Every clip gets one of 12 emotions, and you see how the emotions change
over the episode in 5-minute steps.</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### About')
    st.markdown('<p class="muted">Model: multilingual-e5-base fine-tuned on the human-labelled clips (12 emotions). '
                'Runs on CPU. Your file is processed in memory and is not stored.</p>', unsafe_allow_html=True)
    st.markdown('### Input format')
    st.markdown('<p class="muted">CSV with the columns <b>start_s</b> (start time of the clip in seconds) and '
                '<b>transcript</b> (Urdu text). <b>human_transcript</b> is accepted instead of transcript.</p>', unsafe_allow_html=True)
    st.markdown('### Emotions')
    st.markdown(' '.join(f'<span style="display:inline-block;margin:2px 4px;padding:2px 8px;border-radius:10px;'
                         f'background:{c};color:#fff;font-size:0.78rem">{e}</span>' for e, c in EMO_COLORS.items()), unsafe_allow_html=True)

WEIGHTS = os.path.join(HERE, 'model_weights.pt')
if not os.path.exists(WEIGHTS):
    import gdown
    with st.spinner('Downloading the model (556 MB, only on the first start) ...'):
        gdown.download(id=WEIGHTS_DRIVE_ID, output=WEIGHTS, quiet=True)
    if not os.path.exists(WEIGHTS) or os.path.getsize(WEIGHTS) < 100_000_000:
        if os.path.exists(WEIGHTS):
            os.remove(WEIGHTS)
        st.error('Could not download model_weights.pt. Check WEIGHTS_DRIVE_ID in app.py and that the Drive file '
                 'is shared as "Anyone with the link".')
        st.stop()

file = st.file_uploader('Episode CSV', type=['csv'], help='Required columns: start_s, transcript')
if file is None:
    st.info('Upload a CSV file to start.'); st.stop()

# ---------------------------------------------------------------- input checks with clear messages
try:
    df = pd.read_csv(file)
except Exception as e:
    st.error(f'The file could not be read as a CSV ({e}). Please upload a comma-separated file.'); st.stop()
df.columns = [c.strip() for c in df.columns]
if 'transcript' not in df.columns and 'human_transcript' in df.columns:
    st.info('No "transcript" column found, so the "human_transcript" column is used.')
    df['transcript'] = df['human_transcript']
missing = [c for c in ['start_s', 'transcript'] if c not in df.columns]
if missing:
    st.error(f'Missing required column(s): **{", ".join(missing)}**. The CSV must contain start_s and transcript. '
             f'Columns found: {", ".join(df.columns) or "none"}.'); st.stop()
if len(df) == 0:
    st.error('The CSV has no rows.'); st.stop()
df['start_s'] = pd.to_numeric(df['start_s'], errors='coerce')
bad = df['start_s'].isna() | (df['start_s'] < 0) | df['transcript'].isna() | (df['transcript'].astype(str).str.strip() == '')
if bad.all():
    st.error('No row has a valid numeric start_s and a non-empty transcript.'); st.stop()
if bad.any():
    st.warning(f'{int(bad.sum())} row(s) with a non-numeric/negative start_s or an empty transcript were skipped.')
df = df[~bad].sort_values('start_s').reset_index(drop=True)

# ---------------------------------------------------------------- prediction
t0 = time.time()
meta, tok, model = load_model()
bar = st.progress(0.0, text='Starting ...')
df['emotion'], df['confidence'] = predict(df['transcript'].tolist(), meta, tok, model, bar)
secs = time.time() - t0
bar.empty()
df['confidence'] = df['confidence'].round(2)
df['minute'] = (df['start_s'] / 60).round(2)
df['bin'] = (df['start_s'] // 300).astype(int)
df['time window'] = df['bin'].map(lambda b: f'{b * 5}-{b * 5 + 5} min')

non_neutral = df[df.emotion != 'neutral'].emotion
c1, c2, c3, c4 = st.columns(4)
kpi(c1, 'Clips analysed', len(df))
kpi(c2, 'Episode length', f'{df.start_s.max() / 60:.0f} min')
kpi(c3, 'Most common non-neutral', non_neutral.value_counts().index[0] if len(non_neutral) else '-')
kpi(c4, 'Processing time', f'{secs:.1f} s')
st.write('')

order = [e for e in EMO_COLORS if e in set(df.emotion)]
color = alt.Scale(domain=order, range=[EMO_COLORS[e] for e in order])
tab1, tab2, tab3, tab4 = st.tabs(['📈 Trend over time', '🕒 Clip timeline', '📊 Distribution', '📄 Predictions table'])

with tab1:
    st.markdown('<p class="muted">Share of each emotion in every 5-minute window of the episode.</p>', unsafe_allow_html=True)
    share = (df.groupby(['bin', 'emotion']).size() / df.groupby('bin').size()).rename('share').reset_index()
    share['minute'] = share['bin'] * 5
    hide_neutral = st.toggle('Hide neutral (to see the other emotions better)', value=False)
    sh = share[share.emotion != 'neutral'] if hide_neutral else share
    ch = alt.Chart(sh).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X('minute:Q', title='minute of the episode (start of the 5-min window)'),
        y=alt.Y('share:Q', title='share of clips', axis=alt.Axis(format='%')),
        color=alt.Color('emotion:N', scale=color, legend=alt.Legend(title='emotion')),
        tooltip=['minute', 'emotion', alt.Tooltip('share:Q', format='.0%')]).properties(height=380)
    st.altair_chart(style_chart(ch), use_container_width=True)

with tab2:
    st.markdown('<p class="muted">Every dot is one clip, placed at its start time. Hover for the text.</p>', unsafe_allow_html=True)
    tl = df.assign(text=df.transcript.astype(str).str.slice(0, 90))
    ch = alt.Chart(tl).mark_circle(size=70, opacity=0.9).encode(
        x=alt.X('minute:Q', title='minute'),
        y=alt.Y('emotion:N', sort=order, title=None),
        color=alt.Color('emotion:N', scale=color, legend=None),
        tooltip=['minute', 'emotion', 'confidence', 'text']).properties(height=380)
    st.altair_chart(style_chart(ch), use_container_width=True)

with tab3:
    dist = df.emotion.value_counts().rename_axis('emotion').reset_index(name='clips')
    dist['share'] = dist.clips / dist.clips.sum()
    ch = alt.Chart(dist).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('clips:Q', title='number of clips'), y=alt.Y('emotion:N', sort='-x', title=None),
        color=alt.Color('emotion:N', scale=color, legend=None),
        tooltip=['emotion', 'clips', alt.Tooltip('share:Q', format='.0%')]).properties(height=380)
    st.altair_chart(style_chart(ch), use_container_width=True)

with tab4:
    out = df[['start_s', 'minute', 'time window', 'emotion', 'confidence', 'transcript']]
    st.dataframe(out, use_container_width=True, height=420)
    st.download_button('⬇ Download predictions (CSV)', out.to_csv(index=False).encode('utf-8-sig'),
                       file_name='emotion_predictions.csv', mime='text/csv')

st.markdown(f'<p class="muted" style="margin-top:1.5rem">{len(df)} clips processed on CPU in {secs:.1f} s. '
            'Predictions come from text only; emotions carried only by the voice (e.g. sarcasm) are harder to detect.</p>',
            unsafe_allow_html=True)
