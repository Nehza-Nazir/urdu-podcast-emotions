# Urdu Podcast Emotion Analyzer

Streamlit app for the Deep Learning course project *Emotion, Genre, and Time Trends in Urdu Podcasts*.

Upload one podcast episode as a CSV file (columns: `start_s` and `transcript` or `human_transcript`).
The app predicts one of 12 emotions for every clip with a fine-tuned **multilingual-e5-base** model
(validation-tuned decision rule) and shows:

- summary cards and the dominant emotion
- emotion share per 5-minute bin (trend over time)
- clip timeline and emotion distribution
- a downloadable table of predictions

Dark (blue / gray / black) and light themes are available in the sidebar.

The model weights (`model_weights.pt`, 556 MB) are downloaded from Google Drive on the first start.
This repository contains only code and model metadata, no dataset.

**Authors:** Nehza (F23-0822), Khadija (F23-0829)
