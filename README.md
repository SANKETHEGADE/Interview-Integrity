# IntegrityOS — Automated Proctoring System 🛡️

An AI-powered interview proctoring platform that detects plagiarism, scripted answers, and AI-generated content in real time — with live gaze tracking via computer vision and a forensic video audit mode. Powered by **Google Gemini Engine V2.0**.

---

## Screenshots

### Upload Lab — Forensic Audit Mode
> Upload a recorded interview video for cross-spectral transcription and behavioral mapping

![Upload Lab](screenshots/SDC_01.jpeg)

---

### Live Feed — Real-time Proctoring
> Initialize the camera vision system to begin live gaze tracking and speech transcription

![Live Feed](screenshots/SDC_02.jpeg)

---

### Live Feed — Analysis Results
> 88% Plagiarism Score · 85% AI Output Score · High Risk Sequence detected · Full Audit Summary

![Analysis Results](screenshots/SDC_03.jpeg)

---

### Flagged Sequences & Referenced Sources
> Suspicious phrases highlighted with matched sources from GeeksForGeeks, TutorialsPoint, W3Schools

![Flagged Sequences](screenshots/SDC_04.jpeg)

---

## Overview

IntegrityOS solves a real problem in remote hiring: you can't tell if a candidate's answer is genuinely their own or copied from an answer bank, read off screen, or AI-generated. This system monitors the entire interview session — live or recorded — and produces a forensic integrity report combining speech analysis, plagiarism detection, AI content detection, and gaze behaviour.

---

## Two Modes

### 🎥 Live Feed
Real-time proctoring during an active interview session:
- Activates camera for gaze tracking (left / right / up / down detection)
- Transcribes speech live using the Web Speech API
- Logs each spoken segment with timestamps in the Event Logs panel
- Analyses the transcript against plagiarism databases and AI pattern detectors
- Produces a live integrity report as the session progresses

### 📁 Upload Lab
Post-session forensic audit on a recorded interview video:
- Upload any interview video file (up to 20MB, AES-256 session encryption)
- Performs cross-spectral transcription — extracts and maps all voice segments
- Requires at least 20 voice segments for a full cross-referenced integrity report
- Produces the same plagiarism + AI output scores as the live mode

---

## What the Analysis Returns

| Output | Description |
|---|---|
| **Plagiarism Score** | 0–100% likelihood the answer matches known sources |
| **AI Output Score** | 0–100% probability the answer was AI-generated |
| **Risk Level** | Low / Moderate / High Risk Sequence badge |
| **Flagged Sequences** | Exact phrases from the transcript that matched online sources |
| **Referenced Sources** | URLs of matched content (e.g. GeeksForGeeks, TutorialsPoint) |
| **Audit Summary** | Gemini AI's detailed written explanation of all findings including gaze behaviour |
| **Event Logs** | Timestamped live transcript with sequence count |

---

## Tech Stack

- **React 19 + TypeScript** — frontend
- **TensorFlow.js** (`@tensorflow-models/face-landmarks-detection`) — real-time face mesh & gaze tracking
- **Google Gemini AI** (`@google/genai`, Gemini Engine V2.0) — plagiarism, AI detection & audit summary
- **Web Speech API** — live speech-to-text transcription
- **Vite** — build tool
- **Tailwind CSS** — styling
- **Framer Motion** — animations
- **AES-256** — session encryption for uploaded media

---

## How to Run Locally

**Prerequisites:** Node.js, a Gemini API key (free at [aistudio.google.com](https://aistudio.google.com))

```bash
# 1. Clone the repo
git clone https://github.com/SANKETHEGADE/Interview-Integrity.git
cd Interview-Integrity

# 2. Install dependencies
npm install

# 3. Set up your Gemini API key
cp .env.example .env.local
# Edit .env.local and add:
# GEMINI_API_KEY="your_key_here"

# 4. Run the app
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## How to Use

### Live Feed Mode
1. Click **Live Feed** in the top nav
2. Allow **camera and microphone** permissions
3. Click **Initialize Vision** to start gaze tracking
4. Start speaking — transcription appears live in the Event Logs
5. Once enough segments are mapped, the system analyses and shows scores

### Upload Lab Mode
1. Click **Upload Lab** in the top nav
2. Click **Load Media Source** and select a recorded interview video (max 20MB)
3. The system transcribes and analyses the video automatically
4. Results appear on the right panel with scores, flagged phrases, and sources

---

## Project Structure

```
src/
├── App.tsx         # All core logic — gaze tracking, speech, analysis, UI
├── main.tsx        # React entry point
├── index.css       # Global styles
└── lib/
    └── utils.ts    # Utility helpers
screenshots/
├── SDC_01.jpeg     # Upload Lab view
├── SDC_02.jpeg     # Live Feed — camera initialisation
├── SDC_03.jpeg     # Live Feed — analysis results
└── SDC_04.jpeg     # Flagged sequences & sources
```

---

## Why This Matters

Remote hiring is now standard, but integrity verification hasn't kept up. IntegrityOS combines three independent signals — NLP plagiarism detection, AI content probability, and real-time eye tracking — into a single forensic report, giving interviewers objective data rather than gut feel.
