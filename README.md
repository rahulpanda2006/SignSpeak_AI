# SignSpeak AI — Indian Sign Language Translator

A webcam-based ISL gesture recognition prototype. It extracts MediaPipe hand landmarks, trains an MLP classifier, displays predictions, builds text, and speaks it using offline text-to-speech where supported.

## Requirements
- Python 3.10 or 3.11 (recommended)
- Laptop webcam
- macOS / Windows / Linux
- Internet only for installing packages (not needed during inference)

## Setup

### macOS / Linux
```bash
cd SignSpeak_AI_ISL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell
```powershell
cd SignSpeak_AI_ISL
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, use Python 3.11 in a fresh virtual environment. On macOS, allow Terminal/Python camera access in System Settings > Privacy & Security > Camera.

## Collect your own ISL training data

Run:
```bash
python collect_data.py
```
Enter a label such as `A`, `B`, `HELLO`, `THANK YOU`, `HELP`, `YES`, `NO`, `SPACE`, or `DELETE`.
Show the sign clearly and press SPACE to save a frame. Press Q to finish that label. Run the collector again for each label.

Recommended:
- Collect 50–100 or more samples per class.
- Vary distance, lighting, hand position, and background.
- Include different recording sessions.
- For two-handed signs, keep both hands visible.
- Keep labels consistent and use the same sign variant.
- Add a `NO_SIGN` class with empty/background frames only if you modify the collector to save no-hand samples; the supplied collector intentionally skips frames without detected hands.

Start with a small set such as A, B, C, HELLO, THANK YOU, HELP, YES, NO, SPACE, DELETE. Then expand to all alphabet classes. For words, collect examples from reliable ISL references and, ideally, consult fluent ISL users.

## Train
```bash
python train_model.py
```
The script prints a stratified hold-out report and saves `models/isl_model.joblib`.

## Run the live translator
```bash
python app.py
```
Hold a sign steadily until it is added to the sentence.
- SPACE: speak the current sentence
- C: clear
- B: delete the last character
- Q: quit

## Dataset references
- ISL alphabet image dataset (12,700 images / 26 alphabet classes): https://github.com/ayesha-hannure/Indian-Sign-Language-dataset
- FDMSE-ISL research dataset: 40,033 videos covering 2,002 signs; access is available for research by request: https://cs.rkmvu.ac.in/~isl/
- INCLUDE dataset: 38,640 videos / 263 word classes; research dataset access may be restricted/request-based.

The included pipeline trains from webcam-collected landmarks in `dataset/landmarks.csv`. It does not automatically import image datasets; those need a separate preprocessing pipeline.

## Important limitations
- This is a static-pose prototype. It does not translate unrestricted continuous ISL sentences.
- Some signs involve motion, facial expression, body posture, or two hands. A single-frame landmark classifier cannot fully represent them.
- Static alphabet datasets may not capture dynamic letters (for example, signs whose meaning depends on movement). Add temporal video/sequence modelling for those.
- A model's printed test score is not proof of real-world accuracy. Test with unseen signers and recording sessions.
- Use an ISL dictionary / fluent signer to validate every class label and sign variant.

## Suggested upgrades
1. Temporal recognition using landmark sequences and LSTM/GRU/Transformer.
2. Face/body pose features for non-manual ISL components.
3. Confidence threshold calibration and an explicit unknown-sign class.
4. Separate train/validation/test splits by signer.
5. GUI polish using PySide6 or Tkinter.
