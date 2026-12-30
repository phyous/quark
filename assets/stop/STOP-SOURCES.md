# Sources for the spoken “stop” detector

You may use, modify and share Quark's [keyword model](stop.onnx) and
[decision rule](stop.json). Keep this file and [the attribution table](STOP-SOURCES.csv)
with them, credit the original contributors and identify any changes you make.

The network scores short sound windows. During training, speech clips were
mixed with background sounds and filtered to simulate rooms. A separate
calibration step fitted a rule for deciding when a score counts as “stop”.
The table distinguishes these two uses. It packages no source audio.

The detector can miss commands and react to other sounds. Never rely on
it as an emergency stop.

## Training and calibration sources

| Source and credit | Use | Source terms |
| --- | --- | --- |
| Speech Commands v2, Pete Warden, Google and thousands of volunteers | 2,549 “stop” clips, 50,000 other words and six background noises for training. The rule used 152 validation speakers. | CC BY 4.0 |
| Multilingual Spoken Words Corpus, Mark Mazumder and others at MLCommons, from Mozilla Common Voice (CC0) | 1,918 English “stop” clips and 24,687 other words | CC BY 4.0 |
| LibriSpeech, Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, from LibriVox | About 25 hours from train-clean-100 and dev-clean, excluding sentences containing “stop” | CC BY 4.0 |
| FedFlix, US government agencies listed in the CSV | 62 films provided 13.6 hours of television noise. The rule used 22 other films. | Marked public domain by the archive |
| MUSAN, 50 artist credits in the CSV | 327 background tracks totaling 20.5 hours | Public domain or attribution, as listed for each track |
| RIRS_NOISES, Freesound contributors via MUSAN | 843 point-source noises | Public domain |
| RIRS_NOISES, Tom Ko, Vijayaditya Peddinti, Daniel Povey, Michael Seltzer and Sanjeev Khudanpur | 3,000 simulated small and medium rooms for training, 10 more for calibration | Apache 2.0 |
| Freesound, HistoriCode97 and Magnesus | Servo sounds 532695 and 729437 | CC0 1.0 |
| Freesound, plingativator and RunnerPack | Servo sounds 188917 and 87038 | CC BY 4.0 |
| Piper en_US bryce, Bryce Beattie | Eight minutes of synthetic robot speech | Public domain per the [voice card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/bryce/medium/MODEL_CARD) |
| Kokoro-82M, hexgrad | Two hours of synthetic household dialogue in six voices for calibration only | Apache 2.0 model |

## Reading the attribution table

The [428 entries](STOP-SOURCES.csv) group some recordings by corpus and
list each film, servo recording and background track separately. They come
from the training input lists, archive metadata and license records.
The table preserves the original MUSAN track IDs and source links. Some
archive entries give only an artist and a track ID, or say “Attribution
License” without a version. Check the original terms before reusing any
source recordings.

The final training run excluded recordings marked noncommercial, no
derivatives or share-alike, tracks with unknown permissions, measured rooms
with unclear terms and films with uncertain public-domain status. Earlier
experimental weights and evaluation-only recordings are excluded.

License references include [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
[CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/),
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/),
[Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/)
and [Apache 2.0](../../hardware/cad/upstream/LICENSE).

## Released files

| File | SHA-256 |
| --- | --- |
| `stop.onnx` | `bdaf3a551d2d9284c4a2c400cad084d7debea2f128a7b17c1189f0a363c1fb1f` |
| `stop.json` | `5f911800261b4157459c5aee94b1974184284549ab6f04636422f7d352758e18` |
