# GENESIS — an experimental cognitive architecture that learns from (almost) nothing

GENESIS is a research prototype with a chat interface, **not a general-purpose assistant**. It uses no
external language service. Its experimental chat modes ship small models trained in this repository;
the separate [in-house completion model](#in-house-language-model-built-here-nothing-pretrained) is
trained on locally approved data and activated by the administrator. The default cognitive agent starts
with a few innate computational primitives: integer `+ − × mod`, equality/conditional selection, and the
constants 0–3. From there it builds its own model of small worlds whose rules are sampled from a seed and
hidden from it. It works by observing, predicting, choosing informative experiments, and remembering what it
learned along with the evidence for it. A designer-provided bilingual grammar and symbolic inference mechanism
also let it acquire simple facts from teaching; these external assertions are never labelled as verified observations.

- [Train and try the experimental contrastive reader](docs/science/LECTURE-CONTRASTIVE.md):
  two questions about the same passages, measured without activating a chat model.
- [Teach the native instruction GPT with local JSONL examples](docs/science/INSTRUCTION-GI03.md):
  `genesis adapt` trains a separate candidate; `genesis write` tries it without replacing the chat model.
- [Try the experimental French cause reader](docs/science/LECTURE-GI05.md):
  `genesis extract-cause` proposes an exact source span or abstains.
- Architecture, scientific rationale, interfaces, memory model, curriculum, roadmap and risks:
  [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Measured results on held-out seeds: [`docs/RESULTS.md`](docs/RESULTS.md)
- Scores on public benchmarks (OEIS, ARC-AGI-1, bAbI), harder planning and French language modelling: [`docs/EVALUATION.md`](docs/EVALUATION.md)
- Modules, versions and their latest scores: `python -m genesis family`, described in [`docs/MODULES.md`](docs/MODULES.md)
- Every improvement step, why it was made, how to use it and its measures: [`CHANGELOG.md`](CHANGELOG.md)
- Use it anywhere (server API, small devices, chatbots, hardware detection): [`docs/INTEGRATION.md`](docs/INTEGRATION.md)
- [Shared-model experiment: weights, frozen transfer test and promotion decision](docs/science/common-01/transfer.md).
  To reproduce: [training data and commands](docs/science/common-01/data.md), [memory measurements](docs/science/common-01/memory.md).
- [Twenty-example diagnostic: a field-order error fixed, but no generalization gain](docs/science/diagnostic-20/transfert.md).
- [Paired paraphrases: which gains survive a change in wording and field order?](docs/science/paraphrase-01/transfert.md)

## Install in one command

Linux, macOS or WSL (needs Python ≥ 3.10 with `venv`):

```bash
curl -fsSL https://github.com/ivan-14-dev/genesis/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://github.com/ivan-14-dev/genesis/releases/latest/download/install.ps1 | iex
```

The installer puts the latest release in its own virtual environment (`~/.genesis/venv`), adds a `genesis`
command, runs `genesis init` and opens the web interface. **`genesis init` generates everything on your
machine**: the Ed25519 admin key (`~/.genesis/admin.key`, 0600), an empty memory (`~/.genesis/memory.db`) where
that key is pinned, a signed policy that requires authentication, and the web credentials, a user `admin` with a
random password (~99 bits), printed once and saved in `~/.genesis/credentials.txt` (0600). The web interface
asks for them from its very first opening; only the password's SHA-256 is stored in the memory. Running
`genesis init` again changes nothing; `genesis init --reset-password` signs a new policy with a new password.

```bash
genesis start --open                              # serve ~/.genesis on http://127.0.0.1:8766 and open it
genesis init --reset-password                     # lost the password: rotate it (needs the admin key)
curl -fsSL .../install.sh | sh -s -- --version 0.4.0 --port 9000 --no-start   # installer options
```

Installer options (`--version`, `--home`, `--port`, `--bin-dir`, `--source WHEEL|DIR|URL`, `--no-start`, or the
`GENESIS_VERSION` / `GENESIS_HOME` / `GENESIS_PORT` / `GENESIS_SOURCE` / `GENESIS_NO_START` environment variables
for `install.ps1`) are documented at the top of each script. Uninstall: delete `~/.genesis` and the `genesis`
link in `~/.local/bin` (Windows: `%USERPROFILE%\.genesis` and its `bin` entry in the user PATH).

Publishing a release (maintainers): bump `version` in `pyproject.toml`, then attach the wheel and both scripts,
which the one-line commands above download from the latest release:

```bash
python -m pip wheel --no-deps -w dist .
sh install.sh --source dist/*.whl --home /tmp/g --bin-dir /tmp/g/bin --no-start   # smoke test, outside ~/.genesis
gh release create v0.4.0 dist/*.whl install.sh install.ps1 --title "GENESIS v0.4.0" --generate-notes
```

## Quickstart

### Offline removable directory (Linux)

Build a fresh kit from a wheel made from this checkout. Only distribute the
**uninitialized** kit, never a kit containing `state/` (private signing key,
credentials and conversations). On the build machine:

```bash
python3 -m pip wheel --no-deps -w dist .
python3 -m tools.build_portable --wheel dist/genesis_cognitive-0.4.0-py3-none-any.whl --out runs/genesis-kit
```

Copy the entire directory to a **trusted, private POSIX filesystem** (e.g.
ext4 on an encrypted USB drive). Use a Linux machine with Python ≥3.10 and
SQLite; no `pip`, install, model download or external service is needed there.
This is a movable application, not a bootable operating system.

```bash
cd /path/to/genesis-kit
python3 -IS launch.py init
python3 -IS launch.py start              # local web chat and authenticated HTTP API
python3 -IS launch.py pilot notes --instruction 'Liste Écho puis Miroir.' --text 'Miroir : sable gris. Écho : lune pâle.'
```

Stop the server before ejecting the volume. Memory, credentials and temporary
kernel builds stay under `state/` beside the application. Browser preferences
and sessions still belong to the browser on the host. The one-shot `pilot`
command also works as `genesis pilot` after a normal installation; it uses the
same pinned engines as the chat, in independent empty memory, not a server
identity or a private transcript. The **unpromoted research model** remains
available separately in this checkout, not in the portable kit:
`python -m genesis write --model docs/science/common-01/reasoned --instruction 'Donne le motif.' --text 'Motif : arc'`.

### From the source tree

Requires Python ≥ 3.10. Runtime dependencies: none (stdlib + SQLite). pytest is needed for the tests.

Optional Rust kernels (`native/`, module `genesis._rs`) speed up rule evaluation. In a checkout, build them with
`python native/build.py` (needs [Rust](https://rustup.rs)); `pip install .` builds them when cargo is present and
skips them otherwise. Every kernel has a pure-Python reference that it is self-tested against before use, so
results are the same either way; `GENESIS_EXPR_BACKEND=python` forces the reference.

```bash
python -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python -m genesis demo                    # one agent develops through stages 0–7 (~50 s)
.venv/bin/python -m genesis inspect --db runs/demo.db --status refuted
.venv/bin/python -m genesis inspect --db runs/demo.db --explain 12   # why is belief #12 held?
.venv/bin/python -m genesis dashboard --db runs/demo.db             # read-only monitor: http://127.0.0.1:8765
.venv/bin/python -m genesis chat --db runs/demo.db                  # ChatGPT-style entry point: http://127.0.0.1:8766
.venv/bin/python -m genesis chat --db runs/demo.db --terminal       # same, in the terminal
.venv/bin/python -m genesis improve --db runs/demo.db               # stage 7: propose + evaluate, never deploys
.venv/bin/python -m genesis approve --db runs/demo.db --version 2 --by <name>   # human-only deployment
.venv/bin/python -m genesis rollback --db runs/demo.db
.venv/bin/python -m genesis benchmark --seeds 100-109                 # full suite (~15 min, CPU)
.venv/bin/python -m genesis vision --seeds 100-109                    # phase 5: rules from pixels (~10 min)
.venv/bin/python -m genesis grounded --seed 100 --db runs/objects.db # new file only; object-concept experiment
.venv/bin/python -m genesis eval fetch && .venv/bin/python -m genesis eval run --out results/eval.json  # public tests
.venv/bin/python -m pytest -q
```

Administration (all signed with an Ed25519 admin key generated locally; see [Governance](#governance-the-admin-sets-the-rules)):

```bash
G=".venv/bin/python -m genesis"
$G admin keygen                                   # ~/.genesis/admin.key (0600) + admin.pub
$G admin pin --db runs/demo.db                    # pin the admin public key in this memory
$G admin policy-template > policy.json            # edit roles, domains, limits, blocked terms, users
$G admin token --name alice --role user           # token for alice + the hash to paste into policy.json
$G admin policy-install --db runs/demo.db --file policy.json
$G corpus add --db runs/demo.db notes/*.txt       # documents the language model may learn from (pending)
$G corpus list --db runs/demo.db
$G corpus approve --db runs/demo.db --by ivan 1 2 3
$G lm train --db runs/demo.db --kind ngram        # or --kind gpt --dim 64 --n-layers 2 --steps 300
$G lm approve 1 --db runs/demo.db --by ivan       # signed activation (must beat the unigram baseline)
$G lm eval 1 --db runs/demo.db                    # final, audited measurement on the sealed test split
$G audit seal --db runs/demo.db && $G audit verify --db runs/demo.db --pub ~/.genesis/admin.pub
$G chat --db runs/demo.db --admin-pub ~/.genesis/admin.pub   # refuses to start under another admin key
```

## Chat entry point

Run `python -m genesis chat` and open **http://127.0.0.1:8766/** (or `genesis start --open` for an
initialized installation). The sidebar lets you start a chat, search your conversation titles, or reopen a recent
thread. On desktop it folds into an icon rail; on mobile it opens as a drawer. Open **Settings** at its foot:
**General** offers system, light and dark themes and a progressive-replies switch. These preferences stay in
this browser, not in the agent’s memory. **Account & memory** shows the current identity, role, learning stage
and counters, and lets signed-in users sign out. The message editor sits under the greeting in a new chat,
then stays beneath the thread. Its **+** button opens examples and the source-text fields supported by
the selected engine; closing the panel does not discard the source. The engine picker and send arrow
share the editor's bottom row. The Genesis mark orbits and pulses beside the pending reply; when the
reply arrives, only the letter fades in and out as the browser reveals the formatted text
progressively. **Show full reply** skips the animation. History and reduced-motion mode display the
whole answer immediately. **How this answer was obtained** shows the evidence the engine actually returned
(such as predictions checked, cited facts or source spans), not a simulated inner monologue.
Press Enter to send, Shift+Enter for a newline.

To run the optional browser regression locally, start `geckodriver --port 4444` and run
`GENESIS_TEST_WEBDRIVER_PORT=4444 python -m pytest -q tests/test_chat.py -k browser` from another terminal.

The web composer offers **Conversation** (the usual symbolic chat) and four experimental local engines.
Choose an engine, or load its editable French example to get started. The interface is bilingual;
the pilot models were evaluated on French inputs.

| Mode / API value | What it does |
|---|---|
| Draft / `write` | GI-04R drafts from an instruction and optional document. If it rephrases the instruction it says so. Code is displayed, never run. |
| Cause / `cause` | GI-05 proposes a passage and its character offsets `[start:end)` within the original document, or abstains. An optional `event` must be a word in the question. |
| Reason / `reason` | R-02 + GC-01/02 follow short chains of French facts, cite them and handle `et si`, `corrige`, and `oublie`. Working scenes are private to a thread, held in memory (32 most recently used), and lost on server restart. The transcript persists. |
| Structured notes / `notes` | GI-02 reads a short structured note and drafts from selected spans; if it cannot isolate a passage, it says so. |

`POST /api/conversations/<id>/messages` accepts `{"mode":"notes","text":"Liste Écho puis Miroir.","document":"Miroir : sable gris. Écho : lune pâle."}`.
Omit `mode` to use the unchanged conversation API; `document` is required for `cause` and `notes`.
Pilot replies carry `meta.mode`, `status`, and `verified:false`; their inputs and outputs are transcripts, not
training data or validated knowledge. Models load on first use from bundled, digest-checked files, with no network
download. The signed registry for `complete: …` is separate and unchanged. Pilots require **both** `lm.generate`
and `lm.pilot`, with the `lm` domain enabled. Existing signed roles granting only `lm.generate` can opt in by
adding `lm.pilot` and installing the updated signed policy. No weight selection or training is exposed over HTTP.

`python -m genesis chat` serves a ChatGPT-style page: a sidebar with persistent conversation history, message
bubbles, suggestions, FR/EN. **No external language model is behind it.** GENESIS is born with an **innate
bilingual faculty** (`language.py`): a hand-written French/English lexicon (~350 word forms, ~30 concepts) about
its own interface and cognition, plus grammatical cues: elisions and contractions, interrogatives, verb inversion,
negation, light stemming and one-typo tolerance. It is declared at birth in `meta.innate_language` (versioned
digest; upgrades are logged in `innate_language_history`, never silent), and audited to contain **no world
knowledge** (no digits, no rule vocabulary such as "plus", "double", "fibonacci", no environment terms). You can talk
naturally ("Qu'as-tu appris jusqu'ici ?", "How far along is your development?", "c'est quoi une règle ?",
"n'explore pas"). Questions about anything else are parsed and answered honestly ("I understand you are asking about
« capital », « France », but I know nothing about it"). On 38 held-out sentences written after the parser was frozen:
38/38 intents correct, language detection 100%, 0 out-of-scope questions answered as if known (`docs/RESULTS.md`).
What the faculty maps sentences to:

- a sequence of ≥ 4 integers (`3, 7, 11, 15, 19`) is fed term by term through the real cognitive cycle
  (`Genesis.live`): the agent predicts each term *before* reading it, then reports the rule it found (validated,
  candidate or unpredictable), its confidence, its next terms and its prediction trace;
- `continue 23 27` / a few numbers alone add evidence to the last sequence; `predict 5` rolls it out;
- `explain 12` / `why` cites the episodes supporting a belief; `#12` links in replies do the same;
- `what do you know?`, `stage`, `limitations`, `questions`, `explore 100` (autonomous experimentation in a new
  sandboxed hidden world) answer from long-term memory only.

**Words outside the innate faculty are learned, not guessed** (`lexicon.py`): slang, jargon, invented words. GENESIS first says it doesn't understand and asks
which command was meant. It then associates the sentence's words with that command (cross-situational learning,
naive-Bayes combination). The next time, it *proposes* the interpretation ("do you mean `stage`?"). It acts on
its own only once the word→command mappings have been validated by ≥ 2 confirmed predictions, says so, and
accepts `no` as a correction. Repeated errors refute a mapping. Each learned word is a knowledge item
(`kind="lexical"`, provenance `user-taught`) backed by episodes, so `explain` and `vocabulary` show why it is held.
These learned word mappings alone add no new facts. The semantic teaching channel below acquires relations
separately. Ordinary commands still handle one request per message. Numbers typed by the user are
stored as episodes with provenance `user-provided`, kept distinct from the agent's own observations.

`complète : …` / `complete: …` (explicit prefix only) continues a text with the in-house language model, if the
admin approved one. The reply is labelled *unverified, not knowledge*, filtered (personal data, blocked terms),
bounded by the policy (`max_generate_tokens`, time budget) and never stored as a belief.

The server binds to localhost and holds the memory DB for its lifetime (don't run `demo`/`approve` on the same DB
at the same time). Defences, in order: Host allowlist on the bound port (defeats DNS rebinding; add names with
`--allow-host`), same-origin JSON POSTs only (Origin / `Sec-Fetch-Site`), validated `Content-Length` ≤ 16 KB,
socket timeouts, bearer-token identity from the signed policy (`/?token=…` is moved into an HttpOnly SameSite=Strict
cookie), per-identity rate limit, per-message time budget, conversations visible only to their owner, a strict
hash-pinned Content-Security-Policy, and opaque 500 errors (details only in the server log). If the stored policy
no longer verifies, the server answers 503 instead of guessing.

### Teach facts, then ask a new question

The semantic memory (`semantic.py`) starts empty. In the chat, send:

```text
Nala est un chat; Les chats sont des animaux
Nala est-elle un animal ?
pourquoi ?
Milo est un chat
Milo est-il un animal ?
que sais-tu de Nala ?
```

GENESIS derives membership using the taught relations and cites the premise IDs. Neither the names nor their
categories are supplied at birth. English equivalents work: `Nala is a cat; All cats are animals`, `Is Nala an
animal?`, `why?`, `what do you know about Nala?`. The logic of inheritance is innate, **not learned**; this is
symbolic acquisition and reuse of teachings, not unsupervised language learning or human-level understanding.

- Teach several simple assertions separated by periods or semicolons. Negation belongs to each assertion:
  `Nala est un chat; Milo n'est pas un chat`. Mixed unsupported clauses are rejected without partial teaching.
- `Elle est un animal ?` / `Is she an animal?` uses the last unambiguous semantic subject in that conversation,
  even after restart. Multiple subjects require an explicit name.
- `Nala est dans Paris` / `Nala is in Paris` stores a spatial relation; no unprovided spatial rules are inferred.
- `Nala n'est pas un chat` preserves a conflict instead of silently replacing the old assertion. A conflicted
  premise cannot support downstream conclusions.
- `correction : Nala n'est pas un chat` explicitly refutes the opposite teaching. `retire le fait 3` /
  `retract fact 3` retracts a teaching or inclusion rule by its ID. Neither deletes history or episodes.
- Inferences are recomputed from current premises; old answers remain in the transcript with their proofs.
  Correcting a premise does not leave an obsolete conclusion active.

Each teaching records source, timestamp, conversation, supporting/contradicting episodes and the prior model's
agreement or disagreement. It remains **unverified** regardless of repetition. Questions record conditional
inference episodes, not new observations. Unknown is distinct from false; conflicting evidence is reported.
The existing knowledge view, `explain N`, CLI inspection and dashboard expose these records.

**Bounds:** 512 distinct assertion/polarity pairs per memory; no eviction of original experiences. Labels are
single words (hyphens allowed), case/accent-folded, with simple `-s` / French `-aux` plural normalization.
There is no automatic translation of concepts, irregular morphology, arbitrary predicates, quantifier scope,
negative universal rules or SMS interpretation. Ask questions separately from teachings.

Reproduce the transfer/retention experiment (invented labels; no target conclusions taught):

```bash
.venv/bin/python -c 'from genesis.experiments import run_semantic_learning; print(run_semantic_learning(100))'
```

## Governance: the admin sets the rules

GENESIS learns in any domain it is given, **but only under rules its administrator defines** (`governance.py`):

- **Admin key.** `admin keygen` creates an Ed25519 key pair (RFC 8032, implemented in `crypto.py`, stdlib only);
  `admin pin` stores the public key in the memory. Every admin decision (policy, corpus approval, model
  activation, version deployment, audit seal) is a statement signed with it and bound to that memory's random
  id, so it cannot be forged by editing the database or replayed on another memory.
- **Policy** (`admin policy-template` → edit → `admin policy-install`): roles (`admin`, `teacher`, `user`,
  `auditor` by default, or your own) granting actions such as `semantic.teach`, `sequence.learn`,
  `objects.*`, `lm.generate`, `corpus.submit`; domains the admin can switch off (`semantic`, `objects`, `world`,
  `lm`, ...); limits (message size, sequence length, exploration budget, seconds per message, generated tokens,
  requests per minute) that can be lowered but never raised above frozen ceilings; blocked terms; users with
  hashed bearer tokens; whether authentication is required. Unknown keys are rejected, unknown actions denied by
  default, and the serial must increase (no rollback to an older policy).
- **Enforcement** happens inside the engine before any write: a refused request is answered ("I can't do that
  (`semantic.teach`): your role does not allow it; nothing was learned or changed"), and a message containing a
  blocked term is not even stored in the transcript.
- **Audit chain.** Every write and every refusal is appended to `audit_log`, each entry hashing the previous one.
  `audit verify` detects edits, deletions and (with `audit seal`) truncation; it also re-checks corpus documents,
  model weights and the policy signature. The DB file and checkpoints are created with mode 0600.
- Without an installed policy, the built-in default applies (local user with the `teacher` role, no auth), which
  preserves the original single-user behaviour. `genesis init` (see [Install](#install-in-one-command)) does
  the key generation, pinning and policy installation in one step, with a generated `admin` password; the
  web page then shows a sign-in form (`POST /api/login`, at most 10 attempts per minute and per address, every
  attempt audited as `auth.login`, the password never logged). The password is that user's bearer token, kept
  in an `HttpOnly`, `SameSite=Strict` cookie; it can only be changed by signing a new policy
  (`genesis init --reset-password`), never from the browser, which holds no admin key.

## In-house language model (built here, nothing pretrained)

The GPT-like part is written from scratch in this repository, with no external model, tokenizer, weights or
dataset, and no dependency beyond the standard library:

- `lm/bpe.py`: byte-level BPE tokenizer whose merges are learned from the approved documents;
- `lm/ngram.py`: n-gram language model with interpolated Kneser–Ney smoothing (+ unigram baseline);
- `nn/`: tensors with reverse-mode autograd, AdamW, a decoder-only Transformer (`TinyGPT`: learned positions,
  causal self-attention, LayerNorm, GELU MLP, tied input/output embeddings), deterministic training loops, a
  pickle-free weight format, and C kernels (`nn/_kernels.c`: tiled AVX-512/AVX matmul split over up to 4 threads,
  attention, layer norm, GELU, cross-entropy, AdamW) compiled locally on first use, self-tested against a
  pure-Python fallback, bit-for-bit deterministic whatever the SIMD level or thread count
  (`GENESIS_NN_THREADS`);
- `corpus.py`: what the model may learn from. Submitted documents are normalised, scrubbed of personal data
  (e-mails, phone numbers, IBANs, Luhn-valid card numbers, IP addresses), deduplicated, split train/valid/test
  by hash, and **used only once the admin has signed their exact SHA-256**; the test split is read only for final
  evaluation, and each read is audited;
- `lm/registry.py`: training records full provenance (document hashes, tokenizer digest, code and kernel digests,
  seed, `pretrained: null`) and reports validation perplexity and bits per byte next to a unigram baseline. A model
  becomes active only by admin signature, and only if it beats that baseline (unless `--force`). The weights are
  re-hashed and the signature re-checked every time the model is loaded.

Scale is deliberately modest (2 CPUs, no GPU): an n-gram model trains in well under a second on thousands of
sentences; an ~80 k-parameter TinyGPT training step (4 windows × 64 tokens) takes ~13 ms with the C kernels
versus ~1.6 s in pure Python. On the synthetic test corpus
(subject–verb–object sentences), the 3-gram model reaches a validation perplexity of ≈2.6 versus ≈19 for the
unigram baseline. This is a small text predictor, not a general assistant: its output is shown as unverified text
and never enters the agent's knowledge, whose beliefs still come only from evidence.

## What the demo shows (seed 0)

### A separate grounded object experiment

`python -m genesis grounded --seed 100 --db runs/objects.db` starts with **no learned object concepts**.
It experiments on simulated specimens with five opaque sensor channels and two opaque actions. Hidden laws are
sampled by the simulator; the learner receives only sensor readings and action outcomes through the sandbox.

The learner discovers which sensor subsets suffice to predict each action and groups objects by those learned
projections. Predictions are made before actions. Novel-input forward checks and one-channel interventions
support validation; repeated identical examples cannot validate an abstraction. Concept records cite the original
episodes in ordinary GENESIS memory, alongside historical refutations and model revisions.

The command reports accuracy on unseen object IDs with new distractor values, comparison with rote lookup and the
existing symbolic learner, one-action goal success, persistence, retention across another world and adaptation to
a changed hidden rule. Evaluation outcomes are not fed back into training. It preserves the database and refuses
to overwrite an existing file:

```bash
.venv/bin/python -m genesis inspect --db runs/objects.db --status validated
.venv/bin/python -m genesis dashboard --db runs/objects.db
```

In the measured ten-seed experiment, final transfer and goal success were 100%, with no measured forgetting.
**The existing symbolic learner also reached 100%**. Active exploration was not consistently better than random
at smaller budgets. See `docs/RESULTS.md` for the controls and limitations.

This adds learned, task-relative representations, **not human-like general comprehension**. Sensor formats,
feature-subset search and the notion of an action effect are innate. No word such as "fragile" is assigned to the
learned groups in this experiment; the object workshop below adds explicit lexical teaching.
The world is deterministic and categorical, with only
one-step goals. Unknown relevant sensor values lead to abstention. Each world retains at most 512 experimental
transitions; exceeding the limit stops explicitly without deleting experiences. No pretrained model, neural
network dependency or external service is used.

### Learning words from objects in the chat

Start `python -m genesis chat --db runs/words.db`, then send these messages separately:

```text
atelier objets
explore objets 80
observe specimen-0
teste a0
cet objet est dax
```

`dax` has **no preset meaning**. Choose a consistent naming convention from the displayed sensor readings or
observed effects, and teach contrasting examples on different specimens: `cet objet est dax` or
`cet objet n'est pas dax`. For example, you can choose to label objects whose observed `a0` effect is 1;
use the negative sentence when that effect is 0, rather than blindly copying the positive example above.
The suggested next specimen prioritizes ambiguity. One label or repeated labels on the same configuration
cannot validate a word. At least three correct predictions on new configurations and both label polarities
are required after the compatible meanings stabilize.

After teaching two words, ask `cet objet est-il dax ?`, `montre un objet dax et pas mip`, or
`pourquoi le mot dax ?`. English frames include `object workshop`, `explore objects 80`,
`this object is dax`, `this object is not dax`, `Is this object dax?`, and
`show an object dax and not mip`. `correction : cet objet est dax` explicitly supersedes earlier annotations
for that configuration without deleting their history.

The learner links labels to sensor-value or action-effect predicates, **not command names or specimen IDs**.
It retains competing meanings, abstains on uncertainty, and selects objects only using validated word
interpretations. New-object effect predictions additionally require a validated action model.
Annotations remain external teachings; validation measures agreement with the teacher, not universal meaning.
Evidence and vocabulary persist in SQLite, shared within a world; the selected object is conversation-local.
An observed change in the world's effects requires new lexical grounding.
`vocabulaire` / `vocabulary` lists these interpretations separately from word-to-command associations.

In the fixed ten-seed experiment, 48 labels following 80 world experiments yielded 1,280/1,280 correct
held-out word classifications and 40/40 exact composed selections. This is a small, deliberately constrained
test, **not human-level general understanding**. Objects are structured sensor vectors, not images;
the original sentence frames and logical composition operators are supplied. The additional construction
learner below learns new surface forms, not those underlying operators. See `docs/RESULTS.md`.

```bash
.venv/bin/python -c 'from genesis.experiments import run_grounded_word_learning; print(run_grounded_word_learning(100))'
```

### Learning new sentence constructions

After grounding the words `dax`, `mip`, `zup` and `tov` with object examples in the workshop, teach:

```text
apprends phrase : prends dax sans mip => dax et pas mip
apprends phrase : prends mip sans dax => mip et pas dax
apprends phrase : prends zup sans tov => zup et pas tov
apprends phrase : prends tov sans zup => tov et pas zup
```

GENESIS induces a reusable construction with word slots, including which slot is negated. It can then interpret
`prends dax sans tov` without having been taught that sentence. Neither `prends ... sans ...` nor its negation
assignment is installed as a built-in construction. English teaching uses
`learn phrase: fetch dax without mip => dax and not mip`.

The right side is an explicit teacher-provided meaning, not a meaning discovered autonomously from raw text.
All target words must already have object examples. Three correct **prior** predictions on new slot bindings,
with variation in every slot, are required before automatic selection. Repetition does not validate.
Conflicting constructions abstain; `correction : apprends phrase : ... => ...` supersedes the earlier
demonstration of that sentence, preserves history and resets validation. `vocabulaire` and `explain <id>` expose
the learned forms and evidence. Existing explicit commands retain priority; learned forms can only select objects.

**This does not deliver human-level general understanding.** Flat slot substitution and a small set of logical
operators remain innate. No recursive syntax, quantifier scope, general reasoning algorithm or open-domain
semantics is learned. Completely eliminating programmed learning mechanisms is not a meaningful acceptance
criterion; learning new constructions is a measurable intermediate step, not a solution to general intelligence.

```bash
.venv/bin/python -c 'from genesis.experiments import run_construction_learning; print(run_construction_learning(100))'
```

### Original developmental demonstration

- **Stage 0:** the memory starts empty, with no domain knowledge and no pretrained models. This is audited and
  stored at birth.
- **Stage 1:** curiosity chooses which of 10 integer streams to sample. The agent rediscovers rules such as
  `x[t-1] + x[t-2]`, `x[t-1] * -2` and `t*t + 9` from 17–21 observations per stream, and extrapolates them
  correctly to unseen terms. It judges the two noise streams *unpredictable* rather than inventing a rule.
- **Stage 2:** watching passively gives 100% accuracy on naturally occurring events but only about 20% on
  arbitrary configurations, because a confounded variable mimics the true cause.
- **Stage 3:** about 70 experiments chosen by expected information gain identify every hidden rule. This
  includes the confounded one, where the wrong belief `if p0 == …` is refuted by a specific episode and the
  correct cause is validated. Held-out accuracy reaches 100%.
- **Stage 4:** after a restart and after learning a second world, accuracy on the first world is unchanged.
- **Stage 5:** planning over the learned model reaches unseen goals in every task.
- **Stage 6:** given four new worlds (one pure noise) and one budget, the agent decides where to spend it by
  measured learning progress and sets its own objectives (34 of 38 achieved here). Controls with fresh agents
  are shown honestly: on this seed random allocation scores 86.6% vs 84.7% for progress and 80.6% for
  round-robin.
- **Stage 7:** it lists its own limitations, then runs a sandboxed self-improvement cycle. No variant improves the
  trial score here (`validation_k` 4 → 5 and 4 → 3 lose 0.01 and 0.02), so nothing is proposed. A variant that passes would be
  stored as *pending approval*, **never** deployed automatically; only a named human can approve it, and rollback
  is available.

Every belief is stored with provenance, confidence, status history, and the episodes that induced, supported
or refuted it (`inspect --explain`).

## Headline results (10 held-out seeds, see docs/RESULTS.md)

- Sequences: 100% extrapolation accuracy on hidden rules (baselines 7.6% / 17%); 20/20 noise streams judged
  unpredictable, 0 false validations; 0.27 s CPU per seed (10× less than v0.2.0, C search kernel).
  Severe validation: a rule is validated only once its own predictions separate it from every rival within
  reach that fits as well (neither the prior nor the observations it was fitted to count as tests); wrong
  transient validations, checked against the noiseless continuation, fell from 9 to 0 (10 seeds, 11 conditions).
- Robustness: with 10%, 20% or 30% corrupted observations, 100% of rule streams validated; with **half** of the
  observations corrupted, 97.5% (100% when 8 of 10 streams are pure noise). A rule must beat the chance measured
  on its own stream, through an anytime-valid test, not be right more often than wrong: the old majority
  requirement validates 7.5% at 50% noise. Beliefs use exact integers, so geometric streams no longer overflow.
  7-node rules: 100% validated with deepening vs 37.5% without; 9-node rules: 100% (also with 10% noise) vs 36% without the 9-node
  level and the linear solver; 11- and 13-node linear rules: 100% (also with 10% noise) vs 11% without the
  exact linear solver. 0 false validations on noise in every condition.
- Causal world: 0% → 100% held-out accuracy; 100% on out-of-range values (tabular baseline 46%); confounded
  causes found 0% by watching vs 100% after experiments; curiosity needs 24.5 experiments vs 51.7 for random.
  With 5%, 10% or 20% of experiment outcomes corrupted, still 100% held-out accuracy and 18/18 confounded causes
  found, never a wrong cause validated (noise-tolerant conditionals).
- Pixels (phase 5): the same causal labs seen only as rendered images (glyph counts with same-ink distractors,
  pixel noise). The agent learns a discrete visual code from unlabelled patches (vector-quantised autoencoder on
  the in-house `genesis.nn`) and calibrates its readout with its own motor commands. It reaches 100% unseen
  held-out accuracy on 10/10 seeds with 91.5 samples vs 82 symbolic (1.17×, at most 1.54×: criterion met on
  every seed), reads values up to 30 after seeing only 0–5, and misread 0 of 4,800 checked panels. It abstains
  on appearances it was never calibrated on. Counting only the interactions it chooses (10 looks + experiments,
  watching excluded), it needs 31.5 vs 22 and only 3/10 seeds stay within 2×.
- Memory: retention 1.0 across sessions, forgetting 0.0 after a second world. Planning: 100% vs 78.5% random.
- Tight budget (60 observations): curiosity with budget-aware focus validates 55% of rule streams (random 21%,
  round-robin 0%). Remembered rule shapes cut the search that discovers a rule 16× (2× including the rival
  search that verifies it, which memory must not bias); on 7-node worlds they also cut observations to
  validation by 24% (11.6 → 8.8), at no CPU cost.
- Library learning (wake-sleep): sub-programs promoted to invented primitives during sleep let a learner limited
  to 7-node searches learn later 9-node worlds (late rule streams validated 33% → 100%, linear solver off).
- Stage 6: learning-progress allocation beats round-robin at budget 150 (0.834 vs 0.784, half the noise) and
  stops itself at 300 with slightly more knowledge (0.981 vs 0.964).
- Negative results, also reported: stage 6 loses to round-robin at budget 100 (0.705 vs 0.722); on standard
  worlds remembered shapes do not reduce observations to validation; severe validation makes a rule with an
  untested rival wait for the decisive observation (9.0 vs 8.45 observations to validation, 55% vs 59% at budget
  60); learning half-corrupted streams costs CPU on clean worlds (0.26 vs 0.22 s per seed) and keeps noise
  streams open longer, so curiosity spends more on noise (41 vs 30 observations for round-robin at budget 150)
  and leads round-robin by only one stream at budget 100; the recognition model's effect on observations is marginal (it postpones
  deep searches on series that look like noise unless a hypothesis already explains most observations: −8 to
  −11% expressions evaluated, same validation); stage 7 finds no variant that improves the trial score, and most tunable parameters have no
  effect.

## Layout

```
genesis/
  innate.py          innate primitives, constants, frozen safety policy, manifest
  expressions.py     program representation + enumeration
  induction.py       learning engine: online Bayesian program induction (noise-tolerant, exact beliefs,
                     deepening to 9 nodes, noisy conditionals, invented primitives, sequential validation)
  linear.py          exact sparse linear induction (fraction-free Gauss-Jordan on short windows)
  search.py          program search: Python reference + C kernel (_search.c), iterative meet-in-the-middle
                     deepening, shape instantiation
  native.py          hardened local compilation/loading of the C kernels (private cache, digest-checked)
  perception.py      features, novelty
  vision.py          phase 5: self-supervised VQ patch codes, efference-copy readout, abstention
  attention.py       salience
  memory.py          working memory + SQLite long-term memory (5 memory systems + evidence)
  curiosity.py       expected information gain, knowledge gaps/questions
  metacognition.py   calibration, learning progress, developmental curriculum gates
  consolidation.py   sleep-like replay, refutation, generalisation, causal vs spurious associations
  library.py         wake-sleep library learning: invented primitives (MDL), dreams, recognition model
                     (with reserved noise / random-program classes)
  adapters.py        bridges between the cognitive cycle and each environment
  agent.py           the 12-step cognitive cycle, persistence, goal pursuit
  hardware.py        cores, SIMD level, memory and GPU of the machine, and the threads GENESIS uses there
  planner.py         plans toward one or several goals through the learned world model
  environments/      sandbox + SequenceWorld + CausalWorld + PixelCausalWorld + ObjectWorld (hidden rules)
  autonomy.py        stage 6: learning-progress allocation across worlds, self-generated objectives
  self_improvement.py stage 7: sandboxed evaluation of config variants, human approval, rollback, limitations
  dashboard.py       read-only monitoring web UI + JSON API (stdlib only)
  language.py        innate FR/EN faculty: lexicon about itself + grammar cues; declared, versioned, audited
  chat.py            chat engine: maps parses to intents, user sequences learned via the cognitive cycle
  semantic.py        taught relations, conditional inference, correction history and dialogue subject
  grounding.py       learned sensor projections, experimental concepts, revisions and future validation
  grounded_language.py object/effect word meanings learned from examples; bilingual object workshop
  constructions.py   induced sentence frames, word slots and negation assignments with prospective validation
  lexicon.py         learned vocabulary: word→command associations taught by the user, validated by predictions
  chat_server.py     ChatGPT-style web UI + JSON API over chat.py (stdlib only), hardened (see above)
  crypto.py          Ed25519 signatures (RFC 8032) and signed statements, stdlib only
  governance.py      admin policy, roles, limits, guard, tamper-evident audit chain, signed approvals
  corpus.py          admin-approved training corpus: hygiene, PII redaction, dedup, splits, signatures
  lm/                BPE tokenizer, Kneser–Ney n-gram LM, model registry (train/approve/load/generate)
  nn/                from-scratch autograd, AdamW, TinyGPT Transformer, C kernels, safe weight format
  cli_admin.py       `admin`, `audit`, `corpus`, `lm` commands
  bootstrap.py       `genesis init` / `start`: home folder, admin key, signed policy, generated web credentials
  experiments.py     benchmarks, baselines and controls
  demo.py, __main__.py
tests/               pytest suite (incl. a static check that agent code never reads hidden world internals)
install.sh, install.ps1  one-command installers (release assets): venv, `genesis` command, `genesis init`, start
```

## Honest scope

GENESIS learns only what its hypothesis spaces can express: small integer programs, conditionals,
bounded categorical sensor projections, grounded word predicates, and explicitly taught relations.
Within these bounds, learning is genuine.
The experimental world rules are sampled per seed, never given to the agent, and recovered from its own
interactions. Beyond the supported spaces, the agent reports uncertainty or abstains. The current zero-forgetting
results come from separate per-context models; they are not
a general solution to catastrophic forgetting. Self-improvement is limited to a few allowlisted parameters and
never touches the safety policy or deploys without a human. The in-house language model is small and only as good
as the approved corpus; it predicts text, it does not reason, and its output is never treated as knowledge.
Governance assumes the admin key stays secret and the host is trusted: someone with write access to the DB can
still delete data (detected by `audit verify`, not prevented) and delete seals, so keep the last sealed head hash
outside the DB. Neural perception reads rendered glyph counts in a sensor layout given by the body; it is not
general vision. Limitations and next steps (non-linear rules beyond 9 nodes, coarse noise-recognition features,
probabilistic transitions, perception beyond rendered counts) are listed in `docs/ARCHITECTURE.md`.
