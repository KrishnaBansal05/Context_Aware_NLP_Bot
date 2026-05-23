# Context-Aware Conversational NLP Bot using WSD and Co-reference Resolution

## Project Overview
This project is a student-level conversational NLP bot built for an academic assignment. The bot combines:

- Word Sense Disambiguation (WSD) using a manual Simplified Lesk baseline
- rule-based co-reference resolution using conversation memory
- multi-turn context tracking
- simple response generation with intermediate outputs for evaluation

The project is intentionally transparent, modular, and easy to explain in viva. It is not designed as a heavy production chatbot.

## Features
- command line chatbot interface
- text preprocessing with normalization, tokenization, and optional POS tagging
- ambiguous word detection for at least five words:
  - `bank`
  - `bat`
  - `crane`
  - `charge`
  - `light`
- manual Simplified Lesk implementation
- explainable WSD output:
  - ambiguous word
  - possible meanings
  - selected meaning
  - reason for selection
  - confidence
- rule-based co-reference resolution for:
  - `he`, `she`, `him`, `her`
  - `it`
  - `they`
  - `there`
  - `this`, `that`
- conversation memory for:
  - previously mentioned entities
  - previously selected meanings
  - conversation history
  - pending clarification
- clarification questions when ambiguity is high
- test script with required and extra examples
- academic report, sample outputs, and error analysis

## Folder Structure
```text
context_aware_nlp_bot/
|
|-- main.py
|-- requirements.txt
|-- README.md
|-- sample_conversations.txt
|-- report.md
|-- error_analysis.md
|
|-- data/
|   `-- ambiguous_words.json
|
|-- src/
|   |-- __init__.py
|   |-- preprocess.py
|   |-- wsd.py
|   |-- coref.py
|   |-- memory.py
|   |-- response_generator.py
|   |-- chatbot.py
|   `-- utils.py
|
`-- tests/
    `-- demo_test_cases.py
```

## Installation
Create a virtual environment if you want, then install the required package:

```bash
pip install -r requirements.txt
```

## Required NLTK Downloads
The code tries to download needed NLTK resources automatically on first run.

If your system is offline, run these manually once when internet is available:

```python
import nltk
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")
```

## How to Run
Run the chatbot:

```bash
python main.py
```

Run the demo test cases:

```bash
python tests/demo_test_cases.py
```

## Sample Interaction
```text
You: I went to the bank yesterday.
Bot: The word "bank" is ambiguous here. Do you mean "financial bank" or "river bank"?

You: financial bank
Bot: Understood. I will use "financial bank" for the word "bank". That means an institution where people keep, deposit, and borrow money. Please continue.
```

## Design Summary
### 1. Preprocessing
- remove extra spaces
- tokenize the text
- optionally apply POS tagging

### 2. Word Sense Disambiguation
- detect target ambiguous words from `ambiguous_words.json`
- fetch WordNet synsets
- build a signature from gloss, example sentences, and lemma names
- compare signature words with context words
- choose the sense with highest overlap
- ask for clarification when overlap is weak or tied

### 3. Co-reference Resolution
- store recently mentioned entities
- resolve pronouns to the nearest matching entity
- keep the method honest and rule-based

### 4. Memory
- store conversation history
- remember prior word senses
- remember extracted entities
- store pending clarification information

### 5. Response Generation
- ask a clarification question when ambiguity is strong
- otherwise reply using resolved entities and selected senses

## Optional Advanced Version
The baseline works with only `nltk`.

If you want to extend the project later, you can optionally add:

- `spacy`
- `fastcoref`

These are not required for the main assignment solution.

## Limitations
- pronoun resolution is heuristic, not perfect
- short sentences can make Lesk uncertain
- no deep world knowledge
- entity typing is rule-based
- long-range references can still fail

## Future Improvements
- better named entity recognition
- dependency parsing for subject-object roles
- optional advanced co-reference model
- richer context handling for longer conversations
- improved confidence scoring

## How to Explain This Project in Viva
This project is a simple conversational NLP bot that combines two main ideas:

1. WSD decides the correct meaning of ambiguous words using surrounding context.
2. Co-reference resolution decides what pronouns like `he`, `she`, and `it` refer to.

The memory module connects multiple turns of conversation. So the bot does not only process one sentence in isolation; it also remembers recent entities and previously chosen meanings.

## 10 Viva Questions with Answers
1. **What is the main goal of this project?**
   The goal is to build a context-aware chatbot that can disambiguate ambiguous words and resolve references across sentences.

2. **Why did you choose Simplified Lesk?**
   It is easy to understand, easy to implement manually, and suitable for academic demonstration.

3. **Why is WordNet used?**
   WordNet provides multiple senses, glosses, and examples for ambiguous words.

4. **What is co-reference resolution in this project?**
   It is the task of mapping pronouns like `he`, `she`, and `it` to the most likely earlier entity.

5. **Why is the co-reference module rule-based?**
   A rule-based approach is lightweight, explainable, and easier to present in viva than a complex neural model.

6. **What does the memory module store?**
   It stores entities, selected word senses, conversation history, and pending clarifications.

7. **When does the bot ask for clarification?**
   It asks when the top Lesk overlap scores are tied or when the overlap is too weak.

8. **What are the main limitations?**
   The system struggles with difficult pronoun ambiguity, short context, and long-range references.

9. **How can the project be improved?**
   It can be improved using spaCy, fastcoref, dependency parsing, and richer entity tracking.

10. **Why is this project still useful even though it is simple?**
    It clearly demonstrates core NLP concepts in a way that is easy to run, test, and explain.
