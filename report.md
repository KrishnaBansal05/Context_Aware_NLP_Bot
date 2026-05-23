# Context-Aware Conversational NLP Bot using Word Sense Disambiguation and Co-reference Resolution

## 1. Introduction
Human conversation is strongly dependent on context. Many words have multiple meanings, and many sentences contain pronouns whose meanings depend on previous mentions. For example, the word `bank` can refer to a financial institution or the side of a river. Similarly, in a sentence like `Rahul went to the bank. He sat near it.`, the words `He` and `it` need to be connected to earlier entities for correct interpretation.

This project builds a simple conversational NLP bot that performs two important tasks:

- Word Sense Disambiguation (WSD)
- Co-reference Resolution

The goal is not to build a large industrial chatbot, but to create a student-friendly system that demonstrates these concepts in a transparent and explainable way.

## 2. Objective
The main objectives of the project are:

- to accept conversational text from the command line
- to preprocess the input using tokenization and optional POS tagging
- to detect ambiguous words such as `bank`, `bat`, `crane`, `charge`, and `light`
- to disambiguate these words using a manual Simplified Lesk algorithm with WordNet
- to resolve simple references like `he`, `she`, `it`, `they`, `there`, `this`, and `that`
- to maintain conversation context using memory
- to generate context-aware responses
- to display intermediate outputs clearly for evaluation and viva

## 3. Problem Statement
Natural language often contains ambiguity at multiple levels. Two important forms are:

1. **Lexical ambiguity**  
   A word has more than one meaning.

2. **Referential ambiguity**  
   A pronoun or referring expression depends on previous context.

If a chatbot cannot handle these two issues, it may misunderstand the user. Therefore, this assignment focuses on building a small NLP pipeline that addresses both problems in a clear and modular way.

## 4. System Architecture
The system follows this pipeline:

1. User input from command line
2. Text normalization and tokenization
3. Optional POS tagging
4. Detection of ambiguous target words
5. WSD using Simplified Lesk
6. Co-reference resolution using rule-based memory
7. Context update in conversation memory
8. Response generation
9. Display of intermediate outputs

The architecture is modular, so each file handles one logical task. This makes the project easy to test and easy to explain.

## 5. Methodology
### 5.1 Preprocessing
The preprocessing module performs lightweight cleaning. It removes extra spaces and tokenizes the text. POS tagging is attempted using NLTK, but the system can still run if the POS tagger is unavailable.

This design was chosen because the assignment requires a simple and explainable pipeline rather than heavy preprocessing.

### 5.2 WSD using Simplified Lesk
The WSD module uses NLTK WordNet as the primary sense inventory. For each ambiguous word:

- all candidate synsets are collected
- a signature is built from:
  - gloss words
  - example sentence words
  - lemma names
- stopwords are removed
- overlap is computed between the sentence context and the sense signature
- the sense with maximum overlap is selected

If the overlap is zero or if the top two senses receive the same score, the module marks the case as uncertain and asks for clarification.

This is a manual and explainable version of Simplified Lesk, which is suitable for academic purposes.

### 5.3 Co-reference Resolution
The co-reference module is rule-based and memory-driven. It does not claim to be perfect. Instead, it follows simple heuristics:

- `he` and `she` map to the nearest recent person
- `it` maps to the nearest recent non-person singular entity
- `they` maps to the nearest plural entity
- `there` maps to the nearest location
- `this` and `that` map to the nearest recent object or place

For difficult cases such as `Riya met Sanya. She gave her a book.`, the module gives an explainable heuristic answer and explicitly notes that the result is uncertain.

### 5.4 Context Memory
The memory module stores:

- extracted entities
- selected word senses
- conversation history
- last clarified meaning
- pending clarification state

This allows the chatbot to work across multiple turns instead of treating each sentence independently.

### 5.5 Response Generation
The response generator uses the output of WSD and co-reference resolution to produce a meaningful reply. The response strategy is:

- ask a clarification question if WSD confidence is weak
- otherwise mention the interpreted meaning
- include resolved references when useful
- ask a simple follow-up question to continue the conversation

This keeps the response understandable and aligned with the assignment goal.

## 6. Implementation Details
The implementation is written in Python and organized into modules.

### 6.1 `preprocess.py`
Contains:

- `normalize_text(text)`
- `tokenize_text(text)`
- `pos_tag_text(tokens)`

### 6.2 `wsd.py`
Contains the manual Simplified Lesk logic:

- get candidate senses from WordNet
- build signatures
- calculate overlap scores
- choose the best sense
- return structured output with explanation and confidence

### 6.3 `coref.py`
Contains rule-based co-reference logic:

- extract simple entities from the text
- search conversation memory
- replace pronouns with the nearest matching antecedent
- generate a resolved version of the sentence

### 6.4 `memory.py`
Defines the `ConversationMemory` class. This class stores all context required across turns.

### 6.5 `response_generator.py`
Creates clarification questions and context-aware replies.

### 6.6 `chatbot.py`
Combines all modules into one processing pipeline.

### 6.7 `main.py`
Provides a command line interface for user interaction.

## 7. Test Cases and Outputs
### Test Case 1
Input: `He went to the bank to deposit money.`

Expected behavior:

- detect ambiguous word `bank`
- use context word `deposit` and `money`
- choose financial sense
- resolve `He` using memory if available, otherwise leave it uncertain

### Test Case 2
Input: `Riya met Sanya. She gave her a book.`

Expected behavior:

- extract entities `Riya`, `Sanya`, and `book`
- resolve `She` and `her` using nearest-entity rules
- mark the interpretation as heuristic

### Test Case 3
Input: `Rahul went to the bank. He sat near it.`

Expected behavior:

- detect ambiguous word `bank`
- resolve `He -> Rahul`
- resolve `it -> bank`

### Extra Test Case 4
Input: `The bat flew out of the cave at night.`

Expected behavior:

- detect ambiguous word `bat`
- choose animal sense because of `flew`, `cave`, and `night`

### Extra Test Case 5
Input: `Please charge the phone before the meeting.`

Expected behavior:

- detect ambiguous word `charge`
- choose electrical sense because of `phone`

## 8. Challenges Faced
The project faced several practical challenges:

- WordNet overlap is often weak for short sentences.
- Pronoun resolution becomes difficult when there are multiple matching people.
- A simple memory system can only handle limited long-range context.
- Rule-based entity typing is easy to explain but not always accurate.

To keep the project academically suitable, these problems were handled using clear heuristics rather than hidden black-box solutions.

## 9. Error Analysis
The system has realistic limitations:

- difficult pronoun ambiguity in `Riya met Sanya. She gave her a book.`
- weak Lesk overlap for very short inputs
- no deep world knowledge
- reduced accuracy for long-range references
- limited name-gender heuristics
- demonstrative words like `this` may refer to events rather than objects

These limitations are discussed in more detail in `error_analysis.md`.

## 10. Conclusion
This project successfully demonstrates a complete end-to-end conversational NLP pipeline using simple methods that can be explained in viva. It combines preprocessing, WSD, co-reference resolution, context memory, and response generation in a modular Python implementation.

Even though the system is simple, it clearly shows how context improves language understanding in conversational systems.

## 11. Future Scope
Future improvements may include:

- advanced named entity recognition
- dependency parsing
- transformer-based co-reference resolution
- improved ambiguity handling using larger context windows
- better handling of event references and long conversations

## How to Explain This Project in Viva
The easiest way to explain the project is:

1. The chatbot first cleans and tokenizes the user input.
2. If it finds an ambiguous word like `bank`, it uses Simplified Lesk and WordNet to choose the correct meaning.
3. If it finds pronouns like `he`, `she`, or `it`, it uses recent entities stored in memory to resolve them.
4. It updates memory after every turn.
5. Finally, it gives a response based on the chosen meaning and resolved references.

In one sentence:
**This project is a small context-aware chatbot that uses WordNet-based WSD and rule-based co-reference resolution to understand ambiguous conversational input.**

## 10 Viva Questions with Answers
1. **What is word sense disambiguation?**
   It is the task of selecting the correct meaning of a word based on context.

2. **Why is `bank` an ambiguous word?**
   Because it can mean a financial institution or the side of a river.

3. **What is Simplified Lesk?**
   It is a knowledge-based algorithm that chooses a word sense by measuring overlap between context words and dictionary definitions.

4. **Why did you implement Lesk manually?**
   A manual implementation is easier to explain and shows the logic clearly.

5. **What is co-reference resolution?**
   It is the task of finding what a pronoun or referring expression points to.

6. **What role does memory play in this chatbot?**
   Memory keeps track of previous entities, previous senses, and conversation history across turns.

7. **Why not use only a large pretrained model?**
   The assignment asks for a simple, explainable academic solution rather than a hidden black-box system.

8. **What happens when the algorithm is uncertain?**
   The bot asks the user a clarification question.

9. **What is the biggest limitation of the current co-reference module?**
   It uses simple nearest-entity rules, so difficult pronoun cases can still be wrong.

10. **How can the system be improved in future?**
    It can be improved with dependency parsing, spaCy, or fastcoref.
