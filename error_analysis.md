# Error Analysis

## 1. Pronoun ambiguity with more than one person
The sentence `Riya met Sanya. She gave her a book.` is difficult for a simple rule-based system because both `She` and `her` can refer to either person.

The implemented system uses the nearest matching entity rule:

- `She` is linked to the nearest recent female person
- `her` is linked to the nearest matching female person that is not already chosen as the current subject, if possible

This gives an explainable answer, but it is still uncertain. The bot honestly marks such cases as heuristic rather than perfect.

## 2. Weak Lesk overlap on short sentences
Simplified Lesk depends on overlap between the sentence context and the sense definition or example words.

For a short input such as `I saw a bat.`, there may be no useful context words to decide whether `bat` means:

- an animal
- sports equipment

In this case, the system asks for clarification instead of pretending to be fully correct.

## 3. Lack of deep world knowledge
The system does not use deep semantic reasoning or external knowledge graphs.

For example, in `The bank was crowded after salary day.`, humans can infer that `bank` probably means a financial institution, but a simple overlap-based Lesk baseline may still remain uncertain if the key context words do not strongly match the WordNet gloss.

## 4. Long-range reference problems
The memory stores recent entities, but long conversations can still create mistakes.

Example:

`Rahul met Amit at the market. Then he called Riya after lunch. Later he visited the bank.`

The word `he` appears multiple times and the intended referent may change. A short-memory nearest-entity rule may not always track this correctly.

## 5. Entity type assumptions are rule-based
The bot uses simple heuristics for entity type detection:

- capitalized names are treated as persons
- nouns after prepositions such as `to`, `at`, or `near` may be treated as places
- other nouns may be treated as objects

This is explainable, but not fully reliable. For example, `Bank` at the start of a sentence may be misread if capitalization alone is used.

## 6. Gender assumptions are limited
The system uses a small name-gender hint list for demo purposes.

This helps with academic test cases such as `Riya`, `Sanya`, and `Rahul`, but it is not complete and should not be treated as universal.

## 7. Demonstrative references are very shallow
Words like `this` and `that` are linked to the nearest recent object or place.

This works for simple cases, but fails when `this` refers to an entire event or opinion, such as:

`Rahul forgot the file. This made his manager upset.`

Here `This` refers to the event of forgetting, not to a concrete object.

## 8. Possible improvements
The following changes could improve the project in future work:

- better noun phrase extraction using spaCy
- optional advanced co-reference with `fastcoref`
- wider gender-neutral and name-agnostic entity handling
- improved Lesk signatures using hypernyms, hyponyms, or related gloss words
- confidence calibration based on larger context windows
- sentence role analysis using dependency parsing
