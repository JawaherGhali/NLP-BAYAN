# Bayan | بيان
**Bilingual citizen feedback analysis** · Jawaher G. Alotaibi  
Natural Language Processing with Transformers · SDAIA Academy

[View the executed notebook](Bayan_Final_Project.ipynb) · [Project repository](https://github.com/JawaherGhali/NLP-BAYAN)

## Project Overview

Bayan turns an Arabic or English message into a structured case with a predicted topic, sentiment, named entity types and character offsets, and ranked similar case IDs. Its question-answering component extracts an answer from a service document and can abstain when the document does not provide one.

## Problem Description

Citizens describe the same issue in different languages and dialects. A complaint about a duplicate payment can resemble a request for a receipt. Staff need to identify the main issue, route it consistently and find relevant previous cases while limiting exposure of personal information.

## Dataset and Models Used

The course supplied 12,000 synthetic messages in `bayan_feedback.csv`. After cleaning and excluding repeated texts, 11,496 remained. The final split grouped messages by citizen ID to keep follow-ups together. Training used 8,025 messages, validation used 1,722 and testing used 1,749. The classifiers use text as input.

| Task | Method | Rationale |
|---|---|---|
| Baseline | TF-IDF + Linear SVM | Measure how far lexical features alone can go |
| Topic and sentiment | Separate heads on multilingual cased BERT | Model wording in context across both languages |
| Dialect experiment | Oversample Gulf training examples | Measure whether more exposure improves Gulf classification |
| Named entities | Davlan XLM-R base NER | Detect people, locations and organizations |
| Retrieval | Multilingual MiniLM embeddings and FAISS | Retrieve candidates across languages |
| Re-ranking | Multilingual mMARCO MiniLM Cross-Encoder | Compare each candidate directly with the query |
| Document QA | deepset XLM-R base SQuAD2 | Return a supported span or abstain |

## Workflow / Architecture

1. Normalize Unicode and Arabic digits, mask supported identifiers and remove tatweel and excess whitespace.
2. Train the SVM and BERT classifiers on the same split. Fine-tune BERT for two epochs with batch size 8 and learning rate 2e-5.
3. Predict the topic and sentiment and extract named entities.
4. Search 8,025 training messages with FAISS. Re-rank 30 candidates and return the top ten IDs and scores.
5. Return structured JSON for feedback. For document questions, extract a span or return `None`.

## Results and Evaluation

### Held-out classification results

| Task | SVM accuracy | BERT accuracy | SVM macro-F1 | BERT macro-F1 | Macro-F1 gain |
|---|---:|---:|---:|---:|---:|
| Topic | 0.790 | **0.887** | 0.788 | **0.893** | +10.5 pp |
| Sentiment | 0.890 | **0.911** | 0.887 | **0.908** | +2.1 pp |

Topic classification exceeded the eight-point improvement target. On 461 Gulf test examples, standard BERT scored 0.901 macro-F1 and the oversampled variant scored 0.898. Oversampling did not improve the Gulf result.

### Retrieval and document QA

For one Arabic duplicate-charge query, manual review identified five directly relevant results in the first ten before re-ranking and ten afterwards. This example does not establish corpus-wide retrieval performance. The notebook displays only IDs and scores for retrieved records.

The QA model returned “five business days” for the refund review period. It returned `None` for the refund processing fee, which the document did not specify. These two examples demonstrate the intended behaviour on the supplied questions.

### Short bilingual demonstration

Open Step 10 to view the saved JSON outputs. The table summarises the actual predictions for the two fictional examples.

| Input | Predicted topic | Predicted sentiment |
|---|---|---|
| انقطعت الكهرباء في جدة منذ الصباح ولم تُحل المشكلة. | outage | neutral |
| The support team in Riyadh helped me recover my account quickly. | account_access | neutral |

Both topics fit the examples. The neutral predictions may miss frustration in the first message and appreciation in the second. Step 9.3 shows cross-language retrieval. Step 11 demonstrates a supported answer and abstention.

## Technologies Used

Python, Google Colab, PyTorch, Hugging Face Transformers and Datasets, Sentence Transformers, FAISS, scikit-learn, pandas, NumPy and Matplotlib.

## How to Run the Project

The simplified submission runs in Colab. No server or deployment is required.

1. View [Bayan_Final_Project.ipynb](Bayan_Final_Project.ipynb) for the saved outputs. Viewing them does not require the dataset.
2. To reproduce the experiment, upload the notebook to [Google Colab](https://colab.research.google.com/) and select a GPU runtime.
3. Place the authorised course file `bayan_feedback.csv` in `MyDrive/Data` or upload it to `/content`. Mount Drive only when using Drive.
4. Run the setup and training cells in order. The session downloads pretrained models and saves fine-tuned weights temporarily in `/content/bayan_project`.
5. Use validation data for model selection. Reserve Step 12 for the final comparison. The saved results already include that evaluation.

The notebook uses the XLM-R base fast tokenizer explicitly for NER and QA. The original run displayed a tokenizer regex warning when loading local BERT checkpoints. Tokenizer equivalence was not independently verified. Course datasets, model weights and private review text are excluded.

## Future Improvements

- Review potentially inconsistent labels and add ambiguous examples.
- Explore multi-label routing for mixed requests and evaluate alternative Gulf adaptation methods.
- Test entity extraction, retrieval and QA on larger independent labelled sets.

## SDAIA Academy GitHub Repository Link

[Applied NLP course repository](https://github.com/SDAIAAcademy/applied-nlp) · [SDAIA Academy](https://github.com/SDAIAAcademy)
