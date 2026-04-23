# Deep Learning for NLP: Sequence Modeling with LSTM & BiLSTM

## Overview
This project explores foundational sequence modeling techniques in Natural Language Processing (NLP). It implements, trains, and benchmarks multiple Recurrent Neural Network (RNN) architectures from scratch using **PyTorch** to perform Sentiment Analysis on the IMDb dataset.

## Key Technical Features
1. **Custom NLP Pipeline:**
   - Engineered a complete text preprocessing pipeline without relying on high-level NLP libraries (implemented custom tokenization, stopword removal via NLTK, and regex text cleaning).
   - Built a dynamic vocabulary dictionary mapping words to integer indices.
   - Implemented sequence padding to ensure uniform tensor dimensions for batch processing.
2. **Deep Learning Architectures:**
   - Designed three distinct sequence models to evaluate the impact of memory and bidirectionality:
     - Standard **LSTM** (Long Short-Term Memory).
     - **BiLSTM** (Bidirectional LSTM) for capturing past and future context.
     - **Multi-Layer LSTM** for hierarchical feature extraction.
3. **Training & Evaluation:**
   - Utilized PyTorch `DataLoader` and `TensorDataset` for efficient memory management and batching.
   - Trained using the Adam optimizer and CrossEntropyLoss.
   - Benchmarked models against each other, visualizing Epoch vs. Accuracy trends.

## Technologies Used
- PyTorch (nn.Embedding, nn.LSTM, nn.Linear)
- NLTK (Tokenization, Stopwords)
- Datasets (Hugging Face IMDb dataset)
- Matplotlib (Visualization)
