
import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


class FinBERTEncoder:

    def __init__(self, model_name="ProsusAI/finbert", device=None):

        self.device = torch.device(
            device if device else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModel.from_pretrained(
            model_name
        ).to(self.device)

        self.model.eval()

        print("FinBERT loaded on", self.device)

    def encode_news(self, texts, batch_size=8, max_length=64):

        embeddings = []

        self.model.eval()

        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            tokens = self.tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            tokens = {
                key: value.to(self.device)
                for key, value in tokens.items()
            }

            with torch.inference_mode():

                outputs = self.model(**tokens)

                vectors = outputs.last_hidden_state[:, 0, :]

            embeddings.append(
                vectors.cpu().numpy()
            )

            if (start // batch_size) % 20 == 0:

                print(
                    f"Processed {min(start + batch_size, len(texts))}"
                    f" / {len(texts)} documents"
                )

        return np.concatenate(
            embeddings, axis=0
        ).astype(np.float32)


def prepare_news_embeddings(data, embedding_file):

    texts = (
        data["headline_text"]
        .fillna("")
        .astype(str)
        .str.slice(0, 400)
        .tolist()
    )

    if os.path.exists(embedding_file):

        print("Loading saved embeddings...")

        news_embeddings = np.load(embedding_file)

    else:

        encoder = FinBERTEncoder()

        news_embeddings = encoder.encode_news(texts)

        np.save(embedding_file, news_embeddings)

        print("Embeddings saved:", embedding_file)

    print("Embedding shape:", news_embeddings.shape)
    print("Data rows:", len(data))
    print(
        "All embeddings finite:",
        np.isfinite(news_embeddings).all()
    )

    return news_embeddings
