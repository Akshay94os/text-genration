# Import libraries
import numpy as np
import tensorflow as tf

# Download dataset
path = tf.keras.utils.get_file(
    "shakespeare.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"
)

# Read first 100000 characters
text = open(path, "r", encoding="utf-8").read()[:100000]

# Tokenization
tok = tf.keras.preprocessing.text.Tokenizer()
tok.fit_on_texts([text])

# Convert text to sequence of word indices
seq = tok.texts_to_sequences([text])[0]
vocab = len(tok.word_index) + 1

# Create input-output sequences
seq_len = 10
X = []
y = []

for i in range(len(seq) - seq_len):
    X.append(seq[i:i + seq_len])     # Input sequence
    y.append(seq[i + seq_len])       # Target word

# Use first 10000 samples
X = np.array(X[:10000])
y = np.array(y[:10000])

# One-hot encode target words
y = tf.keras.utils.to_categorical(y, num_classes=vocab)

# Build LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab, 32, input_length=seq_len),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(vocab, activation="softmax")
])

# Compile model
model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

# Train model
model.fit(
    X,
    y,
    epochs=5,
    batch_size=128
)

# Function to generate text
def generate(start="BRUTUS", length=50, temp=0.7):

    inp = tok.texts_to_sequences([start])[0][-seq_len:]

    # Pad sequence if needed
    inp = [0] * (seq_len - len(inp)) + inp
    inp = tf.expand_dims(inp, 0)

    output = []

    for _ in range(length):

        p = model(inp)[0].numpy().astype("float32")

        # Temperature scaling
        p = np.exp(np.log(p + 1e-8) / temp)
        p /= np.sum(p)

        # Sample next word
        word_id = np.random.choice(vocab, p=p)
        word = tok.index_word.get(word_id, "")

        output.append(word)

        # Update input sequence
        inp = tf.expand_dims([*inp[0][1:], word_id], 0)

    return start + " " + " ".join(output)

# Generate sample text
print(generate())
