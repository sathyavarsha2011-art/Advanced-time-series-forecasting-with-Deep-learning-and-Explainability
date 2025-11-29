
from tensorflow.keras import layers, Model, Input

def build_lstm(seq_len, n_features, horizon=1, units=128):
    inp = Input(shape=(seq_len, n_features))
    x = layers.LSTM(units, return_sequences=False)(inp)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(horizon)(x)
    model = Model(inp, out)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def build_simple_transformer(seq_len, n_features, horizon=1, d_model=64, n_heads=4):
    inp = Input(shape=(seq_len, n_features))
    x = layers.Dense(d_model)(inp)
    attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=max(1,d_model//n_heads))(x, x)
    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(horizon)(x)
    model = Model(inp, out)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
