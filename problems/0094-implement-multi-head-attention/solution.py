import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    
    return Q, K, V

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims = True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims = True)

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    result = softmax((Q @ K.swapaxes(-1, -2)) / np.sqrt(K.shape[-1])) @ V
    return result

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq_len, d_model = Q.shape
    d_k = d_model // n_heads

    def splid_heads(x):
        #[seq_len, d_model] -> [seq_len, n_heads, d_k] -> [n_heads, seq_len, d_k]
        return x.reshape(seq_len, n_heads, d_k).transpose(1, 0, 2)

    out = self_attention(splid_heads(Q), splid_heads(K), splid_heads(V))

    return out.transpose(1, 0, 2).reshape(seq_len, d_model)

    