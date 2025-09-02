import os
import math
import itertools
import numpy as np

# =====================
# Funções Utilitárias
# =====================

def get_device():
    """
    Detecta e retorna o dispositivo disponível para execução (DirectML ou CPU).
    Retorna:
        device: objeto de dispositivo PyTorch
        dev_name: string identificando o tipo ('directml' ou 'cpu')
    """
    try:
        import torch_directml as dml
        return dml.device(), "directml"
    except Exception:
        import torch
        return torch.device("cpu"), "cpu"


def mean_pooling(last_hidden_state, attention_mask):
    """
    Realiza a média dos tokens válidos (onde attention_mask == 1).
    Retorna embeddings de shape [batch, hidden_size].
    Args:
        last_hidden_state: tensor de saída do modelo [B, T, H]
        attention_mask: máscara de atenção [B, T]
    Returns:
        Tensor [B, H] com média dos embeddings dos tokens válidos.
    """
    import torch
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # [B, T, 1]
    summed = (last_hidden_state * mask).sum(dim=1)                 # [B, H]
    counts = mask.sum(dim=1).clamp(min=1.0)                        # [B, 1]
    return summed / counts


def l2_normalize(x, eps=1e-12):
    """
    Normaliza o tensor x pelo seu L2 norm.
    Args:
        x: tensor de embeddings
        eps: valor mínimo para evitar divisão por zero
    Returns:
        Tensor normalizado
    """
    import torch
    return x / (x.norm(p=2, dim=-1, keepdim=True) + eps)


def cosine_sim(a, b):
    """
    Calcula a similaridade do cosseno entre dois vetores numpy.
    Args:
        a, b: np.array de shape [H]
    Returns:
        Similaridade do cosseno (float)
    """
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
    return float(np.dot(a, b) / denom)


def get_embeddings(sentences, model, tokenizer, device_name):
    """
    Gera embeddings L2-normalizados para uma lista de sentenças.
    Args:
        sentences: lista de strings
        model: modelo transformer
        tokenizer: tokenizer correspondente
        device_name: 'directml' ou 'cpu'
    Returns:
        np.array [N, H] com embeddings normalizados
    """
    import torch
    if device_name == "directml":
        import torch_directml as dml
        device = dml.device()
    else:
        device = torch.device("cpu")

    # Tokenização em batch (truncar para evitar seq enormes)
    inputs = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )

    # Mover tensores p/ DML se disponível
    if device_name == "directml":
        inputs = {k: v.to(device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        out = model(**inputs)
        # Alguns modelos de embedding trazem pooler pronto (ex.: out.pooler_output).
        # Para ser genérico, usamos mean pooling no last_hidden_state.
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = out.pooler_output
        else:
            emb = mean_pooling(out.last_hidden_state, inputs["attention_mask"])
        emb = l2_normalize(emb)
        emb_np = emb.detach().cpu().numpy()
    return emb_np


def main():
    """
    Função principal do script. Executa o fluxo completo:
    - Detecta dispositivo
    - Carrega modelo/tokenizer
    - Solicita frases ao usuário
    - Gera embeddings
    - Calcula similaridades coseno
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    MODEL_ID = os.getenv("HF_MODEL", "Qwen/Qwen3-Embedding-4B")

    device, dev_name = get_device()
    print(f"[INFO] Dispositivo: {dev_name}")

    # Carrega tokenizer e modelo (alguns Qwen exigem trust_remote_code)
    print("[INFO] Carregando tokenizer/modelo…")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.float16)

    # Tenta mover modelo para DML; se falhar, segue no CPU
    try:
        model = model.to(device)
    except Exception as e:
        print(f"[WARN] Falha ao mover para DirectML ({e}). Usando CPU.")
        dev_name = "cpu"

    print("\nDigite 3 frases (ENTER para confirmar cada uma).")
    s1 = input("Frase 1: ").strip()
    s2 = input("Frase 2: ").strip()
    s3 = input("Frase 3: ").strip()

    sentences = [s1, s2, s3]
    if not all(sentences):
        print("[ERRO] Você precisa informar 3 frases não vazias.")
        return

    print("\n[INFO] Gerando embeddings…")
    embs = get_embeddings(sentences, model, tok, dev_name)  # shape [3, H]

    # Calcula similaridades coseno entre pares (0-1, 0-2, 1-2)
    pairs = list(itertools.combinations(range(3), 2))
    print("\n== Similaridade coseno ==")
    for (i, j) in pairs:
        sim = cosine_sim(embs[i], embs[j])
        print(f"({i+1}) ↔ ({j+1}): {sim:.4f}")

    print("\nConcluído.")

if __name__ == "__main__":
    main()
