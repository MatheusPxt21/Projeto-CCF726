"""
Latência da recomendação em produção (seção de Implantação do artigo).

Mede, para a requisição de exemplo (exemplos/requisicao_saturacao.json):
  * "processo": chamada direta a Recomendador.recomendar (sem HTTP);
  * para cada URL informada: tempo total do cliente (inclui rede) e tempo de
    processamento no servidor (cabeçalho X-Tempo-Processamento-ms).

Uso:
  python -m src.analysis.latencia                                   # só em processo
  # use 127.0.0.1, não "localhost": no Windows, "localhost" tenta IPv6 primeiro (+2 s)
  python -m src.analysis.latencia --url "API local=http://127.0.0.1:8000" \
                                  --url "AWS EC2=http://<IP>"
Saída: docs/resultados_latencia.csv
"""
import argparse
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

from src import config
from src.inference.recommender import Recomendador

EXEMPLO = os.path.join(config.ROOT, "exemplos", "requisicao_saturacao.json")


def _resumo(nome, tempos_ms, extra=None):
    t = np.asarray(tempos_ms)
    linha = {"ambiente": nome, "n": len(t), "media_ms": t.mean(), "p50_ms": np.percentile(t, 50),
             "p95_ms": np.percentile(t, 95), "max_ms": t.max()}
    if extra is not None:
        s = np.asarray(extra)
        linha.update(servidor_p50_ms=np.percentile(s, 50), servidor_p95_ms=np.percentile(s, 95))
    print(f"  {nome:<14} p50={linha['p50_ms']:7.1f} ms  p95={linha['p95_ms']:7.1f} ms"
          + (f"  | servidor p50={linha['servidor_p50_ms']:.1f} ms" if extra is not None else ""))
    return linha


def medir_processo(req, n):
    rec = Recomendador()
    args = (req["grade"], req["atividade"], req["tipo"])
    kw = dict(participantes=req.get("participantes"), salas_extras=req.get("salas_extras"), top_k=req["top_k"])
    for _ in range(5):  # aquecimento
        rec.recomendar(*args, **kw)
    tempos = []
    for _ in range(n):
        t0 = time.perf_counter()
        rec.recomendar(*args, **kw)
        tempos.append((time.perf_counter() - t0) * 1000)
    return _resumo("processo", tempos)


def medir_http(nome, url, req, n):
    corpo = json.dumps(req).encode()
    total, servidor = [], []
    for i in range(n + 5):
        r = urllib.request.Request(url.rstrip("/") + "/recomendar", data=corpo,
                                   headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(r, timeout=30) as resp:
            resp.read()
            srv = float(resp.headers.get("X-Tempo-Processamento-ms", "nan"))
        if i >= 5:  # descarta o aquecimento
            total.append((time.perf_counter() - t0) * 1000)
            servidor.append(srv)
    return _resumo(nome, total, servidor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", action="append", default=[], help="'Nome=http://host:porta' (repetível)")
    p.add_argument("-n", type=int, default=100)
    a = p.parse_args()
    with open(EXEMPLO, encoding="utf-8") as f:
        req = json.load(f)
    print(f"Latência de POST /recomendar ({a.n} requisições; exemplo com 63 opções avaliadas):")
    linhas = [medir_processo(req, a.n)]
    for item in a.url:
        nome, _, url = item.partition("=")
        linhas.append(medir_http(nome, url, req, a.n))
    pd.DataFrame(linhas).to_csv(os.path.join(config.DOCS_DIR, "resultados_latencia.csv"),
                                index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
