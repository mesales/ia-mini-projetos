"""Gráficos em SVG puro (sem matplotlib), para funcionar mesmo onde o matplotlib está bloqueado.

Abra os .svg no navegador. Para o LaTeX: Ctrl+P no navegador e "Salvar como PDF".
"""
import base64
import struct
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

TEXTO, TEXTO_2, GRADE = "#0b0b0b", "#52514e", "#d9d8d3"
METODOS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # azul, laranja, verde-água, amarelo
CLASSES = ["#2a78d6", "#eb6834", "#1baf7a", "#6b6a66"]     # 4ª classe em cinza (+ forma do marcador)
SEQUENCIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MARCADORES = ['<circle id="m0" r="2.8"/>',
              '<rect id="m1" x="-2.5" y="-2.5" width="5" height="5"/>',
              '<path id="m2" d="M0,-3.4 L3,2.4 H-3 Z"/>',
              '<path id="m3" d="M0,-3.6 L3.2,0 L0,3.6 L-3.2,0 Z"/>']


def _t(x, y, texto, tam=12, cor=TEXTO, ancora="start", peso="normal", giro=0):
    giro = f' transform="rotate({giro} {x:.1f} {y:.1f})"' if giro else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" fill="{cor}" text-anchor="{ancora}" '
            f'font-weight="{peso}"{giro}>{escape(str(texto))}</text>')


def _curto(texto, n=16):
    texto = str(texto)
    return texto if len(texto) <= n else texto[: n - 1] + "…"


def _salvar(caminho, largura, altura, partes, defs=""):
    largura, altura = int(np.ceil(largura)), int(np.ceil(altura))
    svg =(f'<svg xmlns="http://www.w3.org/2000/svg" width="{largura}" height="{altura}" '
           f'viewBox="0 0 {largura} {altura}" font-family="Arial, Helvetica, sans-serif">'
           f'<defs>{defs}</defs><rect width="100%" height="100%" fill="#ffffff"/>' + "".join(partes) + "</svg>")
    Path(caminho).write_text(svg, encoding="utf-8")


def _legenda(x, y, nomes, cores, formas=False):
    partes = []
    for i, (nome, cor) in enumerate(zip(nomes, cores)):
        if formas:
            partes.append(f'<use href="#m{i}" x="{x + 5}" y="{y - 4}" fill="{cor}"/>')
        else:
            partes.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{cor}"/>')
        partes.append(_t(x + 16, y, nome, 11, TEXTO_2))
        x += 26 + 6.2 * len(nome)
    return partes


def _barra(x, y, largura, base, cor, r=3):
    """Barra com a ponta de cima arredondada e a base reta, ancorada na linha de base."""
    r = min(r, (base - y) / 2, largura / 2)
    d = (f"M{x:.1f},{base:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
         f"H{x + largura - r:.1f} Q{x + largura:.1f},{y:.1f} {x + largura:.1f},{y + r:.1f} V{base:.1f} Z")
    return f'<path d="{d}" fill="{cor}"/>'


# ----------------------------------------------------------------------------------
def painel_metricas(caminho, paineis):
    """Barras agrupadas: um painel por conjunto de dados.

    paineis = {titulo: {metodo: {"acuracia": ..., "precisao": ..., "revocacao": ..., "f1": ...}}}
    """
    metricas = [("acuracia", "Acurácia"), ("precisao", "Precisão"), ("revocacao", "Revocação"), ("f1", "F1")]
    largura_painel, altura, esq, topo, base_margem = 520, 350, 48, 88, 52
    w, h = largura_painel - esq - 16, altura - topo - base_margem
    metodos = list(next(iter(paineis.values())))
    partes = []
    for p, (titulo, dados) in enumerate(paineis.items()):
        ox, base = p * largura_painel + esq, topo + h
        partes += [_t(ox, 26, titulo, 15, peso="bold"),
                   _t(ox, 43, "Teste · precisão, revocação e F1 são macro-médias entre as classes", 10.5, TEXTO_2)]
        partes += _legenda(ox, 66, metodos, METODOS)
        for v in (0, 0.25, 0.5, 0.75, 1):
            y = base - v * h
            partes.append(f'<line x1="{ox}" y1="{y:.1f}" x2="{ox + w}" y2="{y:.1f}" stroke="{GRADE}" stroke-width="1"/>')
            partes.append(_t(ox - 8, y + 4, f"{v:.2f}", 10, TEXTO_2, "end"))
        largura_grupo = w / len(metricas)
        largura_barra = (largura_grupo - 18) / len(metodos) - 2
        for g, (chave, rotulo) in enumerate(metricas):
            x_grupo = ox + g * largura_grupo + 9
            for m, metodo in enumerate(metodos):
                valor = dados[metodo][chave]
                x = x_grupo + m * (largura_barra + 2)
                partes.append(_barra(x, base - valor * h, largura_barra, base, METODOS[m]))
                partes.append(_t(x + largura_barra / 2, base - valor * h - 5, f"{valor:.2f}", 9.5, TEXTO, "middle"))
            partes.append(_t(ox + (g + 0.5) * largura_grupo, base + 20, rotulo, 12, TEXTO, "middle"))
    _salvar(caminho, largura_painel * len(paineis), altura, partes)


# ----------------------------------------------------------------------------------
def matrizes_confusao(caminho, titulo, matrizes, classes):
    """Uma matriz de confusão por método (2 por linha). A cor mostra a fração de cada classe real."""
    k = len(classes)
    cel = 90 if k <= 3 else 62
    lado, esq, topo = k * cel, 140, 44
    abaixo = 40 + 4.6 * max(len(_curto(c, 24)) for c in classes)   # espaço para os rótulos girados
    bloco_l, bloco_a = esq + lado + 30, topo + lado + abaixo + 20
    partes = [_t(16, 24, titulo, 15, peso="bold")]
    for idx, (metodo, cm) in enumerate(matrizes.items()):
        ox, oy = (idx % 2) * bloco_l, 30 + (idx // 2) * bloco_a
        x0, y0 = ox + esq, oy + topo
        partes.append(_t(x0, oy + topo - 10, metodo, 13, peso="bold"))
        for i in range(k):
            total = max(cm[i].sum(), 1)
            partes.append(_t(x0 - 8, y0 + i * cel + cel / 2 + 4, _curto(classes[i], 24), 10.5, TEXTO_2, "end"))
            partes.append(_t(x0 + i * cel + cel / 2, y0 + lado + 14, _curto(classes[i], 24), 10.5, TEXTO_2, "end", giro=-35))
            for j in range(k):
                fracao = cm[i, j] / total
                nivel = min(int(fracao * len(SEQUENCIAL)), len(SEQUENCIAL) - 1)
                cor_texto = "#ffffff" if nivel >= 3 else TEXTO
                x, y = x0 + j * cel, y0 + i * cel
                partes.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cel - 2}" height="{cel - 2}" '
                              f'fill="{SEQUENCIAL[nivel]}"/>')
                partes.append(_t(x + cel / 2, y + cel / 2, f"{cm[i, j]:,}".replace(",", "."), 11.5, cor_texto, "middle"))
                partes.append(_t(x + cel / 2, y + cel / 2 + 14, f"{100 * fracao:.1f}%", 10, cor_texto, "middle"))
        partes.append(_t(x0 + lado / 2, y0 + lado + abaixo + 8, "Classe prevista", 11, TEXTO_2, "middle"))
        partes.append(_t(ox + 14, y0 + lado / 2, "Classe real", 11, TEXTO_2, "middle", giro=-90))
    linhas = (len(matrizes) + 1) // 2
    _salvar(caminho, 2 * bloco_l + 10, 30 + linhas * bloco_a, partes)


# ----------------------------------------------------------------------------------
def _png(rgb):
    """Codifica um array (altura, largura, 3) uint8 como PNG usando só zlib."""
    altura, largura, _ = rgb.shape
    bruto = b"".join(b"\x00" + rgb[i].tobytes() for i in range(altura))

    def bloco(tipo, dados):
        return (struct.pack(">I", len(dados)) + tipo + dados
                + struct.pack(">I", zlib.crc32(tipo + dados) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + bloco(b"IHDR", struct.pack(">IIBBBBB", largura, altura, 8, 2, 0, 0, 0))
            + bloco(b"IDAT", zlib.compress(bruto)) + bloco(b"IEND", b""))


def _tom_claro(hexa, forca=0.22):
    rgb = np.array([int(hexa[i:i + 2], 16) for i in (1, 3, 5)])
    return (255 - (255 - rgb) * forca).astype(np.uint8)


def fronteiras(caminho, titulo, classes, paineis):
    """Regiões de decisão (fundo) e uma amostra do conjunto inteiro (pontos), 2 painéis por linha.

    paineis = lista de dicts: nome, limites=(xmin, xmax, ymin, ymax), Z (malha de classes), pontos (n, 2), rotulos (n,)
    """
    k = len(classes)
    largura_p, altura_p, esq, topo = 400, 360, 52, 46
    w, h = largura_p - esq - 16, altura_p - topo - 44
    tons = np.array([_tom_claro(c) for c in CLASSES[:k]])
    partes = [_t(16, 24, titulo, 15, peso="bold")]
    for idx, p in enumerate(paineis):
        ox, oy = (idx % 2) * largura_p, 30 + (idx // 2) * altura_p
        x0, y0 = ox + esq, oy + topo
        xmin, xmax, ymin, ymax = p["limites"]
        imagem = base64.b64encode(_png(tons[p["Z"][::-1]])).decode()
        partes.append(_t(x0, y0 - 12, p["nome"], 13, peso="bold"))
        partes.append(f'<image x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="none" '
                      f'style="image-rendering:pixelated" href="data:image/png;base64,{imagem}"/>')
        partes.append(f'<clipPath id="c{idx}"><rect x="{x0}" y="{y0}" width="{w}" height="{h}"/></clipPath>')
        partes.append(f'<g clip-path="url(#c{idx})">')
        for c in range(k):
            partes.append(f'<g fill="{CLASSES[c]}" fill-opacity="0.8" stroke="#ffffff" stroke-width="0.6">')
            sel = p["pontos"][p["rotulos"] == c]
            px = x0 + (sel[:, 0] - xmin) / (xmax - xmin) * w
            py = y0 + h - (sel[:, 1] - ymin) / (ymax - ymin) * h
            partes += [f'<use href="#m{c}" x="{a:.1f}" y="{b:.1f}"/>' for a, b in zip(px, py)]
            partes.append("</g>")
        partes.append("</g>")
        partes.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="{TEXTO_2}"/>')
        for v in np.linspace(0, 1, 5):
            partes.append(_t(x0 + v * w, y0 + h + 14, f"{xmin + v * (xmax - xmin):.1f}", 10, TEXTO_2, "middle"))
            partes.append(_t(x0 - 6, y0 + h - v * h + 4, f"{ymin + v * (ymax - ymin):.1f}", 10, TEXTO_2, "end"))
        partes.append(_t(x0 + w / 2, y0 + h + 30, "Componente principal 1", 10.5, TEXTO_2, "middle"))
        partes.append(_t(ox + 12, y0 + h / 2, "Componente principal 2", 10.5, TEXTO_2, "middle", giro=-90))
    linhas = (len(paineis) + 1) // 2
    altura = 30 + linhas * altura_p + 20
    partes += _legenda(16, altura - 8, [_curto(c, 30) for c in classes], CLASSES[:k], formas=True)
    _salvar(caminho, 2 * largura_p, altura, partes, defs="".join(MARCADORES))
