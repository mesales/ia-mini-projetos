"""Gráficos novos do mini-projeto II, no mesmo estilo (SVG puro) do graficos.py do mini-projeto I.

Abra os .svg no navegador. Para o LaTeX: Ctrl+P no navegador e "Salvar como PDF"
(ou, no Linux, rsvg-convert -f pdf arquivo.svg -o arquivo.pdf).
"""
import numpy as np

from graficos import GRADE, METODOS, TEXTO, TEXTO_2, _salvar, _t


def _eixos(ox, oy, w, h, xs_rotulos, ymin, ymax, titulo_x, titulo_y, passo):
    """Grade horizontal, rótulos do eixo y e títulos dos eixos. xs_rotulos = [(x_pixel, texto)]."""
    partes = []
    for v in np.arange(ymin, ymax + passo / 2, passo):
        y = oy + h - (v - ymin) / (ymax - ymin) * h
        partes.append(f'<line x1="{ox}" y1="{y:.1f}" x2="{ox + w}" y2="{y:.1f}" stroke="{GRADE}" stroke-width="1"/>')
        partes.append(_t(ox - 8, y + 4, f"{v:.2f}", 10, TEXTO_2, "end"))
    for x, texto in xs_rotulos:
        partes.append(_t(x, oy + h + 16, texto, 10, TEXTO_2, "middle"))
    partes.append(_t(ox + w / 2, oy + h + 34, titulo_x, 10.5, TEXTO_2, "middle"))
    partes.append(_t(ox - 40, oy + h / 2, titulo_y, 10.5, TEXTO_2, "middle", giro=-90))
    return partes


def _limites(series):
    """Limites do eixo y em múltiplos de um passo "redondo" (0,05, 0,1 ou 0,2), com no máximo 7 marcas."""
    valores = np.concatenate([np.asarray(s["y"], float) for s in series])
    for passo in (0.05, 0.1, 0.2):
        lo, hi = np.floor(valores.min() / passo) * passo, np.ceil(valores.max() / passo) * passo
        if hi <= lo:
            hi = lo + passo
        if (hi - lo) / passo <= 6:
            return lo, hi, passo
    return 0.0, 1.0, 0.2


def _legenda_linhas(x, y, series):
    partes = []
    for s in series:
        cor = METODOS[s["cor"]]
        traco = ' stroke-dasharray="4 3"' if s.get("tracejado") else ""
        partes.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" stroke="{cor}" stroke-width="2"{traco}/>')
        partes.append(_t(x + 23, y, s["nome"], 11, TEXTO_2))
        x += 34 + 6.2 * len(s["nome"])
    return partes


def curvas(caminho, titulo, subtitulo, paineis, titulo_x, titulo_y="F1 macro", log_x=False, marca_x=None):
    """Um painel por conjunto de dados, várias linhas por painel.

    paineis = {titulo_painel: [{"nome": ..., "x": [...], "y": [...], "cor": i, "tracejado": bool}, ...]}
    marca_x = {titulo_painel: x}  desenha uma linha vertical (ex.: ponto de saturação).
    """
    largura_p, altura, esq, topo, baixo = 520, 360, 62, 96, 56
    w, h = largura_p - esq - 20, altura - topo - baixo
    partes = [_t(16, 24, titulo, 15, peso="bold"), _t(16, 42, subtitulo, 10.5, TEXTO_2)]
    for p, (nome_painel, series) in enumerate(paineis.items()):
        ox, oy = p * largura_p + esq, topo
        xs = sorted({x for s in series for x in s["x"]})
        if log_x:
            conv = lambda x: np.log10(x)
            lo, hi = conv(xs[0]), conv(xs[-1])
        else:
            conv = lambda x: float(x)
            lo, hi = float(xs[0]), float(xs[-1])
        px = lambda x: ox + (conv(x) - lo) / (hi - lo) * w
        ymin, ymax, passo = _limites(series)
        py = lambda y: oy + h - (y - ymin) / (ymax - ymin) * h
        partes.append(_t(ox - 50, 66, nome_painel, 13, peso="bold"))
        rotulos = xs if len(xs) <= 12 else xs[:: max(1, len(xs) // 10)]
        partes += _eixos(ox, oy, w, h, [(px(x), str(x)) for x in rotulos], ymin, ymax, titulo_x, titulo_y, passo)
        if marca_x and nome_painel in marca_x:
            xm = px(marca_x[nome_painel])
            partes.append(f'<line x1="{xm:.1f}" y1="{oy}" x2="{xm:.1f}" y2="{oy + h}" stroke="{TEXTO_2}" '
                          f'stroke-dasharray="2 3"/>')
            partes.append(_t(xm - 4, oy + h - 8, f"satura em {marca_x[nome_painel]}", 9.5, TEXTO_2, "end"))
        for s in series:
            cor = METODOS[s["cor"]]
            pontos = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(s["x"], s["y"]))
            traco = ' stroke-dasharray="5 4"' if s.get("tracejado") else ""
            partes.append(f'<polyline points="{pontos}" fill="none" stroke="{cor}" stroke-width="2"{traco}/>')
            partes += [f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.6" fill="{cor}"/>' for x, y in zip(s["x"], s["y"])]
        partes += _legenda_linhas(ox - 50, 84, series)
    _salvar(caminho, largura_p * len(paineis), altura, partes)


def barras_horizontais(caminho, titulo, paineis, n=10):
    """Importância dos atributos: um painel por conjunto. paineis = {titulo: [(atributo, valor), ...]}"""
    largura_p, linha, esq, topo = 520, 22, 210, 70
    altura = topo + n * linha + 30
    w = largura_p - esq - 50
    partes = [_t(16, 24, titulo, 15, peso="bold")]
    for p, (nome_painel, itens) in enumerate(paineis.items()):
        ox = p * largura_p
        itens = itens[:n]
        vmax = max(v for _, v in itens)
        partes.append(_t(ox + 16, 52, nome_painel, 13, peso="bold"))
        for i, (atributo, valor) in enumerate(itens):
            y = topo + i * linha
            comp = valor / vmax * w
            partes.append(_t(ox + esq - 8, y + 13, atributo[:30], 10.5, TEXTO_2, "end"))
            partes.append(f'<rect x="{ox + esq}" y="{y + 3}" width="{comp:.1f}" height="{linha - 8}" rx="2" '
                          f'fill="{METODOS[0]}"/>')
            partes.append(_t(ox + esq + comp + 5, y + 13, f"{valor:.3f}", 10, TEXTO))
    _salvar(caminho, largura_p * len(paineis), altura, partes)
