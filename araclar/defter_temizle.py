"""Gönderim öncesi defter temizliği.

Kullanım:
    python3 araclar/defter_temizle.py defter.ipynb [defter2.ipynb ...]          # yalnızca yorumları siler
    python3 araclar/defter_temizle.py --md-baslik defter.ipynb                  # markdown'u başlık satırlarına indirir
    python3 araclar/defter_temizle.py --kuru defter.ipynb                       # dosyaya yazmaz, yalnızca rapor

Ne yapar:
  - Kod hücrelerindeki bütün yorumları (#...) siler; metin içindeki # işaretlerine dokunmaz.
  - Her hücrede kodun AST'si önce/sonra karşılaştırılır; fark çıkarsa o hücre değiştirilmez.
  - Boş hücreleri siler, Colab'ın provenance (Drive dosya kimliği) bilgisini siler.
  - Çıktılara dokunmaz.
"""
import ast, io, json, re, sys, tokenize
from pathlib import Path

MAGIC = re.compile(r"^\s*[!%]")


def yorumsuz(kod):
    satirlar = kod.split("\n")
    magic = {i: s for i, s in enumerate(satirlar) if MAGIC.match(s)}
    temiz = [("pass" if i in magic else s) for i, s in enumerate(satirlar)]
    metin = "\n".join(temiz)
    silinecek = {}
    for tok in tokenize.generate_tokens(io.StringIO(metin).readline):
        if tok.type == tokenize.COMMENT:
            silinecek[tok.start[0] - 1] = tok.start[1]
    sonuc = []
    for i, s in enumerate(temiz):
        if i in magic:
            s = magic[i]
            if " #" in s and not s.lstrip().startswith("%%"):
                s = re.sub(r"\s+#[^'\"]*$", "", s)
            sonuc.append(s)
            continue
        if i in silinecek:
            kalan = s[: silinecek[i]].rstrip()
            if not kalan:
                continue
            s = kalan
        sonuc.append(s.rstrip())
    while sonuc and not sonuc[-1].strip():
        sonuc.pop()
    cikti = "\n".join(sonuc)
    cikti = re.sub(r"\n{3,}", "\n\n", cikti)
    return cikti


def ast_ayni(a, b):
    def ag(k):
        return ast.dump(ast.parse("\n".join("pass" if MAGIC.match(s) else s for s in k.split("\n"))))
    try:
        return ag(a) == ag(b)
    except SyntaxError:
        return False


def kaynak_listesi(metin):
    s = metin.split("\n")
    return [x + "\n" for x in s[:-1]] + [s[-1]] if metin else []


def temizle(yol, md_baslik=False, kuru=False):
    nb = json.loads(Path(yol).read_text(encoding="utf-8"))
    rapor = {"yorum_satiri": 0, "atlanan_hucre": [], "bos_hucre": 0, "md_kisaltilan": 0}
    yeni = []
    for i, c in enumerate(nb["cells"]):
        kaynak = "".join(c["source"])
        if not kaynak.strip() and not c.get("outputs"):
            rapor["bos_hucre"] += 1
            continue
        if c["cell_type"] == "code":
            try:
                t = yorumsuz(kaynak)
            except (tokenize.TokenError, IndentationError, SyntaxError):
                rapor["atlanan_hucre"].append(i)
                yeni.append(c)
                continue
            if t != kaynak:
                if ast_ayni(kaynak, t):
                    rapor["yorum_satiri"] += sum(1 for s in kaynak.split("\n") if "#" in s) - sum(1 for s in t.split("\n") if "#" in s)
                    c["source"] = kaynak_listesi(t)
                else:
                    rapor["atlanan_hucre"].append(i)
        elif c["cell_type"] == "markdown" and md_baslik:
            basliklar = [s for s in kaynak.split("\n") if s.startswith("#")]
            if basliklar and len(basliklar) < len(kaynak.split("\n")):
                c["source"] = kaynak_listesi("\n".join(basliklar))
                rapor["md_kisaltilan"] += 1
            elif not basliklar:
                rapor["md_kisaltilan"] += 1
                continue
        yeni.append(c)
    nb["cells"] = yeni
    nb.get("metadata", {}).get("colab", {}).pop("provenance", None)
    if not kuru:
        Path(yol).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rapor


if __name__ == "__main__":
    args = sys.argv[1:]
    md = "--md-baslik" in args
    kuru = "--kuru" in args
    for y in [a for a in args if not a.startswith("--")]:
        print(Path(y).name, temizle(y, md, kuru))
