"""Lecture d'un CSV de titres (batch) : décodage, séparateur, lignes.

Le module ne connaît ni HTTP ni les modèles : `read_titles` transforme les octets d'un fichier en
liste de titres bruts, une par ligne de données.
"""

import csv
import io
import threading

from pydantic import TypeAdapter, ValidationError

from tag_suggest.api.schemas import MAX_TITLE_LENGTH, Title

_title_adapter = TypeAdapter(Title)

# Le module csv refuse par défaut une cellule de plus de 131 072 caractères (`csv.Error`). La limite
# est globale au processus et les routes synchrones tournent dans plusieurs threads : on ne la
# relève qu'avec ce verrou, et jamais au-delà de la taille du fichier en cours de lecture.
_field_limit_lock = threading.Lock()


def detect_delimiter(header_line: str) -> str:
    """`;` ou `,`, d'après la seule ligne d'en-tête (hors guillemets). `,` en cas d'égalité."""
    counts = {",": 0, ";": 0}
    in_quotes = False
    for char in header_line:
        if char == '"':
            in_quotes = not in_quotes
        elif not in_quotes and char in counts:
            counts[char] += 1
    return ";" if counts[";"] > counts[","] else ","


def check_title(raw: str | None) -> tuple[str, str | None]:
    """(titre, erreur) pour une valeur brute, selon la même règle que la route d'un titre : espaces
    de bord retirés, 1 à 150 caractères. Le titre renvoyé est nettoyé s'il est valide."""
    raw = raw or ""
    try:
        return _title_adapter.validate_python(raw), None
    except ValidationError as exc:
        if exc.errors()[0]["type"] == "string_too_long":
            return raw, f"Titre de plus de {MAX_TITLE_LENGTH} caractères"
        return raw, "Titre vide"


def _allow_fields_up_to(size: int) -> None:
    """Relève la limite de taille d'une cellule du module csv jusqu'à `size` au plus, sans jamais la baisser.

    Une cellule ne peut pas dépasser le fichier qui la contient, et `size` est la taille d'un fichier
    déjà borné par `TAG_SUGGEST_BATCH_MAX_BYTES` : une cellule géante devient ainsi un titre trop long
    (erreur sur sa ligne) au lieu d'un `csv.Error`.
    """
    with _field_limit_lock:
        if csv.field_size_limit() < size:
            csv.field_size_limit(size)


class InvalidBatchFile(ValueError):
    """Le fichier n'est pas un CSV de titres exploitable (le message est renvoyé au client)."""


class BatchTooLarge(ValueError):
    """Le fichier dépasse une limite (taille ou nombre de lignes) : le message est renvoyé au client (413)."""


def read_titles(content: bytes, max_rows: int | None = None) -> list[str | None]:
    """Valeurs brutes de la colonne `title`, une par ligne de données (None si la ligne est trop courte).

    Une ligne vide compte comme une ligne de titre vide, pour que `row` suive le fichier ; les lignes
    vides à la fin du fichier sont ignorées. Lève `BatchTooLarge` au-delà de `max_rows` lignes, et
    `InvalidBatchFile` si le fichier est vide, n'est pas
    en UTF-8 ou n'a pas de colonne `title`.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InvalidBatchFile("Le fichier doit être encodé en UTF-8 (avec ou sans BOM).") from None
    if not text.strip():
        raise InvalidBatchFile("Le fichier est vide : un en-tête avec une colonne `title` est attendu.")
    _allow_fields_up_to(len(text))
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=detect_delimiter(text.splitlines()[0]))
    try:
        header = next(reader)
    except csv.Error as error:
        raise InvalidBatchFile(f"Le fichier n'est pas un CSV lisible : {error}") from None
    if "title" not in header:
        found = ", ".join(header)
        raise InvalidBatchFile(f"Colonne `title` absente de l'en-tête (colonnes trouvées : {found}).")
    index = header.index("title")
    try:
        rows = list(reader)
    except csv.Error as error:
        raise InvalidBatchFile(f"Le fichier n'est pas un CSV lisible : {error}") from None
    while rows and not rows[-1]:
        rows.pop()
    if max_rows is not None and len(rows) > max_rows:
        raise BatchTooLarge(f"Trop de lignes : {max_rows} lignes de données au maximum.")
    return [("" if not row else row[index] if index < len(row) else None) for row in rows]
