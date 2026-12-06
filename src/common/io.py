import json
import os
import tempfile
from pathlib import Path


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def serialize_json(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2)
        + "\n"
    ).encode("utf-8")


def save_json_exclusive(path, data):
    """
    Publier un JSON complet sans jamais remplacer une archive existante.

    Écriture dans un fichier temporaire, puis lien dur exclusif.
    Une réexécution identique est acceptée ; une divergence est rejetée.
    """
    path = Path(path)
    content = serialize_json(data)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        try:
            os.link(temporary_path, path)
            return "created"
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(
                    f"Archive existante différente : {path}"
                )
            return "unchanged"
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_json_atomic(path, data, *, overwrite=False):
    """
    Écriture via fichier temporaire puis remplacement atomique.

    Le remplacement d'un fichier existant exige overwrite=True.
    Réservé aux sorties modifiables, jamais aux archives gelées.
    """
    path = Path(path)
    content = serialize_json(data)

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Remplacement non autorisé : {path}"
        )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        if overwrite:
            os.replace(temporary_path, path)
        else:
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                raise FileExistsError(
                    f"Fichier créé entre-temps : {path}"
                )
            temporary_path.unlink()
            temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return "created_or_replaced" if overwrite else "created"
