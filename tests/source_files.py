"""Petits fichiers qui reproduisent le format des sources de données, pour les tests de préparation."""

from __future__ import annotations

LAB1_HEADER = "post_id,tag_name,tag_id,tag_position,title\n"
TEACHER_HEADER = "question;tag1;tag2;tag3;tag4;tag5\n"


def write_lab1(path, rows):
    """CSV du lab 1 : format long, une ligne par post et par tag."""
    path.write_text(LAB1_HEADER + "".join(f"{row}\n" for row in rows), encoding="utf-8")
    return path


def write_teacher(path, rows):
    """Fichier de l'enseignant : large, `;`, BOM UTF-8, sans identifiant."""
    path.write_text(TEACHER_HEADER + "".join(f"{row}\n" for row in rows), encoding="utf-8-sig")
    return path
