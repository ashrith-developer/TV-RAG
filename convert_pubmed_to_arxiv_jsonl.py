import json
from pathlib import Path


def clean_text(value):
    if value is None:
        return ""
    text = str(value).replace("\n", " ").replace("\r", " ").strip()
    return " ".join(text.split())


def join_list_text(items):
    if not isinstance(items, list):
        return clean_text(items)
    parts = [clean_text(x) for x in items if clean_text(x)]
    return " ".join(parts).strip()


def pick_title(record):
    section_names = record.get("section_names") or []
    article_text = record.get("article_text") or []
    if isinstance(section_names, list) and isinstance(article_text, list):
        for idx, section in enumerate(section_names):
            if "title" in str(section).lower() and idx < len(article_text):
                candidate = clean_text(article_text[idx])
                if candidate:
                    return candidate[:300]

    abstract_text = record.get("abstract_text") or []
    if isinstance(abstract_text, list):
        for chunk in abstract_text:
            candidate = clean_text(chunk)
            if candidate:
                return candidate[:300]

    first_para = ""
    if isinstance(article_text, list) and article_text:
        first_para = clean_text(article_text[0])
    return (first_para[:300] if first_para else "Untitled PubMed Article")


def pick_abstract(record):
    abstract = join_list_text(record.get("abstract_text") or [])
    if abstract:
        return abstract

    article = join_list_text(record.get("article_text") or [])
    if article:
        return article[:4000]

    return ""


def convert(pubmed_dir: Path, output_file: Path):
    input_files = ["train.txt", "val.txt", "test.txt"]
    total_written = 0

    with output_file.open("w", encoding="utf-8") as out:
        for name in input_files:
            src = pubmed_dir / name
            if not src.exists():
                continue

            with src.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    out_record = {
                        "id": clean_text(record.get("article_id")),
                        "title": pick_title(record),
                        "abstract": pick_abstract(record),
                        "source": "pubmed-dataset",
                    }

                    if not out_record["id"] or not out_record["abstract"]:
                        continue

                    out.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                    total_written += 1

    return total_written


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    pubmed_dir = project_root / "pubmed-dataset"
    output_file = project_root / "pubmed-metadata-oai-snapshot.json"
    count = convert(pubmed_dir, output_file)
    print(f"Done. Wrote {count} records to: {output_file}")
