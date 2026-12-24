"""Optional noun category checks against the local WordNet 3.0 data files."""

from functools import lru_cache
from zipfile import ZipFile

from contrast_memory_eval import digest

ARCHIVE = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"


class NounTypes:
    def __init__(self, path):
        if digest(path) != ARCHIVE:
            raise ValueError("Expected original NLTK WordNet 3.0 archive")
        with ZipFile(path) as z:
            self.data = z.read("wordnet/data.noun")
            self.index = {}
            for line in z.read("wordnet/index.noun").splitlines():
                if not line or line.startswith(b" "):
                    continue
                fields = line.split()
                self.index[fields[0].decode("ascii")] = tuple(
                    map(int, fields[-int(fields[2]) :])
                )
        self.ancestors = lru_cache(maxsize=4096)(self._ancestors)

    def _ancestors(self, name):
        found = set()
        todo = list(self.index.get(name, ()))
        while todo:
            offset = todo.pop()
            if offset in found:
                continue
            found.add(offset)
            parts = (
                self.data[offset : self.data.index(b"\n", offset)]
                .split(b"|")[0]
                .split()
            )
            if int(parts[0]) != offset:
                raise ValueError("Invalid noun record")
            j = 4 + 2 * int(parts[3], 16)
            for i in range(int(parts[j])):
                tag, target, pos, _ = parts[j + 1 + 4 * i : j + 5 + 4 * i]
                if tag in (b"@", b"@i") and pos == b"n":
                    todo.append(int(target))
        return frozenset(found)

    def member(self, words, category):
        """Evidence of a possible category. Polysemous words can match multiple classes."""
        target = self.index.get("_".join(category))
        if not target:
            return None
        for start in range(len(words)):
            ancestors = self.ancestors("_".join(words[start:]))
            if ancestors:
                return not ancestors.isdisjoint(target)
        return None
