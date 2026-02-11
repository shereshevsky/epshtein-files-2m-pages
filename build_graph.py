"""
Knowledge Graph Builder  (v3 — with graph-level deduplication)
===============================================================

Pipeline: read → extract → deduplicate → build graph → export

v3 improvements:
  - Post-extraction dedup pass merges OCR variant Person nodes
    (e.g. "Jes Staley A", "Jes Staley Ae.", "Jes Staley" → single node)
  - LegalCase normalization (truncated case numbers merged)
  - Edges are rewired to canonical nodes before graph insertion
  - Dedup stats printed for transparency
"""

import csv
import sys
import json
import os
import re
import time
from collections import defaultdict, Counter
from difflib import SequenceMatcher

import networkx as nx

sys.path.insert(0, os.path.dirname(__file__))
from schema import NodeType, EdgeType
from extractors import process_document, classify_document, DocType, _ALIAS_MAP, _ROLE_MAP

csv.field_size_limit(sys.maxsize)

DATA_FILE = os.path.join(os.path.dirname(__file__), "EPS_FILES_20K_NOV2025.txt")
OUTPUT_DIR = os.path.dirname(__file__)


# ── Deduplication engine ────────────────────────────────────────────────

class EntityDeduplicator:
    """
    Merges duplicate entity nodes that the extractor missed.
    Works on the collected (type, name, props) triples BEFORE graph insertion.

    Strategy per node type:
      Person:     fuzzy name matching + OCR suffix stripping
      LegalCase:  prefix matching (truncated case nums → full)
      Org/Loc:    already clean from dictionary lookup — no-op
    """

    def __init__(self):
        # canonical_key → canonical name  (for each node type)
        self._person_canon: dict[str, str] = {}   # lowered name → chosen canonical
        self._case_canon: dict[str, str] = {}
        self._merge_log: list[tuple[str, str]] = []  # (variant, canonical)

    # ── Person dedup ────────────────────────────────────────────────

    @staticmethod
    def _strip_ocr_suffix(name: str) -> str:
        """Remove trailing OCR garbage that slipped past the extractor.
        Runs iteratively to peel off multiple layers of junk.
        Examples: 'Jes Staley Ae.' → 'Jes Staley'
                  'Sultan Bin Sulayer Oo' → 'Sultan Bin Sulayer'
                  'Jonathan Farkasiiii' → 'Jonathan Farkas'
                  'Melanie Spinella Se' → 'Melanie Spinella'
                  'Landon Iii' → 'Landon'
        """
        cleaned = name.strip()
        for _ in range(4):  # max 4 iterations to peel off layers
            prev = cleaned
            # Strip trailing 1-3 char uppercase/mixed junk after a space
            cleaned = re.sub(r'\s+[A-Z][a-z]{0,2}\.?\s*$', '', cleaned).strip()
            # Strip trailing repeated chars (OCR stutter): 'Farkasiiii' → 'Farkas'
            cleaned = re.sub(r'(.)\1{2,}$', r'\1', cleaned)
            # Strip trailing colon, period, pipe, quote
            cleaned = re.sub(r'[\.:|\'\"]$', '', cleaned).strip()
            # Strip trailing digit+letter combos (e.g. "Nancy C2 In" → "Nancy")
            cleaned = re.sub(r'\s+[A-Z]\d+\s*\w*$', '', cleaned).strip()
            if cleaned == prev:
                break
        return cleaned

    def _pick_canonical_person(self, names: list[str]) -> str:
        """From a cluster of variant names, pick the best canonical form.
        Strategy:
          1. If any variant maps to a known canonical in _ALIAS_MAP, use that
          2. Clean ALL variants with _strip_ocr_suffix to remove trailing junk
          3. Score cleaned forms: penalize short trailing words, digits, repeated
             chars; prefer fuller names with high alpha ratio
        """
        # 1. Check if any variant (raw or cleaned) resolves to a known canonical
        for n in names:
            key = n.lower().strip()
            if key in _ALIAS_MAP:
                return _ALIAS_MAP[key]
            # Also check the cleaned form
            cleaned_key = self._strip_ocr_suffix(n).lower().strip()
            if cleaned_key != key and cleaned_key in _ALIAS_MAP:
                return _ALIAS_MAP[cleaned_key]

        # Check partial alias match (e.g. "landon thomas" in "landon thomas iii")
        for n in names:
            key = n.lower().strip()
            for alias, canon in _ALIAS_MAP.items():
                if len(alias) > 4 and alias in key:
                    return canon

        # 2. Build a set of cleaned candidates (deduped)
        cleaned_candidates = []
        for n in names:
            cleaned = self._strip_ocr_suffix(n)
            if len(cleaned) >= 3:
                cleaned_candidates.append(cleaned)
        # Deduplicate while preserving order
        seen = set()
        unique_cleaned = []
        for c in cleaned_candidates:
            if c not in seen:
                seen.add(c)
                unique_cleaned.append(c)
        if not unique_cleaned:
            unique_cleaned = names  # fallback to raw names

        # 3. Score candidates
        def score(n):
            words = n.split()
            penalties = 0

            # Heavy penalty for last word being 1-2 chars (likely OCR junk)
            if len(words) > 1 and len(words[-1]) <= 2:
                penalties -= 100

            # Penalty for repeated chars (OCR stutter)
            if re.search(r'(.)\1{2,}', n):
                penalties -= 100

            # Penalty for digits
            digit_count = sum(1 for c in n if c.isdigit())
            penalties -= digit_count * 10

            # Penalty for non-alpha/non-standard chars
            non_alpha = sum(1 for c in n if not c.isalpha()
                           and c not in (' ', '.', '-', "'", ','))
            penalties -= non_alpha * 5

            # Bonus for more words (fuller names)
            word_bonus = min(len(words), 4) * 10

            # Bonus for clean alpha ratio
            alpha_chars = sum(1 for c in n if c.isalpha())
            alpha_ratio = alpha_chars / max(len(n), 1)

            # Tiebreaker: prefer longer names (more complete) — small weight
            return (penalties + word_bonus + alpha_ratio * 10, len(n))

        return max(unique_cleaned, key=score)

    @staticmethod
    def _is_safe_substring_merge(short: str, long: str) -> bool:
        """Only merge via substring if the short form covers most of the long
        form (>75%), preventing 'david' from swallowing 'david boies'.
        Also requires that the long form starts with the short form (prefix match)
        to avoid middle-of-word collisions."""
        if len(short) < 6:
            return False
        coverage = len(short) / len(long)
        if coverage < 0.75:
            return False
        # Must be a prefix (case-insensitive)
        if not long.startswith(short):
            return False
        return True

    def build_person_index(self, person_names: set[str]):
        """Build the dedup index from all person names seen in the corpus."""
        names = sorted(person_names)
        # First pass: strip OCR suffixes to get "base" forms
        base_to_variants: dict[str, list[str]] = defaultdict(list)
        for name in names:
            base = self._strip_ocr_suffix(name)
            base_to_variants[base.lower()].append(name)

        # Second pass: merge bases that are fuzzy-similar
        bases = sorted(base_to_variants.keys())
        used = set()
        clusters: list[list[str]] = []

        for i, a in enumerate(bases):
            if a in used:
                continue
            cluster_bases = [a]
            for j in range(i + 1, len(bases)):
                b = bases[j]
                if b in used:
                    continue
                # Check substring containment — SAFE version
                # Only merge if the shorter name covers >75% of the longer
                # and is a prefix (e.g. "Jes Staley" ⊂ "Jes Staley Ae" → OK,
                # but "David" ⊂ "David Boies" → NOT OK, only 38% coverage)
                if len(a) > 5 and len(b) > 5:
                    short, long = (a, b) if len(a) <= len(b) else (b, a)
                    if self._is_safe_substring_merge(short, long):
                        cluster_bases.append(b)
                        used.add(b)
                        continue
                # Check fuzzy similarity — higher threshold for safety
                if len(a) > 5 and len(b) > 5:
                    ratio = SequenceMatcher(None, a, b).ratio()
                    if ratio > 0.85:
                        cluster_bases.append(b)
                        used.add(b)
            used.add(a)

            # Expand bases → all original variants
            all_variants = []
            for base in cluster_bases:
                all_variants.extend(base_to_variants[base])
            all_variants = list(set(all_variants))

            if len(all_variants) > 1:
                clusters.append(all_variants)

            # Pick canonical
            canonical = self._pick_canonical_person(all_variants)
            for variant in all_variants:
                self._person_canon[variant] = canonical
                if variant != canonical:
                    self._merge_log.append((variant, canonical))

        # Single-name entries (no cluster) map to themselves
        for name in names:
            if name not in self._person_canon:
                self._person_canon[name] = name

        return clusters

    # Explicit blocklist of non-person strings that slip through extraction
    _NOISE_BLOCKLIST = {
        # Email/system artifacts
        "attachments", "forwarded message", "undisclosed recipients",
        "multiple senders", "importance", "privileged", "privileged - redacted",
        "dl-press snapshot", "middle east update", "raw story overnight",
        "quora digest", "thanks darren", "plenty of innuendo",
        # Organizations
        "asmallworld", "atlantic council", "how to academy",
        "intelligence squared", "jokeland", "rossacuity",
        "dangene and jennie enterprise", "dangene and jennie enterpris",
        # Garbled/system strings
        "je gmail", "je vacation", "jeeitunes", "jes: barclays",
        "momminnemummin", "iabory", "scottstalfilh", "us gio",
        "oi at", "forwarded message", "kensington?",
        "ainbanklaw", "ainbanklaw info",
        "marc.kensington", "manuela - mega partners",
        "jabor y. inewei", "jabor",
        "jonathan 'areca", "jonathan areca", "jonathan \u2018areca",
        "jonathan \u2019areca",
        # Generic single first names (too ambiguous to be useful)
        "anthony", "stephanie", "thomas", "steven", "richard",
        "michael", "amanda", "caroline", "lorraine", "darren",
        "joseph", "heather", "brad", "jack", "kathy", "eric",
        "lawrence", "labor", "browning", "lehane", "maskin",
        "shaher", "eliopoulos", "staley",
    }

    @staticmethod
    def is_noise_person(name: str) -> bool:
        """Final noise gate: reject person names that are clearly not real names.
        Catches residual garbage that survived the extractor's filters."""
        low = name.lower().strip()

        # Explicit blocklist
        if low in EntityDeduplicator._NOISE_BLOCKLIST:
            return True

        # Too short to be a real name
        if len(name) < 4:
            return True
        # Single word and < 6 chars (e.g. "Jee", "Jeel")
        if ' ' not in name and len(name) < 6:
            return True
        # Contains digit sequences (e.g. "Nancy C2 In", "Lando 1")
        if re.search(r'\d', name):
            return True
        # More than 3 consecutive identical chars (OCR stutter)
        if re.search(r'(.)\1{3,}', name):
            return True
        # Starts with pipe (OCR artifact)
        if name.startswith('|') or name.startswith('. '):
            return True
        # Contains colon (email headers, system artifacts)
        if ':' in name:
            return True
        # Contains " — " (email header fragments like "Importance: — High")
        if '—' in name or ' - ' in name:
            return True
        # Contains forward slash (merged entities like "Sam/Walli")
        if '/' in name:
            return True
        # All uppercase single letters with spaces (e.g. "J Jep")
        words = name.split()
        single_letter_words = sum(1 for w in words if len(w) == 1)
        if single_letter_words > 0 and len(words) <= 2 and len(name) < 8:
            return True
        # 3+ words where any word is just 1 char (e.g. "Jean.Huguen I: Lesley Gott")
        if len(words) >= 4:
            return True
        # Mostly non-alpha characters
        alpha = sum(1 for c in name if c.isalpha())
        if alpha / max(len(name), 1) < 0.7:
            return True
        # Trailing question mark, quotes, or other punctuation
        if name[-1] in '?\"\'\u2019\u201d':
            return True
        # Leading punctuation (apostrophe, pipe)
        if name[0] in "'|\u2018\u2019":
            return True
        return False

    # ── LegalCase dedup ─────────────────────────────────────────────

    def build_case_index(self, case_names: set[str]):
        """Merge truncated case numbers into their full forms.
        E.g. 'Case 1:19-cv-033' and 'Case 1:19-cv-0337' → 'Case 1:19-cv-03377'
        """
        cases = sorted(case_names, key=lambda x: -len(x))  # longest first
        for case in cases:
            if case not in self._case_canon:
                self._case_canon[case] = case
            # Check if shorter cases are prefixes of this one
            for other in case_names:
                if other != case and case.startswith(other):
                    self._case_canon[other] = case
                    self._merge_log.append((other, case))
                elif other != case and other.startswith(case):
                    # 'case' is a prefix of 'other' — other is the longer form
                    if self._case_canon.get(case) == case:
                        self._case_canon[case] = other
                        self._merge_log.append((case, other))

    # ── Post-dedup canonical cleanup ────────────────────────────────

    # Manual overrides for canonicals that the algorithm gets wrong
    _CANONICAL_OVERRIDES = {
        # OCR garbled names
        "jonathan farkasi": "Jonathan Farkas",
        "jonathan farkas": "Jonathan Farkas",
        "jonathan farkasiiii": "Jonathan Farkas",
        "jonathan farkailll": "Jonathan Farkas",
        "jonathan farkas|": "Jonathan Farkas",
        "jonathan farkail": "Jonathan Farkas",
        "jonathan farkaill": "Jonathan Farkas",
        "jonathan farkailll": "Jonathan Farkas",
        "joscha bachl": "Joscha Bach",
        "joscha bach": "Joscha Bach",
        "sultan bin sulayerr": "Sultan Bin Sulayer",
        "sultan bin sulayer": "Sultan Bin Sulayer",
        "mortimer zuckernan": "Mortimer Zuckerman",
        "philip katka'": "Philip Kafka",
        "philip katka": "Philip Kafka",
        "peter aldhousl": "Peter Aldhouse",
        "thorbjgn jagiand": "Thorbjorn Jagland",
        "thorbjpn jagland": "Thorbjorn Jagland",
        "il denyse sabagh": "Denyse Sabagh",
        "bs stern": "B.S. Stern",
        "b.s. stern": "B.S. Stern",
        "terry kafks": "Terry Kafka",
        "mariana ldikowska": "Mariana Idikowska",
        "jonathan 'areca": "Jonathan Areca",
        "jacoby, craig\"": "Craig Jacoby",
        "jacoby, craig": "Craig Jacoby",
        # Inverted name forms → standard
        "karp, grad": "Brad S. Karp",
        "karp, brad": "Brad S. Karp",
        "morris, paul": "Paul Morris",
        "nowak, martin": "Martin Nowak",
        "hill, james": "James Hill",
        "frost, danny": "Danny Frost",
        "haig, david": "David Haig",
        "lang, caroline": "Caroline Lang",
        "sullivan, john": "John Sullivan",
        "colom, olivier": "Olivier Colom",
        "ens, amanda": "Amanda Ens",
        "miller, michael": "Michael Miller",
        "el hachem johnny": "Johnny El Hachem",
        # Merge aliases
        "joichi": "Joi Ito",
        "mike sitrick": "Michael S. Sitrick",
        "michael s. sitrick": "Michael S. Sitrick",
        "robert lawrence kuhn": "Robert Kuhn",
        "robert kuhn": "Robert Kuhn",
        "el hadji amadou sall": "El Hadji Amadou Sall",
        "jr stambaugh": "Scott Stambaugh",
        # Additional OCR garble fixes
        "thorbjgn jagland": "Thorbjorn Jagland",
        "steven preiffer": "Steven Pfeiffer",
        "steven pfeiffer": "Steven Pfeiffer",
        "philip katka\u2019": "Philip Kafka",   # curly apostrophe variant
        "tonja haddad coleman": "Torla Haddad Coleman",
        "jacoby, craig\u201d": "Craig Jacoby",  # curly quote variant
    }

    def _apply_canonical_overrides(self):
        """Fix known-bad canonicals from a manual override table."""
        fixed = 0
        for name, canonical in self._person_canon.items():
            low = canonical.lower()
            if low in self._CANONICAL_OVERRIDES:
                corrected = self._CANONICAL_OVERRIDES[low]
                if corrected != canonical:
                    self._person_canon[name] = corrected
                    fixed += 1
        return fixed

    def _merge_first_name_only_nodes(self):
        """Merge orphaned first-name-only nodes into their full-name counterparts.
        E.g. if both 'Landon' and 'Landon Thomas Jr.' exist, merge 'Landon' → 'Landon Thomas Jr.'
        Also merge 'Staley' → 'Jes Staley', 'Joichi' → 'Joi Ito', etc.
        """
        # Collect all current canonical names
        canonical_set = set(self._person_canon.values())
        # Build first-name → full-name map (only multi-word canonicals)
        first_to_full: dict[str, list[str]] = defaultdict(list)
        last_to_full: dict[str, list[str]] = defaultdict(list)
        for canon in canonical_set:
            words = canon.split()
            if len(words) >= 2:
                first_to_full[words[0].lower()].append(canon)
                last_to_full[words[-1].lower().rstrip('.')].append(canon)

        merged = 0
        for name, canonical in list(self._person_canon.items()):
            canon_low = canonical.lower()
            # If canonical is a single word (first or last name only)
            if ' ' not in canonical and len(canonical) >= 4:
                # Check first name matches
                first_matches = first_to_full.get(canon_low, [])
                # Check last name matches
                last_matches = last_to_full.get(canon_low, [])
                # Combine and deduplicate, filter out self
                all_matches = list(set(first_matches + last_matches))
                all_matches = [m for m in all_matches if m != canonical]

                if len(all_matches) == 1:
                    # Exactly one match → safe to merge
                    self._person_canon[name] = all_matches[0]
                    merged += 1
                elif len(all_matches) > 1:
                    # Multiple matches → try first-name only (more specific)
                    if len(first_matches) == 1 and first_matches[0] != canonical:
                        self._person_canon[name] = first_matches[0]
                        merged += 1

        # Second pass: merge "Last, First" → "First Last" duplicates
        # that weren't caught by overrides
        canon_by_lower = {}
        for canon in set(self._person_canon.values()):
            canon_by_lower[canon.lower()] = canon

        for name, canonical in list(self._person_canon.items()):
            if ',' in canonical:
                parts = [p.strip() for p in canonical.split(',', 1)]
                if len(parts) == 2 and parts[0] and parts[1]:
                    flipped = f"{parts[1]} {parts[0]}"
                    flipped_low = flipped.lower()
                    if flipped_low in canon_by_lower:
                        self._person_canon[name] = canon_by_lower[flipped_low]
                        merged += 1

        return merged

    # ── Resolve ─────────────────────────────────────────────────────

    def resolve(self, node_type: str, name: str) -> str:
        """Return the canonical name for a given entity."""
        if node_type == "Person":
            return self._person_canon.get(name, name)
        if node_type == "LegalCase":
            return self._case_canon.get(name, name)
        return name  # Org / Location / Document — pass through

    def print_report(self):
        person_merges = [(v, c) for v, c in self._merge_log
                         if v in self._person_canon or True]
        case_merges = [(v, c) for v, c in self._merge_log
                       if v.startswith("Case")]
        p_merges = [m for m in self._merge_log if not m[0].startswith("Case")]

        print(f"\n  Dedup: {len(p_merges)} person variants merged")
        print(f"  Dedup: {len(case_merges)} case number variants merged")

        # Show sample merges
        shown = set()
        for variant, canonical in sorted(p_merges, key=lambda x: x[1]):
            if canonical not in shown:
                variants_for = [v for v, c in p_merges if c == canonical]
                if len(variants_for) <= 8:
                    print(f"    {variants_for} → {canonical}")
                else:
                    print(f"    [{len(variants_for)} variants] → {canonical}")
                shown.add(canonical)
            if len(shown) > 40:
                print(f"    ... and {len(set(c for _, c in p_merges)) - len(shown)} more canonical groups")
                break


# ── Main build ──────────────────────────────────────────────────────────

def build_graph():
    """Main pipeline: read → extract → deduplicate → build graph → export."""

    print("=" * 70)
    print("  EPSTEIN FILES KNOWLEDGE GRAPH BUILDER  (v3 — with dedup)")
    print("=" * 70)

    # ── Phase 1: Extract all entities and relations ─────────────────
    t0 = time.time()
    doc_count = 0
    doc_type_counts = Counter()
    all_entities = []   # list of (entity, doc_index)
    all_relations = []  # list of relation objects
    errors = 0

    print(f"\n  Phase 1: Extracting entities from {DATA_FILE}...")
    with open(DATA_FILE, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) < 2:
                continue
            filename, text = row[0], row[1]
            doc_count += 1

            if doc_count % 5000 == 0:
                elapsed = time.time() - t0
                print(f"    {doc_count} docs in {elapsed:.1f}s "
                      f"({doc_count/elapsed:.0f} docs/s)")

            try:
                doc_type = classify_document(filename, text)
                doc_type_counts[doc_type.value] += 1
                entities, relations = process_document(filename, text)
                all_entities.extend(entities)
                all_relations.extend(relations)
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"    ERROR on {filename}: {e}")

    t1 = time.time()
    print(f"    Done: {doc_count} docs, {len(all_entities)} raw entities, "
          f"{len(all_relations)} raw relations ({t1-t0:.1f}s)")

    # ── Phase 2: Build dedup index ──────────────────────────────────
    print(f"\n  Phase 2: Deduplicating entities...")

    dedup = EntityDeduplicator()

    # Collect all unique names per type
    person_names = set()
    case_names = set()
    for ent in all_entities:
        if ent.entity_type == NodeType.PERSON:
            person_names.add(ent.name)
        elif ent.entity_type == NodeType.LEGAL_CASE:
            case_names.add(ent.name)

    person_clusters = dedup.build_person_index(person_names)
    dedup.build_case_index(case_names)

    # Post-dedup cleanup passes
    overrides_fixed = dedup._apply_canonical_overrides()
    firstname_merged = dedup._merge_first_name_only_nodes()
    print(f"    Canonical overrides applied: {overrides_fixed}")
    print(f"    First-name-only merges: {firstname_merged}")

    dedup.print_report()

    unique_persons_before = len(person_names)
    unique_persons_after = len(set(dedup.resolve("Person", n) for n in person_names))
    unique_cases_before = len(case_names)
    unique_cases_after = len(set(dedup.resolve("LegalCase", n) for n in case_names))

    print(f"\n    Persons: {unique_persons_before} → {unique_persons_after} "
          f"({unique_persons_before - unique_persons_after} merged)")
    print(f"    Cases:   {unique_cases_before} → {unique_cases_after} "
          f"({unique_cases_before - unique_cases_after} merged)")

    # ── Phase 3: Build graph with deduped names ─────────────────────
    print(f"\n  Phase 3: Building graph...")

    G = nx.MultiDiGraph()
    seen_entities = {}
    edge_weights = defaultdict(int)
    entity_counts = Counter()
    relation_counts = Counter()

    noise_filtered = 0
    for ent in all_entities:
        # Resolve to canonical name
        canonical_name = dedup.resolve(ent.entity_type.value, ent.name)

        # Final noise gate for Person nodes
        if ent.entity_type == NodeType.PERSON and dedup.is_noise_person(canonical_name):
            noise_filtered += 1
            continue

        node_key = f"{ent.entity_type.value}::{canonical_name}"
        entity_counts[ent.entity_type.value] += 1

        if node_key not in seen_entities:
            seen_entities[node_key] = ent.properties.copy()
            G.add_node(node_key,
                       label=canonical_name,
                       node_type=ent.entity_type.value,
                       **{k: str(v) for k, v in ent.properties.items() if v})
        else:
            for k, v in ent.properties.items():
                if v and (k not in seen_entities[node_key] or
                          not seen_entities[node_key][k]):
                    seen_entities[node_key][k] = v
                    G.nodes[node_key][k] = str(v)

    print(f"    Noise-filtered {noise_filtered} garbage person mentions")

    for rel in all_relations:
        # Resolve both endpoints
        src_name = dedup.resolve(rel.source_type.value, rel.source_name)
        tgt_name = dedup.resolve(rel.target_type.value, rel.target_name)

        # Skip relations involving noise person nodes
        if rel.source_type == NodeType.PERSON and dedup.is_noise_person(src_name):
            continue
        if rel.target_type == NodeType.PERSON and dedup.is_noise_person(tgt_name):
            continue

        src_key = f"{rel.source_type.value}::{src_name}"
        tgt_key = f"{rel.target_type.value}::{tgt_name}"

        # Skip self-loops created by dedup merging
        if src_key == tgt_key:
            continue

        edge_key = (src_key, tgt_key, rel.edge_type.value)
        edge_weights[edge_key] += 1
        relation_counts[rel.edge_type.value] += 1

        if src_key in seen_entities and tgt_key in seen_entities:
            if rel.edge_type == EdgeType.ASSOCIATED_WITH:
                if edge_weights[edge_key] == 1:
                    G.add_edge(src_key, tgt_key,
                               edge_type=rel.edge_type.value, weight=1,
                               **{k: str(v) for k, v in rel.properties.items() if v})
            else:
                G.add_edge(src_key, tgt_key,
                           edge_type=rel.edge_type.value,
                           **{k: str(v) for k, v in rel.properties.items() if v})

    # Update ASSOCIATED_WITH weights
    for (src, tgt, etype), weight in edge_weights.items():
        if etype == EdgeType.ASSOCIATED_WITH.value and G.has_node(src) and G.has_node(tgt):
            for _, _, data in G.edges(src, data=True):
                if data.get("edge_type") == etype:
                    data["weight"] = weight
                    break

    elapsed = time.time() - t0
    print(f"\n    Graph built in {elapsed:.1f}s total")

    # ── Statistics ──────────────────────────────────────────────────
    stats = {
        "total_documents": doc_count,
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "processing_time_seconds": round(elapsed, 1),
        "document_types": dict(doc_type_counts.most_common()),
        "entity_type_counts": dict(entity_counts.most_common()),
        "relation_type_counts": dict(relation_counts.most_common()),
        "dedup_persons_merged": unique_persons_before - unique_persons_after,
        "dedup_cases_merged": unique_cases_before - unique_cases_after,
        "node_type_breakdown": {},
        "top_connected_persons": [],
        "top_mentioned_locations": [],
    }

    type_counts = Counter()
    for n, data in G.nodes(data=True):
        type_counts[data.get("node_type", "unknown")] += 1
    stats["node_type_breakdown"] = dict(type_counts.most_common())

    person_degrees = []
    for n, data in G.nodes(data=True):
        if data.get("node_type") == "Person":
            person_degrees.append((data.get("label", n), G.degree(n)))
    person_degrees.sort(key=lambda x: -x[1])
    stats["top_connected_persons"] = [
        {"name": name, "connections": deg} for name, deg in person_degrees[:30]
    ]

    loc_degrees = []
    for n, data in G.nodes(data=True):
        if data.get("node_type") == "Location":
            loc_degrees.append((data.get("label", n), G.degree(n)))
    loc_degrees.sort(key=lambda x: -x[1])
    stats["top_mentioned_locations"] = [
        {"name": name, "mentions": deg} for name, deg in loc_degrees[:15]
    ]

    print("\n" + "=" * 70)
    print("  GRAPH STATISTICS")
    print("=" * 70)
    print(f"  Nodes: {stats['total_nodes']}")
    print(f"  Edges: {stats['total_edges']}")
    print(f"\n  Node types:")
    for t, c in type_counts.most_common():
        print(f"    {t}: {c}")
    print(f"\n  Document types:")
    for t, c in doc_type_counts.most_common():
        print(f"    {t}: {c}")
    print(f"\n  Top 20 connected persons:")
    for item in stats["top_connected_persons"][:20]:
        print(f"    {item['name']:35s} {item['connections']:>5} connections")
    print(f"\n  Top locations:")
    for item in stats["top_mentioned_locations"][:10]:
        print(f"    {item['name']:35s} {item['mentions']:>5} mentions")

    # ── Exports ─────────────────────────────────────────────────────
    graphml_path = os.path.join(OUTPUT_DIR, "epstein_knowledge_graph.graphml")
    nx.write_graphml(G, graphml_path)
    print(f"\n  Saved GraphML: {graphml_path}")

    stats_path = os.path.join(OUTPUT_DIR, "epstein_graph_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved stats:   {stats_path}")

    export_csv(G, OUTPUT_DIR)
    create_visualization(G, OUTPUT_DIR, stats)

    print(f"\n{'=' * 70}")
    print("  ALL DONE")
    print(f"{'=' * 70}")

    return G, stats


def export_csv(G, output_dir):
    """Export nodes and edges as CSVs for Neo4j LOAD CSV."""
    nodes_path = os.path.join(output_dir, "nodes.csv")
    with open(nodes_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "label", "node_type", "role", "email",
                         "doc_type", "text_length"])
        for n, data in G.nodes(data=True):
            writer.writerow([
                n,
                data.get("label", ""),
                data.get("node_type", ""),
                data.get("role", ""),
                data.get("email", ""),
                data.get("doc_type", ""),
                data.get("text_length", ""),
            ])
    print(f"  Saved nodes CSV: {nodes_path}")

    edges_path = os.path.join(output_dir, "edges.csv")
    with open(edges_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "edge_type", "weight", "date",
                         "subject", "via"])
        for u, v, data in G.edges(data=True):
            writer.writerow([
                u, v,
                data.get("edge_type", ""),
                data.get("weight", 1),
                data.get("date", ""),
                data.get("subject", ""),
                data.get("via", ""),
            ])
    print(f"  Saved edges CSV: {edges_path}")


def create_visualization(G, output_dir, stats):
    """Create an interactive HTML visualization of the top entities."""
    try:
        from pyvis.network import Network
    except ImportError:
        print("  PyVis not available, skipping visualization")
        return

    interesting_nodes = set()
    for n, data in G.nodes(data=True):
        if data.get("node_type") in ("Person", "Location", "Organization", "LegalCase"):
            if G.degree(n) >= 5:
                interesting_nodes.add(n)

    if not interesting_nodes:
        print("  No high-degree nodes for visualization")
        return

    subG = G.subgraph(interesting_nodes).copy()

    simpleG = nx.DiGraph()
    for n, data in subG.nodes(data=True):
        simpleG.add_node(n, **data)
    edge_best = {}
    for u, v, data in subG.edges(data=True):
        key = (u, v)
        w = int(data.get("weight", 1))
        if key not in edge_best or w > edge_best[key][2]:
            edge_best[key] = (u, v, w, data)
    for (u, v), (_, _, w, data) in edge_best.items():
        simpleG.add_edge(u, v, **data)

    color_map = {
        "Person": "#e74c3c",
        "Location": "#3498db",
        "Organization": "#2ecc71",
        "LegalCase": "#f39c12",
    }

    net = Network(height="900px", width="100%", directed=True,
                  bgcolor="#1a1a2e", font_color="white")
    net.force_atlas_2based(gravity=-80, central_gravity=0.01,
                           spring_length=200, spring_strength=0.05)

    for n, data in simpleG.nodes(data=True):
        node_type = data.get("node_type", "")
        label = data.get("label", n.split("::")[-1])
        color = color_map.get(node_type, "#95a5a6")
        size = min(10 + simpleG.degree(n) * 2, 60)
        title = f"{node_type}: {label}\nConnections: {simpleG.degree(n)}"
        if data.get("role"):
            title += f"\nRole: {data['role']}"
        net.add_node(n, label=label, color=color, size=size, title=title)

    for u, v, data in simpleG.edges(data=True):
        edge_type = data.get("edge_type", "")
        weight = int(data.get("weight", 1))
        width = min(1 + weight * 0.3, 8)
        net.add_edge(u, v, title=edge_type, width=width,
                     color="#555555", arrows="to")

    viz_path = os.path.join(output_dir, "epstein_graph.html")
    net.save_graph(viz_path)
    print(f"  Saved interactive viz: {viz_path}")
    print(f"    ({simpleG.number_of_nodes()} nodes, "
          f"{simpleG.number_of_edges()} edges)")


if __name__ == "__main__":
    build_graph()
