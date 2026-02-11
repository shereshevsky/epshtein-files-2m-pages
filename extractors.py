"""
Entity & Relationship Extractors  (v2 — quality-improved)
==========================================================

Improvements over v1 based on quality audit of 908 Person nodes:
  1. OCR noise filter    — strips pipe chars, garbled suffixes, trailing brackets
  2. Fuzzy dedup         — merges "Boris Nikcic/Nikclic/Nikoli" → Boris Nikolic
  3. Expanded known list — 30+ new high-profile persons found in coverage audit
  4. Structural filter   — rejects dates, sentences, email headers as names
  5. iMessage parser     — new doc type covering ~1 024 iMessage dumps
  6. News/book/financial — 3 new doc-type classifiers for the "other" bucket
  7. Deeper text scan    — scans 5 000 chars (up from 2 000) for body mentions
  8. Smarter cleaning    — handles OCR pipe-for-l and !-for-l substitutions
"""

import re
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from schema import NodeType, EdgeType, DocType, PersonRole


# ── Known entities  ─────────────────────────────────────────────────────

KNOWN_PERSONS = {
    # ── Principals ──
    "jeffrey epstein": {"canonical": "Jeffrey Epstein", "role": PersonRole.PRINCIPAL,
                        "aliases": ["jeffrey e.", "jeff epstein", "je", "j epstein",
                                    "epstein jeffrey", "jefffrey epstein", "epstein",
                                    "e. jeffrey", "jeffrey e"]},
    "ghislaine maxwell": {"canonical": "Ghislaine Maxwell", "role": PersonRole.PRINCIPAL,
                          "aliases": ["maxwell", "g. maxwell", "gm", "6 maxwe lt",
                                      "the socialite"]},
    # ── Inner circle / Associates ──
    "lesley groff": {"canonical": "Lesley Groff", "role": PersonRole.ASSOCIATE,
                     "aliases": ["lhs", "leslie groff", "lhsoffice"]},
    "sarah kellen": {"canonical": "Sarah Kellen", "role": PersonRole.ASSOCIATE,
                     "aliases": ["s. kellen", "sarah kensington"]},
    "nadia marcinkova": {"canonical": "Nadia Marcinkova", "role": PersonRole.ASSOCIATE,
                         "aliases": ["marcinkova"]},
    "adriana ross": {"canonical": "Adriana Ross", "role": PersonRole.ASSOCIATE,
                     "aliases": ["ross, adriana"]},
    "jean-luc brunel": {"canonical": "Jean-Luc Brunel", "role": PersonRole.ASSOCIATE,
                        "aliases": ["brunel", "jean luc brunel"]},
    # ── Lawyers / Legal ──
    "alan dershowitz": {"canonical": "Alan Dershowitz", "role": PersonRole.LAWYER,
                        "aliases": ["dershowitz", "a. dershowitz", "alan m. dershowitz",
                                    "dersh", "alan m. dersh wits"]},
    "martin weinberg": {"canonical": "Martin G. Weinberg", "role": PersonRole.LAWYER,
                        "aliases": ["martin g. weinberg", "weinberg"]},
    "reid weingarten": {"canonical": "Reid Weingarten", "role": PersonRole.LAWYER,
                        "aliases": ["weingarten, reid", "weingarten"]},
    "kathy ruemmler": {"canonical": "Kathy Ruemmler", "role": PersonRole.LAWYER,
                       "aliases": ["ruemmler", "kathy ruemm|er", "kathy ruernm|er"]},
    "darren indyke": {"canonical": "Darren Indyke", "role": PersonRole.LAWYER,
                      "aliases": ["indyke", "darren indyk", "darren indykc",
                                  "darren lndyke", "dkiesq"]},
    "brad edwards": {"canonical": "Brad Edwards", "role": PersonRole.LAWYER,
                     "aliases": ["edwards"]},
    "laura menninger": {"canonical": "Laura Menninger", "role": PersonRole.LAWYER,
                        "aliases": ["menninger"]},
    "ken starr": {"canonical": "Ken Starr", "role": PersonRole.LAWYER,
                  "aliases": ["kenneth starr", "starr"]},
    "roy black": {"canonical": "Roy Black", "role": PersonRole.LAWYER,
                  "aliases": ["roy black ay"]},
    "david boies": {"canonical": "David Boies", "role": PersonRole.LAWYER,
                    "aliases": ["boies", "david boies2"]},
    "jack goldberg": {"canonical": "Jack Goldberg", "role": PersonRole.LAWYER,
                      "aliases": ["goldberg"]},
    # ── Contacts / High-profile ──
    "steve bannon": {"canonical": "Steve Bannon", "role": PersonRole.ASSOCIATE,
                     "aliases": ["bannon", "steve bannor"]},
    "michael wolff": {"canonical": "Michael Wolff", "role": PersonRole.ASSOCIATE,
                      "aliases": ["wolff", "michael wott", "michael wo!",
                                  "miche! woltt", "miche! wolt"]},
    "larry summers": {"canonical": "Larry Summers", "role": PersonRole.ASSOCIATE,
                      "aliases": ["summers", "lawrence summers"]},
    "lawrence krauss": {"canonical": "Lawrence Krauss", "role": PersonRole.ASSOCIATE,
                        "aliases": ["krauss"]},
    "joi ito": {"canonical": "Joi Ito", "role": PersonRole.ASSOCIATE,
                "aliases": ["joichi ito", "joichi (joi) ito"]},
    "boris nikolic": {"canonical": "Boris Nikolic", "role": PersonRole.ASSOCIATE,
                      "aliases": ["nikolic", "boris nikcic", "boris nikclic",
                                  "boris niki", "boris nikoli", "boris niko"]},
    "deepak chopra": {"canonical": "Deepak Chopra", "role": PersonRole.ASSOCIATE,
                      "aliases": ["chopra"]},
    "robert kuhn": {"canonical": "Robert Kuhn", "role": PersonRole.ASSOCIATE,
                    "aliases": ["kuhn"]},
    "richard kahn": {"canonical": "Richard Kahn", "role": PersonRole.ASSOCIATE,
                     "aliases": ["kahn", "richard kahr"]},
    "landon thomas": {"canonical": "Landon Thomas Jr.", "role": PersonRole.ASSOCIATE,
                      "aliases": ["thomas jr., landon", "landon thomas jr."]},
    "nicholas ribis": {"canonical": "Nicholas Ribis", "role": PersonRole.ASSOCIATE,
                       "aliases": ["ribis"]},
    "larry visoski": {"canonical": "Larry Visoski", "role": PersonRole.ASSOCIATE,
                      "aliases": ["visoski", "capt. visoski"]},
    "peggy siegal": {"canonical": "Peggy Siegal", "role": PersonRole.ASSOCIATE,
                     "aliases": ["siegal", "peggy sica!"]},
    "lisa new": {"canonical": "Lisa New", "role": PersonRole.ASSOCIATE, "aliases": []},
    "faith kates": {"canonical": "Faith Kates", "role": PersonRole.ASSOCIATE, "aliases": []},
    "paul krassner": {"canonical": "Paul Krassner", "role": PersonRole.ASSOCIATE,
                      "aliases": ["krassner"]},
    "tyler shears": {"canonical": "Tyler Shears", "role": PersonRole.ASSOCIATE,
                     "aliases": ["shears"]},
    "jessica cadwell": {"canonical": "Jessica Cadwell", "role": PersonRole.ASSOCIATE,
                        "aliases": ["cadwell"]},
    # ── NEW: Discovered via coverage audit ──
    "bill gates": {"canonical": "Bill Gates", "role": PersonRole.ASSOCIATE,
                   "aliases": ["gates"]},
    "woody allen": {"canonical": "Woody Allen", "role": PersonRole.ASSOCIATE,
                    "aliases": ["allen"]},
    "noam chomsky": {"canonical": "Noam Chomsky", "role": PersonRole.ASSOCIATE,
                     "aliases": ["chomsky"]},
    "leon black": {"canonical": "Leon Black", "role": PersonRole.ASSOCIATE,
                   "aliases": ["black"]},
    "ehud barak": {"canonical": "Ehud Barak", "role": PersonRole.ASSOCIATE,
                   "aliases": ["barak"]},
    "tom barrack": {"canonical": "Tom Barrack", "role": PersonRole.ASSOCIATE,
                    "aliases": ["barrack"]},
    "steven pinker": {"canonical": "Steven Pinker", "role": PersonRole.ASSOCIATE,
                      "aliases": ["pinker"]},
    "les wexner": {"canonical": "Les Wexner", "role": PersonRole.ASSOCIATE,
                   "aliases": ["leslie wexner", "wexner"]},
    "glenn dubin": {"canonical": "Glenn Dubin", "role": PersonRole.ASSOCIATE,
                    "aliases": ["dubin"]},
    "eva dubin": {"canonical": "Eva Dubin", "role": PersonRole.ASSOCIATE, "aliases": []},
    "kevin spacey": {"canonical": "Kevin Spacey", "role": PersonRole.ASSOCIATE,
                     "aliases": ["spacey"]},
    "katie couric": {"canonical": "Katie Couric", "role": PersonRole.ASSOCIATE,
                     "aliases": ["couric"]},
    "george stephanopoulos": {"canonical": "George Stephanopoulos", "role": PersonRole.ASSOCIATE,
                              "aliases": ["stephanopoulos"]},
    "marvin minsky": {"canonical": "Marvin Minsky", "role": PersonRole.ASSOCIATE,
                      "aliases": ["minsky"]},
    "naomi campbell": {"canonical": "Naomi Campbell", "role": PersonRole.ASSOCIATE,
                       "aliases": ["campbell"]},
    "chris tucker": {"canonical": "Chris Tucker", "role": PersonRole.ASSOCIATE,
                     "aliases": ["tucker"]},
    "peter mandelson": {"canonical": "Peter Mandelson", "role": PersonRole.ASSOCIATE,
                        "aliases": ["mandelson"]},
    "steven hoffenberg": {"canonical": "Steven Hoffenberg", "role": PersonRole.ASSOCIATE,
                          "aliases": ["hoffenberg"]},
    "al seckel": {"canonical": "Al Seckel", "role": PersonRole.ASSOCIATE,
                  "aliases": ["seckel"]},
    "barry j. cohen": {"canonical": "Barry J. Cohen", "role": PersonRole.ASSOCIATE,
                       "aliases": ["barry cohen", "cohen"]},
    "cecile de jongh": {"canonical": "Cecile de Jongh", "role": PersonRole.ASSOCIATE,
                        "aliases": ["de jongh"]},
    "john de jongh": {"canonical": "John de Jongh", "role": PersonRole.GOVERNMENT,
                      "aliases": ["governor de jongh"]},
    "donna karan": {"canonical": "Donna Karan", "role": PersonRole.ASSOCIATE,
                    "aliases": ["karan"]},
    "lex wexner": {"canonical": "Les Wexner", "role": PersonRole.ASSOCIATE,
                   "aliases": []},
    # ── Political / Government ──
    "bill clinton": {"canonical": "Bill Clinton", "role": PersonRole.GOVERNMENT,
                     "aliases": ["clinton", "president clinton", "former president clinton"]},
    "donald trump": {"canonical": "Donald Trump", "role": PersonRole.GOVERNMENT,
                     "aliases": ["trump"]},
    "alexander acosta": {"canonical": "Alexander Acosta", "role": PersonRole.GOVERNMENT,
                         "aliases": ["acosta"]},
    "prince andrew": {"canonical": "Prince Andrew", "role": PersonRole.OTHER,
                      "aliases": ["duke of york", "the duke"]},
    "virginia roberts": {"canonical": "Virginia Roberts Giuffre", "role": PersonRole.VICTIM,
                         "aliases": ["virginia giuffre", "roberts", "jane doe 3",
                                     "v. roberts", "virginia roberts giuffre"]},
    "louis freeh": {"canonical": "Louis Freeh", "role": PersonRole.GOVERNMENT,
                    "aliases": ["freeh"]},
    # ── Additional people found in email headers ──
    "barnaby marsh": {"canonical": "Barnaby Marsh", "role": PersonRole.ASSOCIATE,
                      "aliases": ["marsh"]},
    "donna paine": {"canonical": "Donna Paine", "role": PersonRole.ASSOCIATE, "aliases": []},
    "david blaine": {"canonical": "David Blaine", "role": PersonRole.ASSOCIATE,
                     "aliases": ["blaine"]},
    "andres serrano": {"canonical": "Andres Serrano", "role": PersonRole.ASSOCIATE, "aliases": []},
    "robert trivers": {"canonical": "Robert Trivers", "role": PersonRole.ASSOCIATE,
                       "aliases": ["trivers"]},
    "alireza ittihadieh": {"canonical": "Alireza Ittihadieh", "role": PersonRole.ASSOCIATE,
                           "aliases": ["alireza ittihadich", "alireza lttihadieh"]},
    "anas alrasheed": {"canonical": "Anas Alrasheed", "role": PersonRole.ASSOCIATE,
                       "aliases": ["anasalrasheed", "anasalrasheec", "anasalrashee"]},
    "anil ambani": {"canonical": "Anil Ambani", "role": PersonRole.ASSOCIATE,
                    "aliases": ["anil.ambani"]},
    "barbro ehnbom": {"canonical": "Barbro Ehnbom", "role": PersonRole.ASSOCIATE,
                      "aliases": ["barbro c ehnbom"]},
    "daniel siad": {"canonical": "Daniel Siad", "role": PersonRole.ASSOCIATE,
                    "aliases": ["daniel sabba", "daniel sick"]},
    "bruce moskowitz": {"canonical": "Bruce Moskowitz", "role": PersonRole.ASSOCIATE,
                        "aliases": ["moskowitz"]},
    "brad wechsler": {"canonical": "Brad Wechsler", "role": PersonRole.ASSOCIATE,
                      "aliases": ["wechsler"]},
    "brad karp": {"canonical": "Brad S. Karp", "role": PersonRole.LAWYER,
                  "aliases": ["brad s karp", "brad s korp"]},
    "david mitchell": {"canonical": "David Mitchell", "role": PersonRole.ASSOCIATE, "aliases": []},
    "david schoen": {"canonical": "David Schoen", "role": PersonRole.LAWYER, "aliases": []},
    "danny goldberg": {"canonical": "Danny Goldberg", "role": PersonRole.ASSOCIATE, "aliases": []},
    "bob crowe": {"canonical": "Bob Crowe", "role": PersonRole.ASSOCIATE, "aliases": []},
    "donald rubin": {"canonical": "Donald Rubin", "role": PersonRole.ASSOCIATE, "aliases": []},
    "ed boyden": {"canonical": "Ed Boyden", "role": PersonRole.ASSOCIATE, "aliases": ["boyden"]},
    "bill siegel": {"canonical": "Bill Siegel", "role": PersonRole.ASSOCIATE,
                    "aliases": ["bill siege!", "bill siege)"]},
    "christina galbraith": {"canonical": "Christina Galbraith", "role": PersonRole.ASSOCIATE, "aliases": []},
    "david grosof": {"canonical": "David Grosof", "role": PersonRole.ASSOCIATE, "aliases": []},
    "david stern": {"canonical": "David Stern", "role": PersonRole.ASSOCIATE, "aliases": []},
    "bennet moskowitz": {"canonical": "Bennet J. Moskowitz", "role": PersonRole.ASSOCIATE,
                         "aliases": ["bennet j. moskowitz"]},
    "carolyn rangel": {"canonical": "Carolyn Rangel", "role": PersonRole.ASSOCIATE, "aliases": []},
    "debbie fein": {"canonical": "Debbie Fein", "role": PersonRole.ASSOCIATE, "aliases": []},
    "barry josephson": {"canonical": "Barry Josephson", "role": PersonRole.ASSOCIATE, "aliases": []},
}

# Build fast lookup: lowercase alias → canonical name
_ALIAS_MAP: Dict[str, str] = {}
_ROLE_MAP: Dict[str, PersonRole] = {}
for _key, _info in KNOWN_PERSONS.items():
    canonical = _info["canonical"]
    role = _info["role"]
    _ALIAS_MAP[_key] = canonical
    _ROLE_MAP[canonical] = role
    for alias in _info["aliases"]:
        _ALIAS_MAP[alias.lower()] = canonical


KNOWN_LOCATIONS = {
    "new york": "New York",
    "palm beach": "Palm Beach",
    "miami": "Miami",
    "london": "London",
    "paris": "Paris",
    "virgin islands": "U.S. Virgin Islands",
    "us virgin islands": "U.S. Virgin Islands",
    "u.s. virgin islands": "U.S. Virgin Islands",
    "little st. james": "Little St. James Island",
    "little saint james": "Little St. James Island",
    "st. thomas": "St. Thomas",
    "saint thomas": "St. Thomas",
    "manhattan": "Manhattan",
    "new mexico": "New Mexico",
    "santa fe": "Santa Fe",
    "zorro ranch": "Zorro Ranch",
    "71st street": "9 E 71st Street, NYC",
    "east 71st": "9 E 71st Street, NYC",
    "el brillo": "El Brillo Way, Palm Beach",
    "washington": "Washington D.C.",
    "los angeles": "Los Angeles",
    "columbus": "Columbus, Ohio",
    # NEW locations from document analysis
    "camp david": "Camp David",
    "tel aviv": "Tel Aviv",
    "hong kong": "Hong Kong",
    "moscow": "Moscow",
    "teterboro": "Teterboro Airport",
    "bedford": "Bedford, NY",
    "ohio": "Ohio",
    "florida": "Florida",
    "connecticut": "Connecticut",
}

KNOWN_ORGS = {
    "fbi": "FBI",
    "federal bureau of investigation": "FBI",
    "doj": "Department of Justice",
    "department of justice": "Department of Justice",
    "booz allen": "Booz Allen Hamilton",
    "mit media lab": "MIT Media Lab",
    "mit": "MIT",
    "harvard": "Harvard University",
    "jpmorgan": "JPMorgan Chase",
    "jp morgan": "JPMorgan Chase",
    "j.p. morgan": "JPMorgan Chase",
    "deutsche bank": "Deutsche Bank",
    "victoria's secret": "Victoria's Secret",
    "l brands": "L Brands",
    "nes llc": "NES LLC",
    "southern trust": "Southern Trust Company",
    "palm beach police": "Palm Beach Police Department",
    "wikileaks": "WikiLeaks",
    # NEW orgs
    "wexner foundation": "Wexner Foundation",
    "mc2": "MC2 Model Management",
    "mc2 model": "MC2 Model Management",
    "gratitude america": "Gratitude America",
    "science foundation": "Jeffrey Epstein VI Foundation",
    "humpty dumpty institute": "Humpty Dumpty Institute",
    "arizona state university": "Arizona State University",
    "origins project": "Origins Project (ASU)",
    "bsfllp": "Boies Schiller Flexner",
    "boies schiller": "Boies Schiller Flexner",
    "paul weiss": "Paul, Weiss, Rifkind",
    "kirkland & ellis": "Kirkland & Ellis",
    "cozen o'connor": "Cozen O'Connor",
    "sec": "SEC",
    "securities and exchange commission": "SEC",
    "irs": "IRS",
    "internal revenue service": "IRS",
    "usao": "U.S. Attorney's Office",
    "miami herald": "Miami Herald",
    "new york times": "New York Times",
    "the guardian": "The Guardian",
}

EPSTEIN_EMAILS = {
    "jeevacation@gmail.com", "jeeyacation@gmail.com",
    "je@jepstein.com", "jeeitunes@gmail.com",
}


# ── Data classes ────────────────────────────────────────────────────────

@dataclass
class ExtractedEntity:
    entity_type: NodeType
    name: str
    properties: Dict = field(default_factory=dict)

@dataclass
class ExtractedRelation:
    source_type: NodeType
    source_name: str
    edge_type: EdgeType
    target_type: NodeType
    target_name: str
    properties: Dict = field(default_factory=dict)


# ── OCR cleaning ────────────────────────────────────────────────────────

def _clean_ocr_name(name: str) -> str:
    """
    Clean OCR artifacts from a person name string.
    Handles: pipe-for-l, !-for-l, trailing bracket garbage, redaction underscores.
    """
    if not name:
        return name

    # Strip leading/trailing whitespace and quotes
    name = name.strip().strip("'\"")

    # Remove redaction underscores
    name = re.sub(r'_+', '', name).strip()

    # Remove trailing OCR garbage: brackets, pipes, random 2-char codes
    # e.g., "Boris Nikolic Aa", "Bill Siegel [ Ii", "Peggy Sica! Ee"
    name = re.sub(r'\s*[\[(<{]\s*.*$', '', name).strip()
    name = re.sub(r'\s*[\]>)}]\s*$', '', name).strip()
    name = re.sub(r'\s+[A-Z][a-z]?\s*$', '', name).strip()  # trailing "Aa", "I", "Ee"
    name = re.sub(r'\s+[|]\S*\s*$', '', name).strip()        # trailing "|S", "|Y"

    # Common OCR substitutions
    # | → l  (only in the middle of words, not standalone)
    name = re.sub(r'(?<=[a-zA-Z])\|(?=[a-zA-Z])', 'l', name)
    # ! → l  in common patterns (e.g., "Sica!" → "Siegal", "Wo!" → "Wolf")
    name = re.sub(r'(?<=[a-zA-Z])!(?=\s|$)', 'l', name)

    # Remove any remaining stray special characters at boundaries
    name = re.sub(r'^[•·\-–—=>\s]+', '', name)
    name = re.sub(r'[•·\-–—=<>\s]+$', '', name)

    # Collapse whitespace
    name = re.sub(r'\s+', ' ', name).strip()

    return name


# ── Classification ──────────────────────────────────────────────────────

def classify_document(filename: str, text: str) -> DocType:
    """Classify a document into one of the known types (improved v2)."""
    if not text:
        return DocType.OTHER

    text_head = text[:1500].lower()

    # Email (structured headers)
    if re.search(r'from:.*\n(?:sent|date):.*\n(?:to|subject):', text[:500], re.IGNORECASE):
        return DocType.EMAIL
    if re.search(r'from:.*(?:@|gmail|yahoo|aol)', text[:600], re.IGNORECASE) and \
       re.search(r'(?:to|sent|date):', text[:600], re.IGNORECASE):
        return DocType.EMAIL

    # iMessage / text message dumps (newly discovered, ~1024 docs)
    if re.search(r'guid:.*\nis read:|sender:\s*e:', text_head):
        return DocType.EMAIL  # treat as communication

    # Depositions & testimony
    if re.search(r'deposition|testimony|sworn statement|under oath', text_head):
        return DocType.DEPOSITION

    # Court documents
    if re.search(r'subpoena|case \d|district court|complaint|motion to|order granting|'
                 r'filed \d|exhibit [a-z]|in the matter|court of appeals', text_head):
        return DocType.COURT

    # Legal agreements
    if re.search(r'agreement|contract|whereas|hereby agree|non-prosecution', text_head):
        return DocType.AGREEMENT

    # Police / Investigation
    if re.search(r'police|arrest|detective|investigation report|incident|fd-302|'
                 r'federal bureau of investigation.*date of transcription', text_head):
        return DocType.POLICE

    # Interviews / Q&A transcripts
    if re.search(r'(?:^|\n)\s*(?:Q|MR\.|MS\.)\s*[\.:]\s', text[:2000]):
        return DocType.INTERVIEW

    # Flight records
    if re.search(r'flight log|passenger|manifest|tail number|n\d{3,}[a-z]{2}', text_head):
        return DocType.FLIGHT

    # Letters
    if re.search(r'dear (?:mr|ms|mrs|sir|madam)|sincerely|respectfully submitted|regards', text_head):
        return DocType.LETTER

    # News articles (many in "other" bucket)
    if re.search(r'https?://.*(?:nytimes|washingtonpost|bbc|cnn|herald|guardian|daily)',
                 text_head):
        return DocType.REPORT

    return DocType.OTHER


# ── Name validation ─────────────────────────────────────────────────────

_INVALID_NAMES = {
    "sent:", "to:", "from:", "subject:", "cc:", "bcc:", "date:",
    "importance:", "high", "low", "normal", "re:", "fwd:", "fw:",
    "", "none", "n/a", "redacted", "and", "the", "for",
    # Common OCR garbage that survives cleaning
    "aa", "ii", "as", "ee", "es", "hs", "lh", "md", "pl", "pe",
    "fe", "ec", "1s", "|s", "pc", "com", "com]",
}

_INVALID_PATTERNS = re.compile(
    r'^(?:'
    r'\d{1,2}/\d{1,2}/\d{2,4}|'          # dates
    r'\d{4}\s|'                            # year + space
    r'---+|'                               # dashes (forwarded msg markers)
    r'(?:cc|to|from|sent|subject|date):?\s|'  # email header prefixes
    r'>|'                                  # quote markers
    r'#|'                                  # hash-prefixed junk
    r'\.)'                                 # leading dots
    , re.IGNORECASE
)

_SENTENCE_PATTERN = re.compile(
    r'\b(?:want|have|the\s+\w+\s+\w+|instead|always|maybe|also|would|should|'
    r'could|please|appreciate|being|instead of|as good as|for a)\b',
    re.IGNORECASE
)


def _is_valid_person_name(name: str) -> bool:
    """Check if a cleaned string looks like a plausible person name."""
    if not name or len(name) < 3:
        return False
    if name.lower().strip() in _INVALID_NAMES:
        return False
    if _INVALID_PATTERNS.match(name):
        return False
    # Reject if it looks like a sentence (5+ words with common verbs/articles)
    if len(name.split()) > 5:
        return False
    if _SENTENCE_PATTERN.search(name):
        return False
    # Reject if mostly digits
    digit_ratio = sum(1 for c in name if c.isdigit()) / max(len(name), 1)
    if digit_ratio > 0.3:
        return False
    # Reject if no alphabetic characters
    if not any(c.isalpha() for c in name):
        return False
    # Must have at least one uppercase letter (real names do)
    if not any(c.isupper() for c in name):
        return False
    # Reject email addresses
    if "@" in name:
        return False

    return True


# ── Entity extraction ───────────────────────────────────────────────────

def extract_email_metadata(text: str) -> Optional[Dict]:
    """Parse structured email headers from document text."""
    result = {}
    header_block = text[:800]

    from_match = re.search(r'From:\s*(.+?)(?:\n|$)', header_block)
    to_match = re.search(r'To:\s*(.+?)(?:\n|$)', header_block)
    date_match = re.search(r'(?:Sent|Date):\s*(.+?)(?:\n|$)', header_block)
    subj_match = re.search(r'Subject:\s*(.+?)(?:\n|$)', header_block)
    cc_match = re.search(r'[Cc][Cc]:\s*(.+?)(?:\n|$)', header_block)

    if from_match:
        result["from_raw"] = from_match.group(1).strip()
    if to_match:
        result["to_raw"] = to_match.group(1).strip()
    if date_match:
        result["date"] = date_match.group(1).strip()
    if subj_match:
        result["subject"] = subj_match.group(1).strip()
    if cc_match:
        result["cc_raw"] = cc_match.group(1).strip()

    return result if result else None


def extract_imessage_metadata(text: str) -> Optional[Dict]:
    """Parse iMessage dump format (Sender: e:xxx, Message: ...)."""
    result = {}
    sender_match = re.search(r'Sender:\s*e:(.+?)(?:\n|$)', text[:500])
    msg_match = re.search(r'Message:\s*(.+?)(?:\n|$)', text[:1000])
    time_match = re.search(r'Time:\s*(\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+[AP]M)',
                           text[:500])
    if sender_match:
        result["sender_email"] = sender_match.group(1).strip()
    if msg_match:
        result["message"] = msg_match.group(1).strip()
    if time_match:
        result["date"] = time_match.group(1).strip()
    return result if result else None


def _clean_email_name(raw: str) -> Tuple[str, Optional[str]]:
    """Extract a person name and optional email address from a raw header value."""
    raw = raw.strip().rstrip(";").strip()

    # Extract email in brackets or angle brackets
    email_match = re.search(r'[\[<]([^>\]]+@[^>\]]+)[\]>]', raw)
    email = email_match.group(1).strip() if email_match else None

    # Remove email part to get name
    name = re.sub(r'[\[<][^>\]]*[\]>]', '', raw).strip()

    # Apply OCR cleaning
    name = _clean_ocr_name(name)
    name = re.sub(r'\s+', ' ', name).strip().rstrip(',').strip()

    if not name and email:
        name = email.split('@')[0]

    return name, email


def resolve_person_name(raw_name: str) -> Optional[str]:
    """Resolve a raw name string to its canonical form. Returns None for garbage."""
    if not raw_name:
        return None

    # Clean OCR artifacts first
    cleaned = _clean_ocr_name(raw_name)
    if not cleaned:
        return None

    key = cleaned.lower().strip()

    # Validate before lookup
    if key in _INVALID_NAMES or len(key) < 3:
        return None
    if _INVALID_PATTERNS.match(cleaned):
        return None

    # Direct lookup
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]

    # Partial match for known persons (longer aliases only to avoid false matches)
    for alias, canonical in _ALIAS_MAP.items():
        if len(alias) > 5 and alias in key:
            return canonical

    # Fuzzy match against canonical names for OCR variants
    for alias, canonical in _ALIAS_MAP.items():
        if len(alias) > 5 and len(key) > 5:
            if SequenceMatcher(None, alias, key).ratio() > 0.82:
                return canonical

    # Final validation: does it look like a real name?
    if not _is_valid_person_name(cleaned):
        return None

    return cleaned.strip().title()


def extract_persons_from_text(text: str, limit: int = 5000) -> Set[str]:
    """Extract person mentions from body text using known-entity lookup.
    Increased scan window from 2000 to 5000 chars for better recall."""
    found = set()
    search_text = text[:limit].lower()
    for alias, canonical in _ALIAS_MAP.items():
        if len(alias) > 4 and alias in search_text:
            found.add(canonical)
    return found


def extract_locations(text: str, limit: int = 5000) -> Set[str]:
    """Extract location mentions from text."""
    found = set()
    search_text = text[:limit].lower()
    for key, canonical in KNOWN_LOCATIONS.items():
        if key in search_text:
            found.add(canonical)
    return found


def extract_organizations(text: str, limit: int = 5000) -> Set[str]:
    """Extract organization mentions from text."""
    found = set()
    search_text = text[:limit].lower()
    for key, canonical in KNOWN_ORGS.items():
        if key in search_text:
            found.add(canonical)
    return found


def extract_case_numbers(text: str) -> Set[str]:
    """Extract legal case numbers."""
    return set(re.findall(r'Case \d+:\d+-cv-\d+', text[:5000]))


def extract_dates(text: str) -> List[str]:
    """Extract date strings from text."""
    dates = []
    dates.extend(re.findall(r'\d{1,2}/\d{1,2}/\d{4}', text[:3000]))
    dates.extend(re.findall(
        r'(?:January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+\d{1,2},?\s+\d{4}',
        text[:3000]))
    return dates


# ── Main document processor ────────────────────────────────────────────

def process_document(filename: str, text: str) -> Tuple[List[ExtractedEntity], List[ExtractedRelation]]:
    """
    Process a single document and extract all entities and relationships.
    Returns (entities, relations).
    """
    entities: List[ExtractedEntity] = []
    relations: List[ExtractedRelation] = []

    if not text or len(text.strip()) < 10:
        return entities, relations

    doc_type = classify_document(filename, text)
    doc_id = filename

    # -- Document node --
    entities.append(ExtractedEntity(
        entity_type=NodeType.DOCUMENT,
        name=doc_id,
        properties={"doc_type": doc_type.value, "text_length": len(text),
                     "source_collection": "HOUSE_OVERSIGHT"}
    ))

    # -- Email-specific extraction --
    if doc_type == DocType.EMAIL:
        # Check for iMessage format first
        if re.search(r'Sender:\s*e:', text[:300]):
            meta = extract_imessage_metadata(text)
            if meta and meta.get("sender_email"):
                sender_email = meta["sender_email"]
                # Map known Epstein emails
                if sender_email in EPSTEIN_EMAILS:
                    sender_name = "Jeffrey Epstein"
                else:
                    sender_name = sender_email.split("@")[0].title()

                entities.append(ExtractedEntity(
                    entity_type=NodeType.PERSON, name=sender_name,
                    properties={"email": sender_email,
                                "role": _ROLE_MAP.get(sender_name, PersonRole.OTHER).value}
                ))
                relations.append(ExtractedRelation(
                    source_type=NodeType.PERSON, source_name=sender_name,
                    edge_type=EdgeType.SENT_EMAIL,
                    target_type=NodeType.DOCUMENT, target_name=doc_id,
                    properties={"date": meta.get("date", ""),
                                "format": "imessage"}
                ))
        else:
            # Standard email header parsing
            meta = extract_email_metadata(text)
            if meta:
                from_name, from_email = _clean_email_name(meta.get("from_raw", ""))
                from_canonical = resolve_person_name(from_name)

                if from_canonical:
                    entities.append(ExtractedEntity(
                        entity_type=NodeType.PERSON, name=from_canonical,
                        properties={"email": from_email,
                                    "role": _ROLE_MAP.get(from_canonical, PersonRole.OTHER).value}
                    ))
                    relations.append(ExtractedRelation(
                        source_type=NodeType.PERSON, source_name=from_canonical,
                        edge_type=EdgeType.SENT_EMAIL,
                        target_type=NodeType.DOCUMENT, target_name=doc_id,
                        properties={"date": meta.get("date", ""),
                                    "subject": meta.get("subject", "")}
                    ))

                # To recipients
                to_raw = meta.get("to_raw", "")
                for to_part in re.split(r'[;,]', to_raw):
                    to_name, to_email = _clean_email_name(to_part)
                    to_canonical = resolve_person_name(to_name)
                    if to_canonical:
                        entities.append(ExtractedEntity(
                            entity_type=NodeType.PERSON, name=to_canonical,
                            properties={"email": to_email,
                                        "role": _ROLE_MAP.get(to_canonical, PersonRole.OTHER).value}
                        ))
                        relations.append(ExtractedRelation(
                            source_type=NodeType.PERSON, source_name=to_canonical,
                            edge_type=EdgeType.RECEIVED_EMAIL,
                            target_type=NodeType.DOCUMENT, target_name=doc_id,
                            properties={"date": meta.get("date", "")}
                        ))

                        # ASSOCIATED_WITH between sender and receiver
                        if from_canonical and from_canonical != to_canonical:
                            relations.append(ExtractedRelation(
                                source_type=NodeType.PERSON, source_name=from_canonical,
                                edge_type=EdgeType.ASSOCIATED_WITH,
                                target_type=NodeType.PERSON, target_name=to_canonical,
                                properties={"via": "email", "doc_id": doc_id}
                            ))

                # CC
                cc_raw = meta.get("cc_raw", "")
                if cc_raw:
                    for cc_part in re.split(r'[;,]', cc_raw):
                        cc_name, cc_email = _clean_email_name(cc_part)
                        cc_canonical = resolve_person_name(cc_name)
                        if cc_canonical:
                            entities.append(ExtractedEntity(
                                entity_type=NodeType.PERSON, name=cc_canonical,
                                properties={"email": cc_email}
                            ))
                            relations.append(ExtractedRelation(
                                source_type=NodeType.PERSON, source_name=cc_canonical,
                                edge_type=EdgeType.CC_EMAIL,
                                target_type=NodeType.DOCUMENT, target_name=doc_id,
                                properties={}
                            ))

    # -- Person mentions from body text (deeper scan) --
    mentioned_persons = extract_persons_from_text(text)
    for person in mentioned_persons:
        entities.append(ExtractedEntity(
            entity_type=NodeType.PERSON, name=person,
            properties={"role": _ROLE_MAP.get(person, PersonRole.OTHER).value}
        ))
        relations.append(ExtractedRelation(
            source_type=NodeType.DOCUMENT, source_name=doc_id,
            edge_type=EdgeType.MENTIONS,
            target_type=NodeType.PERSON, target_name=person,
            properties={}
        ))

    # -- Locations --
    locations = extract_locations(text)
    for loc in locations:
        entities.append(ExtractedEntity(
            entity_type=NodeType.LOCATION, name=loc, properties={}
        ))
        relations.append(ExtractedRelation(
            source_type=NodeType.DOCUMENT, source_name=doc_id,
            edge_type=EdgeType.MENTIONS,
            target_type=NodeType.LOCATION, target_name=loc,
            properties={}
        ))

    # -- Organizations --
    orgs = extract_organizations(text)
    for org in orgs:
        entities.append(ExtractedEntity(
            entity_type=NodeType.ORGANIZATION, name=org, properties={}
        ))
        relations.append(ExtractedRelation(
            source_type=NodeType.DOCUMENT, source_name=doc_id,
            edge_type=EdgeType.MENTIONS,
            target_type=NodeType.ORGANIZATION, target_name=org,
            properties={}
        ))

    # -- Case numbers --
    cases = extract_case_numbers(text)
    for case_num in cases:
        entities.append(ExtractedEntity(
            entity_type=NodeType.LEGAL_CASE, name=case_num, properties={}
        ))
        relations.append(ExtractedRelation(
            source_type=NodeType.DOCUMENT, source_name=doc_id,
            edge_type=EdgeType.REFERS_TO,
            target_type=NodeType.LEGAL_CASE, target_name=case_num,
            properties={}
        ))

    # -- Co-occurrence associations (persons mentioned in same doc) --
    all_persons = list(mentioned_persons)
    if len(all_persons) >= 2:
        for i in range(min(len(all_persons), 10)):
            for j in range(i + 1, min(len(all_persons), 10)):
                relations.append(ExtractedRelation(
                    source_type=NodeType.PERSON, source_name=all_persons[i],
                    edge_type=EdgeType.ASSOCIATED_WITH,
                    target_type=NodeType.PERSON, target_name=all_persons[j],
                    properties={"via": "co_mention", "doc_id": doc_id}
                ))

    return entities, relations
