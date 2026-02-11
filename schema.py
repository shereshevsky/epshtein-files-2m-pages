"""
Knowledge Graph Schema for the Epstein Files (HOUSE_OVERSIGHT collection)
=========================================================================

This module defines the ontology / schema for building a knowledge graph
from the ~25,800 declassified documents.

NODE TYPES (Labels)
-------------------
  Person          – Named individuals (principals, associates, victims, lawyers, …)
  Organization    – Companies, government agencies, non-profits, law firms
  Location        – Physical places (cities, islands, addresses)
  Document        – Each source document in the corpus
  Email           – A parsed email communication (sub-type of Document interaction)
  LegalCase       – Court cases identified by case numbers
  Event           – Dated occurrences (flights, meetings, arrests, …)

EDGE TYPES (Relationship labels)
--------------------------------
  SENT_EMAIL        Person  → Email      (+ date, subject)
  RECEIVED_EMAIL    Person  → Email      (+ date)
  CC_EMAIL          Person  → Email
  MENTIONS          Document → Person|Organization|Location
  PARTICIPATED_IN   Person  → Event
  LOCATED_AT        Event|Organization → Location
  ASSOCIATED_WITH   Person  → Person     (co-occurrence in same document)
  EMPLOYED_BY       Person  → Organization
  LEGAL_PARTY       Person|Organization → LegalCase  (role: plaintiff/defendant/witness/…)
  REFERS_TO         Document → LegalCase
  PART_OF           Document → LegalCase
  TRAVELED_TO       Person  → Location   (from flight/travel references)

PROPERTIES
----------
  Person:       name, aliases[], email_addresses[], role (principal|associate|victim|lawyer|other)
  Organization: name, org_type
  Location:     name, location_type (city|island|address|state|country)
  Document:     doc_id, filename, doc_type (email|court|deposition|letter|report|other),
                source_collection, text_length, page_ref
  Email:        date, subject, from_name, to_names[], cc_names[]
  LegalCase:    case_number, court, parties[]
  Event:        event_type, date, description
"""

# Canonical node/edge type enums for use in the pipeline
from enum import Enum

class NodeType(Enum):
    PERSON = "Person"
    ORGANIZATION = "Organization"
    LOCATION = "Location"
    DOCUMENT = "Document"
    EMAIL = "Email"
    LEGAL_CASE = "LegalCase"
    EVENT = "Event"

class EdgeType(Enum):
    SENT_EMAIL = "SENT_EMAIL"
    RECEIVED_EMAIL = "RECEIVED_EMAIL"
    CC_EMAIL = "CC_EMAIL"
    MENTIONS = "MENTIONS"
    PARTICIPATED_IN = "PARTICIPATED_IN"
    LOCATED_AT = "LOCATED_AT"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    EMPLOYED_BY = "EMPLOYED_BY"
    LEGAL_PARTY = "LEGAL_PARTY"
    REFERS_TO = "REFERS_TO"
    PART_OF = "PART_OF"
    TRAVELED_TO = "TRAVELED_TO"

class DocType(Enum):
    EMAIL = "email"
    COURT = "court_document"
    DEPOSITION = "deposition"
    LETTER = "letter"
    REPORT = "report"
    POLICE = "police_report"
    AGREEMENT = "legal_agreement"
    INTERVIEW = "interview"
    FLIGHT = "flight_record"
    OTHER = "other"

class PersonRole(Enum):
    PRINCIPAL = "principal"
    ASSOCIATE = "associate"
    LAWYER = "lawyer"
    VICTIM = "victim"
    WITNESS = "witness"
    GOVERNMENT = "government"
    OTHER = "other"
