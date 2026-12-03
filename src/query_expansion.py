"""
query_expansion.py
Bridges the vocabulary gap between how customers talk ("send it back",
"deliver abroad", "it came smashed") and how policy documents are written
("return", "international shipping", "damaged").

Lexical retrievers such as BM25 only match shared words, so this module
appends the policy vocabulary for any everyday phrase it recognises. It is
a hand-written thesaurus for the customer-support domain: cheap, offline
and transparent, but it only knows the phrases listed here. A dense
embedding model (cfg.vector.retriever = "dense") learns these links instead.

The benchmark reports retrieval with and without expansion, on the
development questions and on a separate set written after this thesaurus
was frozen.
"""

import re
from typing import List, Tuple

# (regex for an everyday phrase, policy vocabulary to add)
THESAURUS: List[Tuple[str, str]] = [
    # returns and refunds
    (r"\bsend(?:ing)?\b(?:\s+\w+){0,2}\s+back\b|\bgive\b(?:\s+\w+){0,2}\s+back\b|\btake\b(?:\s+\w+){0,2}\s+back\b"
     r"|\breturnable\b|\bexchange\b", "return"),
    (r"\bmoney back\b|\bmy money\b|\breimburs\w*|\bpaid back\b|\bcredited\b", "refund"),
    (r"\bdeadline\b|\bhow long do i have\b|\btime limit\b|\bwindow\b|\btoo late\b", "within days window"),
    (r"\bpay to (?:send|return)\b|\breturn (?:cost|label|postage)\b|\bcost to return\b",
     "return shipping fee"),
    (r"\bclearance\b|\bsale items?\b|\bdiscounted items?\b", "final sale"),
    (r"\bmissing (?:parts|pieces)\b|\bused\b|\bopened\b", "partial refunds"),
    # cancellation
    (r"\bcall(?:ing)? off\b|\bback out\b|\bstop (?:my|the|an) order\b|\babort\b|\bundo\b|\bchange my mind\b",
     "cancel cancellation"),
    # shipping and delivery
    (r"\bdeliver\w*|\bpostage\b|\bcourier\b|\bdispatch\w*|\bparcel\b|\bpackage\b|\barrive\w*", "shipping"),
    (r"\babroad\b|\boverseas\b|\bother countr\w+|\boutside the country\b|\bforeign\b|\bworldwide\b",
     "international countries"),
    (r"\bimport (?:tax|taxes|duty|duties|fees?)\b|\bduties\b|\bvat\b|\btariffs?\b", "customs duties taxes"),
    (r"\boverdue\b|\blate\b|\bhasn'?t (?:arrived|come)\b|\bnot (?:arrived|here)\b|\bstill waiting\b|\bdelayed\b",
     "delayed arrived business days contact"),
    (r"\btrack\w*\b|\bwhere is my\b", "tracking link"),
    (r"\bquick(?:est)?\b|\bfast(?:est)?\b|\burgent\w*\b|\bnext day\b|\bspeedy\b", "express"),
    (r"\bfree (?:delivery|postage)\b|\bno delivery (?:fee|charge)\b|\bdelivery charge\b", "free shipping"),
    (r"\bnormal\b|\bregular\b|\busual\b", "standard"),
    (r"\bbatter(?:y|ies)\b|\bbanned\b|\bnot allowed\b", "restricted lithium"),
    # warranty, damage and defects
    (r"\bguarantee\w*|\bfaulty\b|\bdefective\b|\bstopped working\b|\bbroke down\b|\brepair\w*", "warranty defects"),
    (r"\bsmashed\b|\bbroken\b|\bcracked\b|\bdented\b|\bcrushed\b|\bshattered\b|\bdamaged?\b", "damaged"),
    (r"\bnot in the box\b|\bincomplete\b|\bsomething missing\b", "missing"),
    (r"\bdrop(?:ped|ping)?\b|\bspill\w*|\bwet\b|\bwear\b|\bmisuse\b", "accidental damage"),
    (r"\bgadgets?\b|\bdevices?\b|\belectronic\b|\bheadphones\b|\bspeaker\b|\bwatch\b", "electronics"),
    (r"\bdesks?\b|\bchairs?\b|\bsofa\b|\bbookshel\w+|\btables?\b", "furniture"),
    (r"\bclaim\b|\bwhat do i (?:send|need)\b", "warranty claim order number"),
    # account and privacy
    (r"\blog ?in\b|\bsign ?in\b|\bcredentials\b|\bforgot\w*\b", "password sign-in"),
    (r"\blocked\b|\bblocked\b|\bcan'?t get in\b", "locked failed attempts"),
    (r"\berase\w*|\bremove my (?:data|account)\b|\bclose my account\b|\bforget me\b|\bwipe\b",
     "delete account deletion"),
    (r"\bpersonal (?:information|info|details)\b|\bmy (?:information|info|details)\b|\babout me\b",
     "personal data collect"),
    (r"\bshare\w*\b|\bsell my\b|\bthird part(?:y|ies)\b", "never sell personal data"),
    (r"\bemail address\b|\bphone number\b|\bmy address\b", "account settings"),
    # payments
    (r"\bcard (?:numbers?|info|information)\b|\bcredit card details\b|\bon file\b|\bkept\b|\bsaved\b",
     "card details stored"),
    (r"\bdeclined\b|\brejected\b|\bbounced\b|\bfailed payment\b|\bwon'?t go through\b", "payment declined bank"),
    (r"\bpaypal\b|\bapple pay\b|\bgoogle pay\b|\bvisa\b|\bmastercard\b|\bamex\b|\bpay with\b",
     "payment methods accept"),
    # discounts and prices
    (r"\bpromo\w*|\bcoupons?\b|\bvouchers?\b|\bmoney off\b|\bdeals?\b|\boffers?\b", "discount code"),
    (r"\bstack\w*|\bcombin\w*|\btwo codes\b|\bmore than one code\b", "one discount code combined"),
    (r"\bstudents?\b|\bteachers?\b|\bcollege\b|\buniversity\b|\bmilitary\b|\bveterans?\b", "student military"),
    (r"\bemails\b|\bmailing list\b|\bsign(?:ing)? up\b|\bsubscri\w+", "newsletter"),
    (r"\bcheaper\b|\bprice (?:went down|drop\w*|cut)\b|\bprice match\w*|\blower price\b|\bon sale now\b",
     "price drops difference adjustment"),
    # gift cards
    (r"\bend date\b|\bexpir\w*|\brun out\b|\bvalid until\b|\bstill valid\b", "expire"),
    (r"\bcash\b|\bmoney for\b|\btrade\b", "exchanged cash"),
    (r"\blost\b|\bmisplaced\b", "replaced receipt"),
]

_COMPILED = [(re.compile(pattern, re.IGNORECASE), terms) for pattern, terms in THESAURUS]


def expand(query: str) -> str:
    """Return the query with policy vocabulary appended for every recognised phrase."""
    extra = []
    for pattern, terms in _COMPILED:
        if pattern.search(query) and terms not in extra:
            extra.append(terms)
    return f"{query} {' '.join(extra)}" if extra else query


def matched_terms(query: str) -> List[str]:
    """The expansions that fired, for display in the dashboard and API trace."""
    return [terms for pattern, terms in _COMPILED if pattern.search(query)]
