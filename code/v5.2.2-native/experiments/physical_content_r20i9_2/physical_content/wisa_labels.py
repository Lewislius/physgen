"""Recover original WISA qualitative annotations without inventing physics GT.

Collection buckets and the q0/q1/q2 multi-label annotations are distinct.
Camera/subject-change fields and guessed density/time/temperature are not targets.
These are weak source-video labels; clip applicability remains explicit metadata.
"""
from dataclasses import dataclass
import re


DOMAINS = {
    'q0': ('rigid body motion','collision','liquid motion','gas motion','elastic motion','deformation'),
    'q1': ('melting','solidification','vaporization','liquefaction','combustion','explosion'),
    'q2': ('reflection','refraction','scattering','interference and diffraction','unnatural light source'),
}
PHENOMENA = tuple(label for domain in DOMAINS.values() for label in domain)
ABSENT = {
    'q0': {'no obvious dynamic phenomenon','no obvious dynamics phenomenon'},
    'q1': {'no obvious thermodynamic phenomenon'},
    'q2': {'no obvious optical phenomenon'},
}


@dataclass(frozen=True)
class PhysicalLabels:
    targets: tuple[float, ...]
    available: tuple[bool, ...]
    unparsed_fields: tuple[str, ...]


def parse_qualitative(annotation):
    if not isinstance(annotation,dict):
        raise TypeError('Use the actual original physical_annotation record')
    targets=[0.]*len(PHENOMENA);available=[False]*len(PHENOMENA);unparsed=[]
    offset=0
    for field,labels in DOMAINS.items():
        value=annotation.get(field)
        if not isinstance(value,str):
            unparsed.append(field);offset+=len(labels);continue
        value=re.sub(r'\s+',' ',value.strip().lower()).rstrip(' .')
        parts={part.strip().rstrip(' .') for part in value.split(',') if part.strip()}
        if value in ABSENT[field]:
            selected=set()
        elif parts and parts.issubset(labels):
            selected=parts
        else:
            # Some original fields contain narrative answers. Do not create
            # labels merely because a phenomenon word occurs in that prose.
            unparsed.append(field);offset+=len(labels);continue
        for index,label in enumerate(labels):
            targets[offset+index]=float(label in selected)
            available[offset+index]=True
        offset+=len(labels)
    return PhysicalLabels(tuple(targets),tuple(available),tuple(unparsed))
