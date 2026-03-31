import sys
import types
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR = BASE_DIR / '.vendor_owlready_046'
if str(VENDOR) not in sys.path:
    sys.path.append(str(VENDOR))

from owlready2 import Imp, Thing, DataProperty, sync_reasoner_pellet, get_ontology

ONTO_PATH = BASE_DIR / 'family.owl'
OUTPUT_OWL = BASE_DIR / 'results' / 'family_with_oldperson.owl'
REPORT_PATH = BASE_DIR / 'reports' / 'swrl_reasoning_results.txt'


def main() -> None:
    onto = get_ontology(str(ONTO_PATH)).load()

    with onto:
        old_person_cls = onto['oldPerson']
        if old_person_cls is None:
            old_person_cls = types.new_class('oldPerson', (onto.Person,))
        rule = Imp()
        rule.set_as_rule('Person(?p), age(?p, ?a), greaterThan(?a, 60) -> oldPerson(?p)', namespaces = [onto])

    with onto:
        sync_reasoner_pellet(infer_property_values=True, infer_data_property_values=True)

    old_people = sorted(ind.name for ind in onto.oldPerson.instances())

    OUTPUT_OWL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    onto.save(file=str(OUTPUT_OWL), format='rdfxml')

    with REPORT_PATH.open('w', encoding='utf-8') as handle:
        handle.write('SWRL rule applied:\n')
        handle.write('Person(?p), age(?p, ?a), greaterThan(?a, 60) -> oldPerson(?p)\n\n')
        handle.write('Inferred oldPerson instances:\n')
        for name in old_people:
            handle.write(f'- {name}\n')

    print('Inferred oldPerson instances:')
    for name in old_people:
        print(name)
    print(f'Saved inferred ontology to {OUTPUT_OWL}')
    print(f'Saved report to {REPORT_PATH}')


if __name__ == '__main__':
    main()
