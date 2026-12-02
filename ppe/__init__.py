"""PPE compliance monitoring: detection -> person tracking -> PPE association -> violation logic."""
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
PERSON, HELMET, NO_HELMET, VEST, NO_VEST = range(5)
